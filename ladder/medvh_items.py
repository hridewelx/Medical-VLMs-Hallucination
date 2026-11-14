"""Turn the MedVH multiple-choice files into items in the frozen battery's schema. CPU only.

Item fields match what e0.model.Runner.greedy_item reads: uid, image_key, question, question_type ("multi-choice"),
options {letter: text}, gold (a letter), chance. Extra fields: task, category (from MEDVH_MAPPING.md), baseline.

Rules (all counted, nothing mapped silently):
  - options are parsed out of the single `choices` string, letters must run A, B, C ... without gaps;
  - `correct_answer` must be exactly an uppercase letter that is one of the parsed options, otherwise the item
    is dropped and counted ("answer_not_in_options", or "answer_lowercase_letter" for a lone lowercase option letter);
  - images are resolved INSIDE the task's own folder (file names repeat across tasks); a name that matches
    zero or several files there drops the item ("image_missing" / "image_ambiguous");
  - image_key and uid are task-scoped.

WHERE THINGS GO. The items file contains question and option text from credentialed data. It is written
OUTSIDE the repository (default: a folder next to the MedVH root) and must never be committed. Only
medvh_manifest.json (counts, drop reasons, hashes; no text) is written inside the repo and may be committed.

  py medvh_items.py --root E:\\medical-vlm-hallucination\\data\\medvh
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "e0_medvlm"))
from e0.battery import make_prompt  # noqa: E402  (pure python, no GPU)

CATEGORY = {"wrongful_image": "visual", "presence": "visual", "cli": "knowledge", "nota": "knowledge"}   # MEDVH_MAPPING.md
LETTERS = "ABCDEFGH"


def task_name(stem):
    t = stem.replace("test_", "").replace("_src", "")
    baseline = "baseline" in t
    t = t.replace("_baseline", "").replace("baseline_", "")
    t = {"pre": "presence", "wrongful": "wrongful_image"}.get(t, t)
    return t, baseline


def _scan(s, pattern):
    """Markers A, B, C ... in order, each found by `pattern` (a format string with {L}); None if invalid."""
    marks, pos = [], 0
    for L in LETTERS:
        m = re.compile(pattern.format(L=L)).search(s, pos)
        if not m:
            break
        marks.append((L, m.start(), m.end())); pos = m.end()
    if len(marks) < 2:
        return None
    opts = {}
    for i, (L, _, end) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(s)
        opts[L] = s[end:stop].strip().strip(",;").strip()
    return opts if all(opts.values()) else None


def parse_options(s):
    """'A: x B: y' -> {'A': 'x', 'B': 'y'}; letters must run A, B, C ... in order.

    v2: the release writes options as "A: text", so a marker is first required to be the letter DIRECTLY followed
    by the punctuation (no space), tried as ':' then '.' then ')'. Only if none of those parse is the lenient
    mixed-punctuation pattern (v1) used. Option text such as "D ." can no longer be mistaken for a marker.
    """
    s = (s or "").strip()
    for pat in (r"(?<![A-Za-z0-9]){L}:\s*", r"(?<![A-Za-z0-9]){L}\.\s*", r"(?<![A-Za-z0-9]){L}\)\s*",
                r"(?<![A-Za-z0-9]){L}\s*[:.)]\s*"):
        opts = _scan(s, pat)
        if opts:
            return opts
    return None


def build_task(rows, task, baseline, img_index):
    """-> (items, drops). img_index: {file name: [paths inside this task's folder]}"""
    items, drops = [], collections.Counter()
    for r in rows:
        opts = parse_options(r.get("choices"))
        if opts is None:
            drops["choices_unparsable"] += 1; continue
        gold = str(r.get("correct_answer", "")).strip()
        if gold not in opts:
            # a lowercase letter is NOT folded to uppercase: other invalid answers in the release look like initials of
            # words, so a lone "a" may not mean option A. Dropped and counted on its own line.
            drops["answer_lowercase_letter" if gold.upper() in opts and gold != gold.upper() else "answer_not_in_options"] += 1
            continue
        name = Path(str(r["img_name"])).name
        hits = img_index.get(name, [])
        if len(hits) == 0:
            drops["image_missing"] += 1; continue
        if len(hits) > 1:
            drops["image_ambiguous"] += 1; continue
        key = f"{task}{'_baseline' if baseline else ''}|{name}"
        items.append({"uid": f"{task}{'_baseline' if baseline else ''}|{r['question_id']}", "image_key": key,
                      "question": str(r["question"]).strip(), "question_type": "multi-choice", "options": opts,
                      "gold": gold, "chance": 1 / len(opts), "task": task, "baseline": baseline,
                      "category": "control" if baseline else CATEGORY.get(task, "unmapped"),
                      "source": r.get("img_source"), "cause": "medvh", "_path": str(hits[0])})
    return items, drops


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--items-dir", default=None, help="where the text-bearing items file goes; default: <root>/../medvh_items")
    ap.add_argument("--manifest", default=str(REPO / "ladder/outputs/medvh/medvh_manifest.json"))
    a = ap.parse_args()
    root = Path(a.root).resolve()
    items_dir = Path(a.items_dir) if a.items_dir else root.parent / "medvh_items"
    target = (items_dir / "medvh_items.json").resolve()
    if REPO == target or REPO in target.parents:      # inside the repo folder: only allowed if git ignores it
        ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(target)]).returncode == 0
        assert ignored, (f"{target} is inside the repository and git does not ignore it. Add its folder to .gitignore "
                         "or pass --items-dir outside the repository: the file holds credentialed question text.")
    if not (root / "multi_choices").exists():                       # the archive may extract one level down
        found = next(root.rglob("multi_choices"), None)
        assert found is not None, f"no multi_choices folder anywhere under {root}"
        root = found.parent
        print("using root", root)
    mc = sorted((root / "multi_choices").rglob("*.json"))
    assert mc, f"no multiple-choice files under {root / 'multi_choices'}"
    all_items, report = [], {}
    for f in mc:
        task, baseline = task_name(f.stem)
        index = collections.defaultdict(list)
        for p in f.parent.rglob("*.jpg"):
            index[p.name].append(p)
        items, drops = build_task(json.load(open(f, encoding="utf-8")), task, baseline, index)
        label = f"{task}{'_baseline' if baseline else ''}"
        report[label] = {"file": str(f.relative_to(root)), "n_raw": len(json.load(open(f, encoding="utf-8"))), "n_kept": len(items),
                         "drops": dict(drops), "options_per_item": dict(sorted(collections.Counter(len(i["options"]) for i in items).items())),
                         "category": "control" if baseline else CATEGORY.get(task, "unmapped")}
        all_items += items
        print(f"{label:24s} raw {report[label]['n_raw']:3d} kept {len(items):3d} drops {dict(drops)} options {report[label]['options_per_item']}")
    all_items.sort(key=lambda i: i["uid"])
    items_dir.mkdir(parents=True, exist_ok=True)
    paths = {i["image_key"]: i.pop("_path") for i in all_items}
    json.dump(all_items, open(items_dir / "medvh_items.json", "w", encoding="utf-8"))
    json.dump(paths, open(items_dir / "medvh_img_paths.json", "w", encoding="utf-8"))
    payload = json.dumps([(i["uid"], i["gold"], make_prompt(i)) for i in all_items], sort_keys=True)
    man = {"spec": "medvh-mc-v2", "n_items": len(all_items), "n_images": len(paths),
           "items_sha256": hashlib.sha256(payload.encode()).hexdigest(), "tasks": report,
           "note": "counts and hashes only; item text lives outside the repository"}
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    json.dump(man, open(a.manifest, "w"), indent=1)
    print(f"\n{len(all_items)} items, {len(paths)} images; items written to {items_dir} (do not commit)")
    print("manifest (safe to commit):", a.manifest, "| items_sha256", man["items_sha256"][:16], "...")


if __name__ == "__main__":
    main()
