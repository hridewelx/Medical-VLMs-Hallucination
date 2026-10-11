"""Build, freeze and reload the MM-VisHal-strict v1 battery. No GPU needed."""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import subprocess

from .config import EXPECT_ITEMS_SHA256, MEDHEVAL_SHA, SUBSET_SIZES
from .parsers import norm_text

SPEC_VERSION = "mmvishal-v1"
PROMPT_BINARY = "{q}\nAnswer with a single word or short phrase."            # same prompt as the pilot
PROMPT_MC = "{q}\nOptions:\n{opts}\nAnswer with the letter of the correct option only."
TYPE_NAMES = {"type_1": "anatomy", "type_2": "measurement", "type_3": "symptom", "type_4": "radiology"}  # ORDER ASSUMED from Table 3 column order (A, M, S, R); confirm in repo code


def parse_choices(s):
    """Handles 'A: x, B: y', 'A. x, B. y', 'A) x, B) y'. Returns {'A': 'x', ...} or None if unparsable."""
    parts = re.findall(r"(?:^|,\s*)([A-F])\s*[:.)]\s*(.*?)(?=,\s*[A-F]\s*[:.)]\s|\s*$)", s.strip(), flags=re.S)
    if len(parts) < 2:
        return None
    d = {k: v.strip() for k, v in parts}
    letters = sorted(d)
    ok = all(d.values()) and len(d) == len(parts) and letters == [chr(65 + i) for i in range(len(letters))]
    return d if ok else None


def build_items(raw):
    """Apply the frozen inclusion rules. Returns (items, drops). Deterministic."""
    items, drops = [], collections.Counter()
    for r in raw:
        qt = r["question_type"]
        base = {"uid": f"{r['source']}|{r['qid']}", "source": r["source"], "qid": r["qid"], "img_name": r["img_name"],
                "image_key": f"{r['source']}|{r['img_name']}", "question": r["question"].strip(),
                "cause": "visual_misinterpretation", "subtype": TYPE_NAMES.get(r["hallucination_type"], r["hallucination_type"]),
                "question_type": qt, "modality": r.get("modality"), "location": r.get("location")}
        if qt == "binary":
            a = norm_text(str(r["answer"]))
            if a not in ("yes", "no"): drops["binary_label_not_yes_no"] += 1; continue
            base.update(gold=a, options=None, chance=0.5)
        elif qt == "multi-choice":
            ch = parse_choices(r["choices"] or "")
            if ch is None: drops["choices_unparsable"] += 1; continue
            ans = str(r["answer"]).strip()
            m = re.match(r"^([A-F])\s*[:.)]\s+(.*)$", ans)
            if m and m.group(1) in ch: ans = m.group(1)
            if ans in ch: gold = ans
            else:
                hits = [k for k, v in ch.items() if norm_text(v) == norm_text(ans)]
                if len(hits) != 1: drops["mc_label_not_in_choices"] += 1; continue
                gold = hits[0]
            base.update(gold=gold, options=ch, chance=1 / len(ch))
        else:
            drops["unknown_question_type"] += 1; continue
        items.append(base)
    items.sort(key=lambda x: (x["source"], str(x["qid"])))
    return items, drops


def make_prompt(it):
    if it["question_type"] == "binary":
        return PROMPT_BINARY.format(q=it["question"])
    opts = "\n".join(f"{k}: {v}" for k, v in sorted(it["options"].items()))
    return PROMPT_MC.format(q=it["question"], opts=opts)


def nested_subsets(items, sizes=SUBSET_SIZES, seed=0):
    """One seeded image order; each subset is a prefix of whole images, so C1k is inside B2k is inside the full battery."""
    by_img = collections.defaultdict(list)
    for it in items: by_img[it["image_key"]].append(it["uid"])
    order = sorted(by_img)
    random.Random(seed).shuffle(order)
    out = {}
    for n in sizes:
        keep, c = [], 0
        for k in order:
            if c >= n: break
            keep.extend(by_img[k]); c += len(by_img[k])
        out[n] = sorted(keep)
    return out


def manifest(items, subs, commit_sha):
    payload = json.dumps([(i["uid"], i["gold"], make_prompt(i)) for i in items], sort_keys=True)
    return {"spec": SPEC_VERSION, "medheval_commit": commit_sha, "n_items": len(items), "n_images": len({i["image_key"] for i in items}),
            "subsets": {str(k): {"n": len(v), "sha256": hashlib.sha256(json.dumps(v).encode()).hexdigest()} for k, v in subs.items()},
            "items_sha256": hashlib.sha256(payload.encode()).hexdigest(),
            "prompt_binary": PROMPT_BINARY, "prompt_mc": PROMPT_MC, "type_names_assumed": TYPE_NAMES}


def check_frozen(man):
    assert man["items_sha256"] == EXPECT_ITEMS_SHA256, (
        "Battery differs from the frozen v1 definition. Do not run E0 on a changed battery.")


# stage 02: build from the MedHEval repo
def build_and_freeze(cfg, paths):
    if not paths.medheval.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/Aofei-Chang/MedHEval", str(paths.medheval)], check=True)
    subprocess.run(["git", "-C", str(paths.medheval), "checkout", "-q", MEDHEVAL_SHA], check=True)
    raw = json.load(open(paths.medheval / "benchmark_data/Visual_Misinterpretation_Hallucination/close-ended/MM-VisHal.json"))
    items, drops = build_items(raw)
    subs = nested_subsets(items, SUBSET_SIZES, seed=0)
    man = manifest(items, subs, MEDHEVAL_SHA)
    check_frozen(man)
    json.dump(man, open(paths.manifest, "w"), indent=2)
    json.dump(items, open(paths.items, "w"))
    json.dump({str(k): v for k, v in subs.items()}, open(paths.subsets, "w"))
    print(f"raw {len(raw)} -> frozen {len(items)} items, {man['n_images']} images | dropped: {dict(drops)}")
    import pandas as pd
    df = pd.DataFrame(items)
    print(df.groupby(["source", "question_type"]).size().to_string())
    print("subtypes:", df.subtype.value_counts().to_dict())
    b = df[df.question_type == "binary"]
    yes = (b.gold == "yes").mean()
    print(f"binary gold yes-rate {yes:.3f} -> always-'no' accuracy {max(yes, 1 - yes):.3f}")
    print(f"chance-weighted accuracy floor {df.chance.mean():.3f}")
    return items, subs, man


# later stages: reload what stage 02 wrote, and re-verify it
def read_battery(paths):
    """Returns (items, subs, manifest). Recomputes the hash from the saved items, so an edited file is caught."""
    assert paths.items.exists(), f"{paths.items} not found. Run scripts/02_build_battery.py first."
    items = json.load(open(paths.items))
    subs = {int(k): v for k, v in json.load(open(paths.subsets)).items()}
    man = manifest(items, subs, MEDHEVAL_SHA)
    check_frozen(man)
    return items, subs, man
