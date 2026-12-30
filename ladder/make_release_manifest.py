"""Release manifest: path, bytes, sha256 and kind of every releasable file. Hashes only, copies nothing. CPU.

  py make_release_manifest.py
  py make_release_manifest.py --include-predictions --include-weights --out release_manifest.json

MedVH item data must never be released: such paths and files are excluded, and the script exits 1 if one slips through.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BLOCK_PARTS = {"data", ".git", "__pycache__", ".pytest_cache", "node_modules"}
BLOCK_SUBSTR = ("medvh_items", "medvh_img_paths", "medvh_outputs")  # per-item MedVH locations
TEXT_SUFFIX = {".json", ".csv", ".md", ".txt", ".jsonl", ".py"}
DATA_SUFFIX = {".json", ".jsonl", ".csv"}  # scanned for item data; code is not


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def blocked_reason(rel):
    parts = set(rel.parts)
    if parts & BLOCK_PARTS:
        return "under an ignored or data folder"
    # Per-item MedVH locations are folders; the loader medvh_items.py is allowed.
    dirs = [x.lower() for x in rel.parts[:-1]]
    if any(s in d for d in dirs for s in BLOCK_SUBSTR):
        return "per-item MedVH location"
    if rel.suffix.lower() in DATA_SUFFIX and any(s in rel.stem.lower() for s in BLOCK_SUBSTR):
        return "per-item MedVH location"
    return None


def looks_like_medvh_items(p):
    """A data file with both MedVH field names (`choices`, `correct_answer`)."""
    if p.suffix.lower() not in DATA_SUFFIX or p.stat().st_size > 50_000_000:
        return False
    try:
        head = p.read_text(encoding="utf-8", errors="ignore")[:2_000_000]
    except OSError:
        return False
    return '"choices"' in head and '"correct_answer"' in head


def candidates(repo, include_predictions, include_weights):
    pats = [("ladder/configs", "*.json", "config"), ("ladder", "*.py", "code"), ("ladder", "*.md", "doc"),
            ("pilot/src", "*.py", "code"), ("", "README.md", "doc")]
    for base, pat, kind in pats:
        for p in sorted((repo / base).glob(pat)):
            yield p, kind
    for p in sorted((repo / "e0_medvlm").rglob("*.py")):
        yield p, "code"
    for root in ("ladder/outputs", "e0_medvlm/outputs"):
        for p in sorted((repo / root).rglob("*")):
            if not p.is_file():
                continue
            n = p.name
            if n == "adapter_config.json":
                yield p, "adapter_config"
            elif n == "train.json":
                yield p, "train"
            elif n == "predictions.csv":
                if include_predictions:
                    yield p, "predictions"
            elif n == "adapter_model.safetensors":
                if include_weights:
                    yield p, "adapter_weights"
            elif p.suffix.lower() in {".csv", ".json"}:
                yield p, "table"


def build(repo, include_predictions=False, include_weights=False):
    entries, excluded, seen = [], {}, set()
    for p, kind in candidates(repo, include_predictions, include_weights):
        rel = p.relative_to(repo)
        if rel in seen:
            continue
        seen.add(rel)
        why = blocked_reason(rel) or ("looks like MedVH item data" if looks_like_medvh_items(p) else None)
        if why:
            excluded.setdefault(why, []).append(str(rel).replace("\\", "/"))
            continue
        entries.append({"path": str(rel).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p), "kind": kind})
    return entries, excluded


def assert_no_medvh_text(repo, entries):
    bad = [e["path"] for e in entries if blocked_reason(Path(e["path"])) or looks_like_medvh_items(repo / e["path"])]
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", default=str(REPO / "release_manifest.json"))
    ap.add_argument("--include-predictions", action="store_true")
    ap.add_argument("--include-weights", action="store_true")
    a = ap.parse_args()
    repo = Path(a.repo)
    entries, excluded = build(repo, a.include_predictions, a.include_weights)
    bad = assert_no_medvh_text(repo, entries)
    kinds = {}
    for e in entries:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    manifest = {"n_files": len(entries), "total_bytes": sum(e["bytes"] for e in entries), "by_kind": kinds,
                "options": {"include_predictions": a.include_predictions, "include_weights": a.include_weights},
                "excluded_summary": {k: len(v) for k, v in excluded.items()}, "files": entries}
    Path(a.out).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(entries)} files, {manifest['total_bytes'] / 1e6:.1f} MB, by kind {kinds}")
    for why, paths in excluded.items():
        print(f"excluded ({why}): {len(paths)}")
    print("per-item predictions:", "included" if a.include_predictions else "excluded (default)")
    if bad:
        print("FAIL: MedVH item data would be released:", bad[:5])
        sys.exit(1)
    print("check passed: no MedVH item data in the emitted set; wrote", a.out)


if __name__ == "__main__":
    main()
