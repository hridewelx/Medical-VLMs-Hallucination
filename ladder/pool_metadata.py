"""Sidecar with SLAKE's own metadata (modality, location, ...) for the deduplicated pool. CPU only.

The pool keeps only source / qid / question / answer, so "all-common vs balanced" and "X-ray only"
(proposal Table 3, R2-R5) cannot even be defined yet. This writes outputs/ladder/pool/slake_meta.csv
keyed by pool_id WITHOUT touching train_pool.jsonl, so pool_sha256 and every committed guard stay valid,
and prints how many items each modality / location / cell actually has in the pool, which decides
which arms are feasible. Run it before writing the pre-registration for the balance arms.

  py pool_metadata.py
  py pool_metadata.py --slake-json C:\\path\\to\\train.json     # if you already have SLAKE's train.json
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-dir", default=str(ROOT / "outputs/ladder/pool"))
    ap.add_argument("--slake-json", default=None)
    a = ap.parse_args()
    pool_dir = Path(a.pool_dir)
    pool = [json.loads(l) for l in open(pool_dir / "train_pool.jsonl", encoding="utf-8")]
    slake_ids = {r["pool_id"] for r in pool if r["source"] == "SLAKE"}
    print(f"pool: {len(pool)} items, SLAKE slice: {len(slake_ids)}")

    path = a.slake_json
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("BoKelvin/SLAKE", "train.json", repo_type="dataset")
    meta = {}
    for ex in json.load(open(path, encoding="utf-8")):
        if ex.get("q_lang", "en") != "en":
            continue
        pid = f"SLAKE|train-{ex['qid']}"
        if pid in slake_ids:
            meta[pid] = {"pool_id": pid, "img_name": ex.get("img_name", ""), "modality": ex.get("modality", "?"),
                         "location": ex.get("location", "?"), "content_type": ex.get("content_type", "?"),
                         "answer_type": ex.get("answer_type", "?")}
    missing = slake_ids - set(meta)
    assert not missing, f"{len(missing)} pool SLAKE ids not found in train.json (e.g. {sorted(missing)[:3]})"
    out = pool_dir / "slake_meta.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(meta.values())))); w.writeheader(); w.writerows(meta.values())
    print("wrote", out)

    mod = collections.Counter(m["modality"] for m in meta.values())
    loc = collections.Counter(m["location"] for m in meta.values())
    cell = collections.Counter((m["modality"], m["location"]) for m in meta.values())
    print("\nby modality :", dict(mod.most_common()))
    print("by location :", dict(loc.most_common()))
    print(f"\n{len(cell)} modality x location cells (descending, with cumulative share):")
    cum = 0
    for (mo, lo), c in cell.most_common():
        cum += c
        print(f"  {mo:6s} {lo:18s} {c:5d}   cum {cum / len(meta):5.1%}")
    n = len(meta)
    p = [c / n for c in cell.values()]
    print(f"\nnatural mix: effective cells = {math.exp(-sum(x * math.log(x) for x in p)):.1f} of {len(cell)}")
    for N in (500, 1000, 1995):
        need, tot = 0, 0
        for _, c in cell.most_common():
            need += 1; tot += c
            if tot >= N:
                break
        print(f"N={N:4d}: 'concentrated' needs the top {need} cells; 'stratified' is exact only if every cell has >= {N // len(cell)} items "
              f"({sum(c >= N // len(cell) for c in cell.values())}/{len(cell)} do)")
    xr = [m for m in mod if "x" in m.lower()]
    print("\nmodality-skew arm (proposal R5, 'X-ray only', 2,000 items):",
          {m: mod[m] for m in xr} or "no X-ray modality found", "<- the deduplicated pool cannot supply 2,000; pick N from this count")


if __name__ == "__main__":
    main()
