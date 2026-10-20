"""Composition check of the per-seed item draws: why seed 2?

Reproduces each rung's exact draw with the committed `pool_lib.select_rung`, verifies it against
the run's `train.json` fingerprint (first three ids and the per-source composition), and reports
.draw composition covariates: source counts, yes-rate among yes/no answers, answer length,
question length, and unique-image reuse, for both 100-item rungs and 500-item rungs per seed.
Claude asked for the seed-2-versus-seeds-0/1 part because only seed 2's runs show paired AUROC
drops that exclude zero. CPU only.

  python composition_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_lib import select_rung, composition

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "configs" / "ladder_all.json").read_text(encoding="utf-8"))
RATIO = CFG["pool_ratio"]
RUNGS = CFG["rungs"]


def load_pool():
    rows = []
    with (ROOT / "outputs" / "ladder" / "pool" / "train_pool.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def stats(rows, label, seed):
    ans = [(r["answer"] or "").strip().rstrip(".").lower() for r in rows]
    yn = [a for a in ans if a in ("yes", "no")]
    qwords = [len((r["question"] or "").split()) for r in rows]
    achars = [len((r["answer"] or "").strip()) for r in rows]
    awords = [len((r["answer"] or "").split()) for r in rows]
    return {
        "draw": label, "seed": seed, "n": len(rows),
        "sources": "/".join(f"{k}:{composition(rows)[k]}" for k in sorted(composition(rows), key=composition(rows).get, reverse=True)),
        "yes_rate": round(float(np.mean([a == "yes" for a in yn])), 3) if yn else None,
        "n_yes_no": len(yn),
        "ans_chars_mean": round(float(np.mean(achars)), 1),
        "ans_chars_median": float(np.median(achars)),
        "ans_words_mean": round(float(np.mean(awords)), 2),
        "q_words_mean": round(float(np.mean(qwords)), 2),
        "uniq_images": len({r["image_path"] for r in rows}),
    }


def seed_of(rung):
    j = json.loads((ROOT / "outputs" / "ladder" / "qwen25vl_3b" / rung / "train.json").read_text(encoding="utf-8"))
    return j


def main():
    pool = load_pool()
    seen = {}
    rows = [stats(pool, "pool_reference", 0)]
    for rung in sorted(RUNGS, key=RUNGS.get):
        n = RUNGS[rung]
        j = seed_of(rung)
        seed = j["seed"]
        assert j["n_train"] == n, f"{rung}: n_train {j['n_train']} != config {n}"
        draw = select_rung(pool, n, seed, RATIO)
        assert [r["pool_id"] for r in draw[:3]] == j["first_ids"][:3], f"{rung}: first_ids mismatch vs train.json"
        assert {k: sum(1 for r in draw if r["source"] == k) for k in {"PathVQA", "SLAKE", "VQA-RAD"}} == j["composition"], f"{rung}: composition mismatch"
        key = (n, seed)
        if key in seen:
            continue
        seen[key] = True
        rows.append(stats(draw, r"100-item" if n == 100 else r"500-item", seed))
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False))
    out = ROOT / "outputs" / "ladder" / "qwen25vl_3b" / "compositions.csv"
    tbl.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
