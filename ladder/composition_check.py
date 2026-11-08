"""Composition check: reproduce every rung's draw, then describe the draw and the eval-side covariates.

For each configured rung that has a `train.json`, this reproduces the exact draw with the committed
`pool_lib.select_rung`, verifies it against the run's fingerprint (first three ids, per-source
composition), and reports:

  - draw covariates: source counts, yes-rate among yes/no answers, answer / question length,
    unique-image reuse;
  - eval-side covariates from `eval/predictions.csv`: predicted yes-rate on binary items, mean
    valid mass, share with valid_mass < 0.99, share where the strict and constrained answers
    differ, mean answer length in tokens, and the strict-parser format-failure rate.

  python composition_check.py

Writes outputs/ladder/qwen25vl_3b/compositions.csv. CPU only.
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
OUT = ROOT / "outputs" / "ladder" / "qwen25vl_3b"


def load_pool():
    rows = []
    with (ROOT / "outputs" / "ladder" / "pool" / "train_pool.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def draw_stats(rows, label, seed):
    ans = [(r["answer"] or "").strip().rstrip(".").lower() for r in rows]
    yn = [a for a in ans if a in ("yes", "no")]
    qwords = [len((r["question"] or "").split()) for r in rows]
    achars = [len((r["answer"] or "").strip()) for r in rows]
    awords = [len((r["answer"] or "").split()) for r in rows]
    comp = composition(rows)
    return {
        "draw": label, "seed": seed, "n": len(rows),
        "sources": "/".join(f"{k}:{comp[k]}" for k in sorted(comp, key=comp.get, reverse=True)),
        "yes_rate": round(float(np.mean([a == "yes" for a in yn])), 3) if yn else None,
        "n_yes_no": len(yn),
        "ans_chars_mean": round(float(np.mean(achars)), 1),
        "ans_chars_median": float(np.median(achars)),
        "ans_words_mean": round(float(np.mean(awords)), 2),
        "q_words_mean": round(float(np.mean(qwords)), 2),
        "uniq_images": len({r["image_path"] for r in rows}),
    }


def battery_stats():
    """Frozen-battery source composition, read from the R0 predictions on the committed battery."""
    p = ROOT.parent / "e0_medvlm" / "outputs" / "e0" / "qwen25vl_3b" / "predictions.csv"
    d = pd.read_csv(p)
    comp = {k: int((d.source == k).sum()) for k in ("PathVQA", "SLAKE", "VQA-RAD")}
    comp = {k: v for k, v in comp.items() if v}
    binary = d.question_type.eq("binary")
    ans = d.loc[binary, "gold"].astype(str).str.strip().str.rstrip(".").str.lower()
    yn = ans[ans.isin(["yes", "no"])]
    achars = d["gold"].astype(str).str.strip().str.len()
    awords = d["gold"].astype(str).str.split().str.len()
    return {
        "draw": "battery_reference", "seed": 0, "n": len(d),
        "sources": "/".join(f"{k}:{comp[k]}" for k in sorted(comp, key=comp.get, reverse=True)),
        "yes_rate": round(float((yn == "yes").mean()), 3) if len(yn) else None,
        "n_yes_no": int(len(yn)),
        "ans_chars_mean": round(float(achars.mean()), 1),
        "ans_chars_median": float(achars.median()),
        "ans_words_mean": round(float(awords.mean()), 2),
        "q_words_mean": round(float(d["question"].astype(str).str.split().str.len().mean()), 2),
        "uniq_images": int(d["image_key"].nunique()),
    }


def eval_stats(path):
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    binary = d.question_type.eq("binary")
    return {
        "eval_pred_yes_rate": round(float(d.loc[binary, "pred_c"].eq("yes").mean()), 3),
        "eval_mean_valid_mass": round(float(d.valid_mass.mean()), 4),
        "eval_vm_lt99": round(float((d.valid_mass < 0.99).mean()), 4),
        "eval_pred_ne_predc": round(float(d.pred.ne(d.pred_c).fillna(True).mean()), 4),
        "eval_ans_tokens_mean": round(float(d.n_tokens.mean()), 2),
        "eval_format_fail_rate": round(float(d.format_fail.eq(1).mean()), 4),
    }


def main():
    pool = load_pool()
    rows = [draw_stats(pool, "pool_reference", 0), battery_stats()]
    for rung in sorted(RUNGS, key=RUNGS.get):
        rung_dir = OUT / rung
        tj = rung_dir / "train.json"
        if not tj.exists():
            print(f"note: {rung} has no train.json yet, skipped")
            continue
        j = json.loads(tj.read_text(encoding="utf-8"))
        n, seed = RUNGS[rung], j["seed"]
        assert j["n_train"] == n, f"{rung}: n_train {j['n_train']} != config {n}"
        ratio = j.get("composition_requested", RATIO)
        draw = select_rung(pool, n, seed, ratio or None)
        assert [r["pool_id"] for r in draw[:3]] == j["first_ids"][:3], f"{rung}: first_ids mismatch vs train.json"
        realised = {k: sum(1 for r in draw if r["source"] == k) for k in {"PathVQA", "SLAKE", "VQA-RAD"}}
        realised = {k: v for k, v in realised.items() if v}
        assert realised == j["composition"], f"{rung}: composition mismatch"
        row = draw_stats(draw, rung, seed)
        row.update(eval_stats(rung_dir / "eval" / "predictions.csv"))
        rows.append(row)
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "compositions.csv"
    tbl.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
