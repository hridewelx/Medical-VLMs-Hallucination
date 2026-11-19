"""Source-mix dose-response, exactly as fixed in the prereg addendum "source-mix dose-response". CPU only.

  Confirmatory contrast: PATH500 (no SLAKE) minus S500 (100% SLAKE) in cw@0.8, paired by seed, seed t-interval (df = 2).
  Prediction: at least +3 points with the interval above zero (the proposal's H2 threshold).
  Secondary, descriptive: arm means ordered S500 <= MIX500 <= R2 <= PATH500 (SLAKE share 100%, 50%, 10%, 0%), with the
  cross-fitted scaled cw@0.8 and accuracy at each level. If the contrast fails, the post hoc S500-versus-R2 difference is
  reported as not confirmed.

Note: distill_contrast.py would also run on these arms, but its decision lines are worded for the distillation prediction
(interval below zero = MET) and would read backwards here. Use this script for the decision.

  py mix_contrast.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transplant_decomp import aligned, load_preds, seed_interval  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TAU = 0.8
LEVELS = [("S500", "100% SLAKE"), ("MIX500", "50% SLAKE"), ("R2", "10% SLAKE"), ("PATH500", "0% SLAKE")]


def suffix(s):
    return "" if s == 0 else f"s{s}"


def p_t_df2(t):
    return float(1.0 - abs(t) / np.sqrt(2.0 + t * t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--r0", default=str(REPO / "e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    mdir = Path(a.model_dir)
    r0 = load_preds(a.r0)
    cw0 = float(np.mean((r0["correct_c"] == 0) & (r0["conf_norm"] >= TAU)))
    scaled = {}
    tp = mdir / "temperature_xfit_table.csv"
    if tp.exists():
        scaled = {r["rung"]: float(r["cw08_scaled"]) for r in csv.DictReader(open(tp))}

    def load(name):
        p = mdir / name / "eval" / "predictions.csv"
        if not p.exists():
            return None
        info = p.parent / "run_info.json"
        if info.exists() and json.load(open(info)).get("partial"):
            return None
        conf, corr = aligned(load_preds(p), r0)
        return dict(cw=float(np.mean((corr == 0) & (conf >= TAU))), acc=float(corr.mean()))

    res = {arm: [load(arm + suffix(s)) for s in a.seeds] for arm, _ in LEVELS}
    missing = [arm for arm, runs in res.items() if any(r is None for r in runs)]
    if missing:
        sys.exit(f"arms with missing or partial runs: {missing}")

    print(f"=== source-mix dose-response, cw@{TAU} (R0 cw = {cw0:.4f}) ===")
    print("arm       SLAKE share   raw cw (seeds)                   mean    scaled mean   acc mean")
    for arm, label in LEVELS:
        cws = [r["cw"] for r in res[arm]]
        sc = [scaled.get(arm + suffix(s)) for s in a.seeds]
        scm = f"{np.mean(sc):.4f}" if all(x is not None for x in sc) else "n/a   "
        print(f"{arm:9s} {label:12s}  " + " ".join(f"{c:.4f}" for c in cws) + f"   {np.mean(cws):.4f}  {scm}       "
              f"{np.mean([r['acc'] for r in res[arm]]):.4f}")
    means = [np.mean([r["cw"] for r in res[arm]]) for arm, _ in LEVELS]
    print("\nsecondary (descriptive): arm means ordered S500 <= MIX500 <= R2 <= PATH500:",
          "HOLDS" if all(x <= y for x, y in zip(means, means[1:])) else "DOES NOT HOLD")

    d = np.array([p["cw"] - s["cw"] for p, s in zip(res["PATH500"], res["S500"])])
    lo, hi = seed_interval(d)
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std(ddof=1) > 0 else float("inf")
    print("\nconfirmatory contrast PATH500 - S500, paired by seed:")
    print("  per seed:", ["%+.4f" % x for x in d])
    print(f"  mean {d.mean():+.4f}, seed t-interval [{lo:+.4f}, {hi:+.4f}], unadjusted two-sided p {p_t_df2(t):.3f}")
    met = d.mean() >= 0.03 and lo > 0
    print("  prediction (at least +3 points, interval above zero):",
          "MET" if met else ("NOT MET (mean is at least +3 points but the interval reaches zero)" if d.mean() >= 0.03 else
                             "NOT MET (mean below +3 points)"))
    if not met:
        print("  -> the post hoc S500-versus-R2 difference is reported as not confirmed")


if __name__ == "__main__":
    main()
