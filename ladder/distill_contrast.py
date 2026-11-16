"""Distillation contrast, exactly as fixed in the distillation prereg addendum. CPU only.

  DIST500 (base-anchored KL, weight 1.0)  versus  R2 (plain LoRA), same 500-item draws, paired by seed.

Decisions (the addendum's three predictions, nothing added):
  (1) cw@0.8 rise over R0 is smaller than R2's: the seed t-interval (df = 2) of DIST500 - R2 lies below zero.
      (The rise is cw(run) - cw(R0) and R0 is the same for both, so the difference of rises is the difference of cw.)
  (2) accuracy is no more than 1 point below R2's (arm mean of the paired differences; per-seed values shown).
  (3) after cross-fitted temperature scaling the two are indistinguishable: the seed t-interval of the scaled
      cw@0.8 difference crosses zero (needs the DIST500 rows in temperature_xfit_table.csv).
If (1) fails the reading is "no reduction beyond plain LoRA at this strength", reported as such.

  py distill_contrast.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_primary import ece  # noqa: E402
from transplant_decomp import aligned, load_preds, seed_interval  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TAU = 0.8


def suffix(s):
    return "" if s == 0 else f"s{s}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--r0", default=str(REPO / "e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv"))
    ap.add_argument("--arm-a", default="DIST500")
    ap.add_argument("--arm-b", default="R2")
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
        return dict(cw=float(np.mean((corr == 0) & (conf >= TAU))), acc=float(corr.mean()), ece=ece(conf, corr))

    rows = []
    for s in a.seeds:
        na, nb = a.arm_a + suffix(s), a.arm_b + suffix(s)
        A, B = load(na), load(nb)
        if A is None or B is None:
            print(f"seed {s}: {na if A is None else nb} not evaluated, skipped"); continue
        rows.append(dict(seed=s, cw_a=A["cw"], cw_b=B["cw"], acc_a=A["acc"], acc_b=B["acc"], ece_a=A["ece"], ece_b=B["ece"],
                         sc_a=scaled.get(na), sc_b=scaled.get(nb)))
    if len(rows) < 2:
        sys.exit("need at least two complete seed pairs")

    print(f"\n=== {a.arm_a} vs {a.arm_b}, cw@{TAU} (R0 cw = {cw0:.4f}) ===")
    print("seed   rise_a   rise_b   diff      acc_a   acc_b   d_acc    ece_a   ece_b")
    for r in rows:
        print(f"{r['seed']:>3d}   {r['cw_a'] - cw0:+.4f}  {r['cw_b'] - cw0:+.4f}  {r['cw_a'] - r['cw_b']:+.4f}   "
              f"{r['acc_a']:.4f}  {r['acc_b']:.4f}  {r['acc_a'] - r['acc_b']:+.4f}  {r['ece_a']:.4f}  {r['ece_b']:.4f}")

    d = np.array([r["cw_a"] - r["cw_b"] for r in rows]); lo, hi = seed_interval(d)
    share = -d.mean() / np.mean([r["cw_b"] - cw0 for r in rows])
    print(f"\n(1) raw cw@0.8 difference: mean {d.mean():+.4f}, seed t-interval [{lo:+.4f}, {hi:+.4f}]; "
          f"removes {share:.0%} of {a.arm_b}'s rise")
    print("    ->", "MET (interval entirely below zero)" if hi < 0 else
          "NOT MET: no reduction beyond plain LoRA at this strength")
    da = np.array([r["acc_a"] - r["acc_b"] for r in rows])
    print(f"(2) accuracy difference: mean {da.mean():+.4f} (worst seed {da.min():+.4f})")
    print("    ->", "MET (no more than 1 point below)" if da.mean() >= -0.01 else "NOT MET")
    if all(r["sc_a"] is not None and r["sc_b"] is not None for r in rows):
        ds = np.array([r["sc_a"] - r["sc_b"] for r in rows]); slo, shi = seed_interval(ds)
        print(f"(3) cross-fitted scaled cw@0.8 difference: mean {ds.mean():+.4f}, seed t-interval [{slo:+.4f}, {shi:+.4f}]")
        print("    ->", "MET (interval crosses zero: indistinguishable after scaling)" if slo <= 0 <= shi else
              "NOT MET: a difference remains after scaling")
    else:
        print("(3) needs the DIST500 rows in temperature_xfit_table.csv: run temperature_xfit.py with them in --extra-rungs")


if __name__ == "__main__":
    main()
