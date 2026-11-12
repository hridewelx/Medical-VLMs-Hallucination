"""H2 contrast, exactly as fixed in the prereg addendum of 2026-11-11. CPU only.

  RADC500 (concentrated, one cell)  minus  RADB500 (stratified, ~10 cells)  in cw@0.8,
  paired by seed (draw seed = training seed), N = 500, 63 optimizer steps, SLAKE only.

Reported:
  - per seed: both cw@0.8 values, their difference, and an image-bootstrap 95% interval of that
    difference (both runs are scored on the same battery items, so the bootstrap is paired);
  - across seeds: mean difference and the seed t-interval (df = n_seeds - 1). That t-interval is the
    DECISION interval in the prereg; the bootstrap is reported alongside;
  - the same contrast on the cross-fitted temperature-scaled cw@0.8 (cw08_scaled in
    temperature_xfit_table.csv), if that table has the six RAD runs. "Persists under temperature scaling"
    is operationalised here as: the scaled mean difference has the same sign and its seed interval
    excludes zero. (That operationalisation is new wording, fixed before seeds 1 and 2 were seen.);
  - accuracy and ECE differences, and a narrowness table (effective cells vs cw@0.8) with S500 as the
    natural-draw midpoint.

Decision lines use the proposal's own thresholds (Table 2): prediction = mean >= +0.03 with the interval
above zero; kill = |mean| < 0.01 with the interval crossing zero; an interval entirely below zero is
printed as a REVERSAL and reported as one. Anything else is INCONCLUSIVE.

  py h2_contrast.py
  py h2_contrast.py --reps 2000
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
from transplant_decomp import T975, aligned, ci, image_stats, load_preds, seed_interval  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TAU = 0.8


def suffix(seed):
    return "" if seed == 0 else f"s{seed}"


def decide(mean, lo, hi):
    if hi < 0:
        return "REVERSAL (interval entirely below zero: concentrated is LOWER)"
    if mean >= 0.03 and lo > 0:
        return "PREDICTION MET (>= +3 points, interval above zero)"
    if abs(mean) < 0.01 and lo <= 0 <= hi:
        return "KILL CRITERION (< 1 point, interval crosses zero)"
    return "INCONCLUSIVE"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--r0", default=str(REPO / "e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv"))
    ap.add_argument("--arm-a", default="RADC500", help="minuend: the concentrated (all-common) arm")
    ap.add_argument("--arm-b", default="RADB500", help="subtrahend: the stratified (balanced) arm")
    ap.add_argument("--mid", default="S500", help="natural-draw midpoint arm for the narrowness table")
    ap.add_argument("--mid-effective-cells", type=float, default=5.2, help="pool natural mix, from pool_metadata.py")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    mdir = Path(a.model_dir)

    r0 = load_preds(a.r0)
    imgs = sorted(set(r0["img"])); img_id = {k: i for i, k in enumerate(imgs)}
    idx = np.array([img_id[k] for k in r0["img"]]); n_img = len(imgs); n = len(idx)
    W = np.random.default_rng(0).multinomial(n_img, np.full(n_img, 1.0 / n_img), size=a.reps)

    def load(name):
        p = mdir / name / "eval" / "predictions.csv"
        if not p.exists():
            return None
        info = p.parent / "run_info.json"
        if info.exists() and json.load(open(info)).get("partial"):
            return None
        conf, corr = aligned(load_preds(p), r0)
        return dict(conf=conf, corr=corr, S=image_stats(idx, corr, conf, [TAU], n_img),
                    cw=float(np.mean((corr == 0) & (conf >= TAU))), acc=float(corr.mean()), ece=ece(conf, corr))

    scaled = {}
    tp = mdir / "temperature_xfit_table.csv"
    if tp.exists():
        for r in csv.DictReader(open(tp)):
            scaled[r["rung"]] = float(r["cw08_scaled"])

    rows = []
    for s in a.seeds:
        na, nb = a.arm_a + suffix(s), a.arm_b + suffix(s)
        A, B = load(na), load(nb)
        if A is None or B is None:
            print(f"seed {s}: {na if A is None else nb} not evaluated yet, skipped")
            continue
        d_img = A["S"][:, 2] - B["S"][:, 2]
        boot = (W @ d_img) / n
        lo, hi = ci(boot)
        rows.append(dict(seed=s, cw_a=A["cw"], cw_b=B["cw"], diff=A["cw"] - B["cw"], lo=lo, hi=hi,
                         d_acc=A["acc"] - B["acc"], d_ece=A["ece"] - B["ece"],
                         sc_a=scaled.get(na), sc_b=scaled.get(nb)))
    if not rows:
        sys.exit("no complete seed pair yet")

    print(f"\n=== H2 contrast: {a.arm_a} minus {a.arm_b}, cw@{TAU}, N = 500 ===")
    print("seed   cw_a    cw_b    diff    image-bootstrap 95%      d_acc   d_ece")
    for r in rows:
        print(f"{r['seed']:>3d}  {r['cw_a']:.4f}  {r['cw_b']:.4f}  {r['diff']:+.4f}   [{r['lo']:+.4f}, {r['hi']:+.4f}]   {r['d_acc']:+.4f}  {r['d_ece']:+.4f}")

    def across(vals, label):
        v = np.array(vals, float)
        if len(v) < 2:
            print(f"{label}: {len(v)} pair so far, no seed interval yet (mean diff {v.mean():+.4f})")
            return None
        lo, hi = seed_interval(v)
        print(f"{label}: n_seeds {len(v)}, mean diff {v.mean():+.4f}, seed t-interval [{lo:+.4f}, {hi:+.4f}]")
        print("   ->", decide(float(v.mean()), lo, hi))
        return float(v.mean()), lo, hi

    print()
    across([r["diff"] for r in rows], "raw cw@0.8")
    pairs = [(r["sc_a"], r["sc_b"]) for r in rows if r["sc_a"] is not None and r["sc_b"] is not None]
    if len(pairs) == len(rows):
        res = across([x - y for x, y in pairs], "cross-fitted temperature-scaled cw@0.8")
        if res:
            persists = np.sign(res[0]) == np.sign(np.mean([r["diff"] for r in rows])) and (res[1] > 0 or res[2] < 0)
            print("   -> effect persists under temperature scaling:", "yes" if persists else "no / not shown")
    else:
        print("temperature-scaled contrast: run temperature_xfit.py with the RAD runs in --extra-rungs first")

    print("\nnarrowness dose-response (arm mean over the seeds present):")
    print("arm        effective cells   cw@0.8   acc")
    for arm in (a.arm_a, a.mid, a.arm_b):
        cws, accs, effs = [], [], []
        for s in a.seeds:
            r = load(arm + suffix(s))
            if r:
                cws.append(r["cw"]); accs.append(r["acc"])
                tj = mdir / (arm + suffix(s)) / "train.json"
                if tj.exists():
                    e = json.load(open(tj)).get("effective_cells")
                    if e is not None:
                        effs.append(e)
        if cws:
            eff = f"{np.mean(effs):.1f}" if effs else (f"~{a.mid_effective_cells}" if arm == a.mid else "?")
            print(f"{arm:10s} {eff:>14s}   {np.mean(cws):.4f}   {np.mean(accs):.4f}   (n_seeds {len(cws)})")


if __name__ == "__main__":
    main()
