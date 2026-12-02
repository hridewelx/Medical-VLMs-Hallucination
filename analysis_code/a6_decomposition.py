"""A6: the confidence-transplant decomposition as an exact identity, with an order-free split.

H = P(confident and wrong) = e * q, with e the error rate and q = P(confident | wrong).
  accuracy-first : acc = q0 (e1-e0),            conf = e1 (q1-q0)
  confidence-first: conf = e0 (q1-q0),          acc = q1 (e1-e0)
  order-free     : acc = (q0+q1)/2 (e1-e0),     conf = (e0+e1)/2 (q1-q0)   <- average of the two orders
The script asserts sym_acc + sym_conf == H1 - H0 and reports the resolving power:
how much accuracy loss it would take to produce the observed rise through the accuracy channel alone (total / q0).

    python a6_decomposition.py --arms R2 C DIST500 --seeds 0 1 2 --out out/a6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import add_common_args, existing_runs, load_arm, t_interval


def decompose(conf0, corr0, conf1, corr1, tau):
    conf0, corr0, conf1, corr1 = map(np.asarray, (conf0, corr0, conf1, corr1))
    w0, w1 = corr0 == 0, corr1 == 0
    e0, e1 = w0.mean(), w1.mean()
    q0 = float(np.mean(conf0[w0] >= tau)) if w0.any() else 0.0
    q1 = float(np.mean(conf1[w1] >= tau)) if w1.any() else 0.0
    h0, h1 = e0 * q0, e1 * q1
    sym_acc = 0.5 * (q0 + q1) * (e1 - e0)
    sym_conf = 0.5 * (e0 + e1) * (q1 - q0)
    assert abs((sym_acc + sym_conf) - (h1 - h0)) < 1e-12, "identity failed"
    total = h1 - h0
    return {
        "H0": h0, "H1": h1, "total": total, "e0": e0, "e1": e1, "q0": q0, "q1": q1,
        "acc_first_acc": q0 * (e1 - e0), "acc_first_conf": e1 * (q1 - q0),
        "conf_first_conf": e0 * (q1 - q0), "conf_first_acc": q1 * (e1 - e0),
        "sym_acc": sym_acc, "sym_conf": sym_conf, "interaction": (e1 - e0) * (q1 - q0),
        "conf_fraction_sym": sym_conf / total if abs(total) > 0.005 else np.nan,
        "accuracy_loss_needed_points": 100 * total / q0 if q0 > 0 else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.7, 0.8, 0.9])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_arm("R0", 0, Path(a.root), a.base)
    rows = []
    for arm, seed, ft in existing_runs(a.arms, a.seeds, a.root, a.base):
        m = base.merge(ft, on="uid", suffixes=("_b", "_f"))
        for tau in a.taus:
            d = decompose(m["conf_norm_b"], m["correct_c_b"], m["conf_norm_f"], m["correct_c_f"], tau)
            rows.append({"arm": arm, "seed": seed, "tau": tau, **d})
    res = pd.DataFrame(rows)
    res.to_csv(out / "a6_decomposition_runs.csv", index=False)
    summ = []
    for (arm, tau), g in res.groupby(["arm", "tau"], sort=False):
        row = {"arm": arm, "tau": tau, "n_seeds": len(g)}
        for col in ["total", "sym_acc", "sym_conf", "interaction", "accuracy_loss_needed_points"]:
            mean, lo, hi = t_interval(g[col])
            row.update({col: mean, col + "_lo": lo, col + "_hi": hi})
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "a6_decomposition_summary.csv", index=False)
    print(summ[summ.tau == 0.8].round(4).to_string(index=False))
    print("\nResolving power: accuracy_loss_needed_points is the accuracy loss (in points) that the accuracy channel would need\n"
          "to produce the whole rise. If it exceeds the error rate, a fraction near 1 says only that accuracy barely moved.")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
