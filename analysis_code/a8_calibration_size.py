"""A8: how many labelled cases fix the confidence scale?

For n in the grid, repeat: draw whole images until at least n items, fit a logit temperature on them, apply it to the
remaining (image-disjoint) items, record cw@tau and ECE. Report the median and the 10th to 90th percentile band.
The reference is the temperature fitted on the whole battery (in-sample).

    python a8_calibration_size.py --arms R2 C DIST500 --seeds 0 --reps 200 --out out/a8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import add_common_args, apply_temperature, cw_rate, ece, existing_runs, fit_temperature


def one_split(df, groups, n, rng):
    order = rng.permutation(len(groups))
    take, count = [], 0
    for gi in order:
        take.append(gi)
        count += len(groups[gi])
        if count >= n:
            break
    cal = np.concatenate([groups[i] for i in take])
    mask = np.ones(len(df), bool)
    mask[cal] = False
    return cal, np.where(mask)[0]


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--sizes", nargs="+", type=int, default=[25, 50, 100, 200, 500])
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for arm, seed, df in existing_runs(a.arms, a.seeds[:1] if len(a.seeds) > 1 else a.seeds, a.root, a.base):
        conf, corr = df["conf_norm"].to_numpy(), df["correct_c"].to_numpy()
        groups = [np.asarray(ix) for ix in df.groupby("image_key").indices.values()]
        T_all = fit_temperature(conf, corr)
        ref = {"cw": cw_rate(apply_temperature(conf, T_all), corr, a.tau), "ece": ece(apply_temperature(conf, T_all), corr)}
        raw = {"cw": cw_rate(conf, corr, a.tau), "ece": ece(conf, corr)}
        for n in a.sizes:
            for _ in range(a.reps):
                cal, test = one_split(df, groups, n, rng)
                T = fit_temperature(conf[cal], corr[cal])
                p = apply_temperature(conf[test], T)
                rows.append({"arm": arm, "seed": seed, "n": n, "n_actual": len(cal), "T": T,
                             "cw": cw_rate(p, corr[test], a.tau), "ece": ece(p, corr[test]),
                             "cw_raw_test": cw_rate(conf[test], corr[test], a.tau)})
        print(f"{arm} seed {seed}: T_all {T_all:.2f}, raw cw {raw['cw']:.3f}, in-sample scaled cw {ref['cw']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "a8_runs.csv", index=False)
    q = res.groupby(["arm", "n"])[["T", "cw", "ece"]].quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = [f"{c}_{int(p * 100)}" for c, p in q.columns]
    q = q.reset_index()
    q.to_csv(out / "a8_summary.csv", index=False)
    print(q.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm, g in q.groupby("arm"):
        ax.plot(g["n"], g["cw_50"] * 100, marker="o", label=arm)
        ax.fill_between(g["n"], g["cw_10"] * 100, g["cw_90"] * 100, alpha=0.2)
    ax.set_xscale("log")
    ax.set(xlabel="labelled calibration items (log)", ylabel="cw after scaling, % (test items)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "a8_size_curve.png", dpi=160)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
