"""A5 + A7: risk-coverage curves and AURC, confident-wrong against threshold (threshold drift), reliability diagrams.

The thesis is that the confidence scale moves while ranking mostly does not. Risk at fixed coverage tests ranking;
cw(tau) shows what a fixed threshold means after fine-tuning.

    python a5_a7_curves.py --arms R2 C DIST500 --seed 0 --out out/a5_a7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import add_common_args, auroc, cw_rate, ece, load_arm, risk_coverage


def reliability(conf, correct, bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum():
            rows.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return pd.DataFrame(rows, columns=["conf", "acc", "n"])


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-shuffles", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = ["R0"] + [x for x in a.arms if x != "R0"]
    taus = np.round(np.arange(0.5, 0.995, 0.01), 3)
    covs = np.linspace(0.1, 1.0, 10)
    summary, rc_rows, cw_rows, rel_rows = [], [], [], []
    for name in names:
        try:
            df = load_arm(name, 0 if name == "R0" else a.seed, Path(a.root), a.base)
        except FileNotFoundError as e:
            print("skip", name, e)
            continue
        conf, corr = df["conf_norm"].to_numpy(), df["correct_c"].to_numpy()
        cv, risk, aurc = risk_coverage(conf, corr, covs, a.n_shuffles)
        summary.append({"run": name, "n": len(df), "accuracy": corr.mean(), "cw@tau": cw_rate(conf, corr, a.tau),
                        "ece10": ece(conf, corr), "auroc": auroc(conf, corr), "aurc": aurc,
                        "risk@50": float(risk[np.argmin(abs(cv - 0.5))])})
        rc_rows += [{"run": name, "coverage": c, "risk": r} for c, r in zip(cv, risk)]
        cw_rows += [{"run": name, "tau": t, "cw": cw_rate(conf, corr, t)} for t in taus]
        r = reliability(conf, corr)
        r.insert(0, "run", name)
        rel_rows.append(r)
    pd.DataFrame(summary).to_csv(out / "a5_summary.csv", index=False)
    rc, cw, rel = pd.DataFrame(rc_rows), pd.DataFrame(cw_rows), pd.concat(rel_rows)
    rc.to_csv(out / "a5_risk_coverage.csv", index=False)
    cw.to_csv(out / "a7_cw_vs_tau.csv", index=False)
    rel.to_csv(out / "a5_reliability.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for name, g in cw.groupby("run", sort=False):
        ax[0].plot(g["tau"], g["cw"] * 100, label=name)
    ax[0].axvline(a.tau, color="gray", ls=":")
    ax[0].set(xlabel="confidence threshold tau", ylabel="confident-wrong, % of battery", title="A7: threshold drift")
    for name, g in rc.groupby("run", sort=False):
        ax[1].plot(g["coverage"] * 100, g["risk"] * 100, marker="o", label=name)
    ax[1].set(xlabel="coverage, %", ylabel="error rate among answered, %", title="A5: risk at fixed coverage")
    ax[2].plot([0, 1], [0, 1], color="gray", lw=1)
    for name, g in rel.groupby("run", sort=False):
        ax[2].plot(g["conf"], g["acc"], marker="o", label=name)
    ax[2].set(xlabel="mean confidence in bin", ylabel="accuracy in bin", title="reliability (10 bins)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "a5_a7_curves.png", dpi=160)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
