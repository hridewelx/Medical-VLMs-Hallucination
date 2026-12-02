"""A1: is the confidence change a rescaling or a prior shift? (binary items only)

For each fine-tuned run, fit z_ft = k * z_base + b, where z is the signed log-odds of 'yes'.
  k > 1 and b near 0 : rescaling (temperature scaling undoes it)
  b > 0              : a shift toward 'yes' on every item, i.e. a label prior
Also reports the mean shift z_ft - z_base separately for gold-yes and gold-no items.
Intervals are image-clustered bootstrap over the paired items.

    python a1_scale_vs_prior.py --arms R2 C DIST500 --seeds 0 1 2 --out out/a1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (add_common_args, binary_mask, cluster_bootstrap, existing_runs, load_arm, paired,
                    signed_logit_yes)


def prepare(base, ft):
    m = paired(base, ft)
    m = m[binary_mask(m)].reset_index(drop=True)
    m["zb"] = signed_logit_yes(m["pred_c_b"], m["conf_norm_b"])
    m["zf"] = signed_logit_yes(m["pred_c_f"], m["conf_norm_f"])
    m["gold_yes"] = m["gold"].astype(str).str.lower().eq("yes")
    return m


def stat(m: pd.DataFrame) -> np.ndarray:
    k, b = np.polyfit(m["zb"].to_numpy(), m["zf"].to_numpy(), 1)
    d = (m["zf"] - m["zb"]).to_numpy()
    gy = m["gold_yes"].to_numpy()
    return np.array([k, b, d[gy].mean() if gy.any() else np.nan, d[~gy].mean() if (~gy).any() else np.nan])


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_arm("R0", 0, Path(a.root), a.base)
    rows, curves = [], {}
    for arm, seed, ft in existing_runs(a.arms, a.seeds, a.root, a.base):
        m = prepare(base, ft)
        point, lo, hi = cluster_bootstrap(m, stat, n_boot=a.n_boot)
        rows.append({
            "arm": arm, "seed": seed, "n_binary": len(m),
            "yes_rate_base": float((m["pred_c_b"].str.lower() == "yes").mean()),
            "yes_rate_ft": float((m["pred_c_f"].str.lower() == "yes").mean()),
            "k": point[0], "k_lo": lo[0], "k_hi": hi[0], "b": point[1], "b_lo": lo[1], "b_hi": hi[1],
            "shift_gold_yes": point[2], "shift_gold_yes_lo": lo[2], "shift_gold_yes_hi": hi[2],
            "shift_gold_no": point[3], "shift_gold_no_lo": lo[3], "shift_gold_no_hi": hi[3],
        })
        if seed == a.seeds[0]:
            bins = pd.qcut(m["zb"], 10, duplicates="drop")
            curves[arm] = m.groupby(bins, observed=True)[["zb", "zf"]].mean()
    res = pd.DataFrame(rows)
    res.to_csv(out / "a1_scale_vs_prior.csv", index=False)
    print(res.round(3).to_string(index=False))
    print("\nHow to read: b interval excluding 0 with b > 0 = shift toward 'yes' (prior). k > 1 with b near 0 = rescaling.\n"
          "Check the yes-rate of the training pools before blaming the model for a yes-shift.")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    lim = [min(c["zb"].min() for c in curves.values()) - 0.5, max(c["zb"].max() for c in curves.values()) + 0.5]
    ax.plot(lim, lim, color="gray", lw=1, label="no change")
    for arm, c in curves.items():
        ax.plot(c["zb"], c["zf"], marker="o", label=arm)
    ax.set_xlabel("base log-odds of yes")
    ax.set_ylabel("fine-tuned log-odds of yes (decile means)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "a1_scale_vs_prior.png", dpi=160)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
