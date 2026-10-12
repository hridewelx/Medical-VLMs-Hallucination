"""Paired comparison of a base model and its medical fine-tune on the same frozen battery."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import STATS, cluster_ci


def find_run(paths, name):
    r = paths.e0 / name
    return r if (r / "predictions.csv").exists() else None


def check_pair(rb, rm):
    """Refuse to compare runs that differ in dtype or battery; warn if decoding differs."""
    ri = lambda r: json.load(open(r / "run_info.json")) if (r / "run_info.json").exists() else {}
    a, m = ri(rb), ri(rm)
    if not a or not m:
        print("WARNING: run_info.json missing for one run, so dtype and battery match were not checked."); return
    for k in ("dtype", "manifest_sha"):
        assert a.get(k) == m.get(k), f"The pair differs in {k}: {a.get(k)} vs {m.get(k)}. Rerun one side so both match before comparing."
    dif = {k: (a["cfg"].get(k), m["cfg"].get(k)) for k in ("max_new_tokens", "seed", "n_samples", "temperature") if a["cfg"].get(k) != m["cfg"].get(k)}
    if dif: print("WARNING: decoding config differs between the pair:", dif)


def compare(paths, base_dir, med_dir, boots=500):
    rb, rm = find_run(paths, base_dir), find_run(paths, med_dir)
    if rb is None or rm is None:
        print("Pair not complete yet:", {base_dir: rb, med_dir: rm}); return None
    check_pair(rb, rm)
    A = pd.read_csv(rb / "predictions.csv").set_index("uid"); B = pd.read_csv(rm / "predictions.csv").set_index("uid")
    J = A[["image_key", "correct", "conf_first", "pred"]].join(B[["correct", "conf_first", "pred"]], lsuffix="_base", rsuffix="_med", how="inner").reset_index()
    print(f"paired items: {len(J)} (same frozen battery) | discordant: base-only correct {((J.correct_base==1)&(J.correct_med==0)).sum()}, "
          f"medical-only correct {((J.correct_base==0)&(J.correct_med==1)).sum()}")
    fmt_base = f"{1 - J.pred_base.isna().mean():.3f}"
    fmt_med = f"{1 - J.pred_med.isna().mean():.3f}"
    diff = lambda fn: (lambda d: fn(d.conf_first_med.values, d.correct_med.values) - fn(d.conf_first_base.values, d.correct_base.values))
    out = []
    for nm in ("acc", "ece10", "mean_conf_wrong", "cw@0.5", "cw@0.7", "cw@0.8", "cw@0.9"):
        e, lo, hi = cluster_ci(J, diff(STATS[nm]), B=boots)
        out.append({"stat (medical minus base)": nm, "diff": e, "ci_low": lo, "ci_high": hi, "excludes_0": not (lo <= 0 <= hi)})
    # the accuracy row above counts answers the parser cannot read as wrong, so part of it can be
    # answer style rather than knowledge. Same statistic on the items both models answered.
    K = J[J.pred_base.notna() & J.pred_med.notna()]
    if len(K) > 30:
        e, lo, hi = cluster_ci(K, diff(STATS["acc"]), B=boots)
        out.append({"stat (medical minus base)": "acc (both answered, n=%d)" % len(K), "diff": e,
                    "ci_low": lo, "ci_high": hi, "excludes_0": not (lo <= 0 <= hi)})
    P = pd.DataFrame(out); print(P.round(4).to_string(index=False))
    P.to_csv(paths.e0 / f"paired_{base_dir}_vs_{med_dir}.csv", index=False)
    print(f"\nformat_ok_rate base {fmt_base} vs medical {fmt_med}, so the first accuracy row counts a "
          f"different share of unreadable answers as wrong for each model. The 'both answered' row is "
          f"the knowledge comparison; quote it next to the headline, not instead of it.")
    print("\nReport this whichever way it falls, then check it against E0_RULE in e0/config.py.")
    fig, ax = plt.subplots(figsize=(5.8, 1.0 + 0.45 * len(P))); y = np.arange(len(P))
    ax.errorbar(P["diff"], y, xerr=[P["diff"] - P["ci_low"], P["ci_high"] - P["diff"]], fmt="o", color="black", capsize=3, lw=1.2)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(P["stat (medical minus base)"], fontsize=8)
    ax.set_xlabel(f"{med_dir} minus {base_dir}"); ax.set_title("paired differences, 95% CI", fontsize=9)
    fig.savefig(paths.e0 / f"paired_{base_dir}_vs_{med_dir}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return P
