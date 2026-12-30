"""A12: split the rise in confident-wrong into a part recalibration can remove and a part it cannot.

k_b = items the base answers at tau; H_f* = fine-tuned errors among its k_b most confident items, over n.
    H_f - H_b = (H_f - H_f*) [removable] + (H_f* - H_b) [not removable by any monotone map]
Ties use the exact expectation, not sampling.

    python a12_recalibration_floor.py --arms R2 C DIST500 --seeds 0 1 2 --out out/a12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import add_common_args, apply_temperature, cw_rate, existing_runs, fit_temperature, load_arm, t_interval


def expected_errors_top_k(conf, wrong, k: int) -> float:
    """Expected errors among the top-k most confident items (exact under random tie-breaks)."""
    conf, wrong = np.asarray(conf, float), np.asarray(wrong, int)
    if k <= 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    c, w = conf[order], wrong[order]
    uniq, start, counts = np.unique(-c, return_index=True, return_counts=True)  # ascending -c = descending confidence
    errs, seen = 0.0, 0
    for s, m in zip(start, counts):
        take = min(m, k - seen)
        errs += w[s:s + m].sum() * take / m
        seen += take
        if seen >= k:
            break
    return float(errs)


def split(conf_b, corr_b, conf_f, corr_f, tau):
    n = len(conf_b)
    wb, wf = 1 - np.asarray(corr_b), 1 - np.asarray(corr_f)
    k_b, k_f = int(np.sum(np.asarray(conf_b) >= tau)), int(np.sum(np.asarray(conf_f) >= tau))
    h_b, h_f = float(np.mean((np.asarray(conf_b) >= tau) & (wb == 1))), float(np.mean((np.asarray(conf_f) >= tau) & (wf == 1)))
    h_star = expected_errors_top_k(conf_f, wf, k_b) / n
    total = h_f - h_b
    out = {"H_base": h_b, "H_ft": h_f, "H_floor": h_star, "total": total, "removable": h_f - h_star,
           "not_removable": h_star - h_b, "coverage_base": k_b / n, "coverage_ft": k_f / n}
    out["removable_share"] = out["removable"] / total if abs(total) > 0.005 else np.nan
    assert abs(out["removable"] + out["not_removable"] - total) < 1e-12
    return out


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_arm("R0", 0, Path(a.root), a.base)
    rows = []
    for arm, seed, ft in existing_runs(a.arms, a.seeds, a.root, a.base):
        m = base.merge(ft, on="uid", suffixes=("_b", "_f"))
        r = split(m.conf_norm_b, m.correct_c_b, m.conf_norm_f, m.correct_c_f, a.tau)
        T = fit_temperature(m.conf_norm_f, m.correct_c_f)  # full-sample fit, for comparison
        scaled = apply_temperature(m.conf_norm_f, T)
        r["H_ft_temperature_scaled"] = cw_rate(scaled, m.correct_c_f, a.tau)
        r["coverage_temperature_scaled"] = float(np.mean(np.asarray(scaled) >= a.tau))
        r["T"] = T
        rows.append({"arm": arm, "seed": seed, **r})
    res = pd.DataFrame(rows)
    res.to_csv(out / "a12_runs.csv", index=False)
    summ = []
    for arm, g in res.groupby("arm", sort=False):
        row = {"arm": arm, "n_seeds": len(g)}
        for col in ["total", "removable", "not_removable", "removable_share", "H_floor", "H_ft_temperature_scaled"]:
            mean, lo, hi = t_interval(g[col].dropna()) if g[col].notna().sum() > 1 else (g[col].mean(), np.nan, np.nan)
            row.update({col: mean, col + "_lo": lo, col + "_hi": hi})
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "a12_summary.csv", index=False)
    print(summ[["arm", "n_seeds", "total", "removable", "not_removable", "removable_share", "H_floor", "H_ft_temperature_scaled"]].round(4).to_string(index=False))
    print("\nH_floor is the lowest cw any monotone recalibration can reach at the base's coverage (coverage_base).\n"
          "H_ft_temperature_scaled is measured at the fixed threshold tau, so it can sit at a different coverage and\n"
          "fall below H_floor; that is a different operating point, not a violation of the bound. Compare at equal\n"
          "coverage (or read coverage_temperature_scaled in a12_runs.csv) before drawing a conclusion.")


if __name__ == "__main__":
    main()
