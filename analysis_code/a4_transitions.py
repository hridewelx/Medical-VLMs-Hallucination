"""A4: transition tables. For each run versus base: b = base right and fine-tuned wrong, c = base wrong and
fine-tuned right, net = c - b, churn = b + c. Intervals: image-clustered bootstrap (items share images)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import add_common_args, cluster_bootstrap, existing_runs, load_arm, paired


def stat(m: pd.DataFrame) -> np.ndarray:
    cb, cf = m["correct_c_b"].to_numpy(), m["correct_c_f"].to_numpy()
    b = np.sum((cb == 1) & (cf == 0))
    c = np.sum((cb == 0) & (cf == 1))
    n = len(m)
    return np.array([b, c, c - b, b + c, (b + c) / n, (c - b) / n])


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_arm("R0", 0, Path(a.root), a.base)
    rows = []
    for arm, seed, ft in existing_runs(a.arms, a.seeds, a.root, a.base):
        m = paired(base, ft)
        for qt, sub in [("all", m)] + [(q, m[m.question_type == q].reset_index(drop=True)) for q in m.question_type.unique()]:
            p, lo, hi = cluster_bootstrap(sub, stat, n_boot=a.n_boot)
            rows.append({"arm": arm, "seed": seed, "items": qt, "n": len(sub), "b_lost": p[0], "c_gained": p[1],
                         "net": p[2], "net_lo": lo[2], "net_hi": hi[2], "churn": p[3], "churn_frac": p[4],
                         "net_frac": p[5]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "a4_transitions.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(f"\nwritten: {out / 'a4_transitions.csv'}")


if __name__ == "__main__":
    main()
