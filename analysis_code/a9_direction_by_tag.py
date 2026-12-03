"""A9: confident false-yes against confident false-no, by content tag (binary items only).

false-yes: gold 'no', predicted 'yes', confidence >= tau (an invented finding). false-no: the reverse.
Rates are shares of the binary items in the group. Differences against base use image-clustered bootstrap.
The committed report_slices.csv may already hold some of this, so compare before trusting either.

    python a9_direction_by_tag.py --arms R2 C DIST500 --seeds 0 --out out/a9
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import add_common_args, binary_mask, cluster_bootstrap, existing_runs, load_arm, paired


def stat_factory(tau):
    def stat(m):
        out = []
        for s in ("b", "f"):
            conf = m[f"conf_norm_{s}"].to_numpy()
            pred = m[f"pred_c_{s}"].astype(str).str.lower().to_numpy()
            gold = m["gold"].astype(str).str.lower().to_numpy()
            out += [np.mean((gold == "no") & (pred == "yes") & (conf >= tau)),
                    np.mean((gold == "yes") & (pred == "no") & (conf >= tau))]
        fy_b, fn_b, fy_f, fn_f = out
        return np.array([fy_b, fy_f, fy_f - fy_b, fn_b, fn_f, fn_f - fn_b])
    return stat


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_arm("R0", 0, Path(a.root), a.base)
    stat = stat_factory(a.tau)
    rows = []
    for arm, seed, ft in existing_runs(a.arms, a.seeds, a.root, a.base):
        m = paired(base, ft)
        m = m[binary_mask(m)].reset_index(drop=True)
        groups = [("all", m)] + [(t, m[m.subtype == t].reset_index(drop=True)) for t in sorted(m.subtype.unique())]
        for tag, sub in groups:
            if len(sub) < 20:
                continue
            p, lo, hi = cluster_bootstrap(sub, stat, n_boot=a.n_boot)
            rows.append({"arm": arm, "seed": seed, "tag": tag, "n_binary": len(sub),
                         "false_yes_base": p[0], "false_yes_ft": p[1], "d_false_yes": p[2], "d_false_yes_lo": lo[2], "d_false_yes_hi": hi[2],
                         "false_no_base": p[3], "false_no_ft": p[4], "d_false_no": p[5], "d_false_no_lo": lo[5], "d_false_no_hi": hi[5]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "a9_direction_by_tag.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(f"\nwritten: {out / 'a9_direction_by_tag.csv'}")


if __name__ == "__main__":
    main()
