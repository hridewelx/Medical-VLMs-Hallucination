"""T3-0: does the anchor's cap bind, and does the anchored adapter sit at the cap?

Inputs are predictions.csv files from evaluating on the TRAINING items of a rung (binary items only), for
  --base      the base model
  --plain     the unanchored adapter (e.g. R2)
  --anchored  the anchored adapter (e.g. DIST500)
Produce them with the repository's memorisation script (it rebuilds the realised draw and evaluates on trained items).

Gold probability among the two valid tokens is conf_norm when the answer is right and 1 - conf_norm when it is wrong;
multiplying by valid_mass gives the raw next-token probability to within the mass on the other variants. Multiple-choice items
are dropped, because the gold probability of a wrong multi-way answer is not recoverable from conf_norm alone.

    python t3_cap_check.py --base base_train.csv --plain R2_train.csv --anchored DIST500_train.csv --lam 1.0
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cap import cap, lam_for_cap
from common import binary_mask, load_predictions


def gold_prob(df: pd.DataFrame, raw: bool) -> pd.Series:
    p = np.where(df["correct_c"].to_numpy() == 1, df["conf_norm"], 1.0 - df["conf_norm"])
    if raw and "valid_mass" in df:
        p = p * df["valid_mass"].to_numpy()
    return pd.Series(p, index=df["uid"].to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--anchored", required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--raw", action=argparse.BooleanOptionalAction, default=True,
                    help="multiply by valid_mass to approximate the raw token probability")
    a = ap.parse_args()
    dfs = {k: load_predictions(getattr(a, k)) for k in ("base", "plain", "anchored")}
    dfs = {k: d[binary_mask(d)] for k, d in dfs.items()}
    p = {k: gold_prob(d, a.raw) for k, d in dfs.items()}
    uids = p["base"].index.intersection(p["plain"].index).intersection(p["anchored"].index)
    print(f"binary training items in common: {len(uids)}")
    pb, pp, pa = p["base"][uids], p["plain"][uids], p["anchored"][uids]
    c_item = cap(a.lam, pb.to_numpy())
    cap_mean = float(np.mean(c_item))
    print(f"mean base gold probability p_bar     : {pb.mean():.3f}")
    print(f"cap at lam={a.lam}: mean of (1+lam p)/(1+lam): {cap_mean:.3f}")
    print(f"unanchored adapter mean gold prob    : {pp.mean():.3f}  -> cap binds: {pp.mean() > cap_mean}")
    print(f"anchored adapter mean gold prob      : {pa.mean():.3f}  gap to cap {pa.mean() - cap_mean:+.3f}")
    if pp.mean() <= cap_mean:
        print("The unanchored adapter is already below the cap. The cap does not bind, so the cap story fails at this lambda.")
    gap = pa.mean() - cap_mean
    if abs(gap) <= a.tol:
        print(f"P1 holds at lam={a.lam}: within {a.tol} of the cap.")
    elif gap > 0:
        print("Anchored value is ABOVE the cap by more than the tolerance: the theory is wrong for this setup.")
    else:
        print("Anchored value is BELOW the cap by more than the tolerance: the anchor binds harder than the formula says, or the run is under-fit.")
    for c in (0.8, 0.85, 0.9):
        try:
            print(f"lambda that gives mean cap {c}: {float(lam_for_cap(c, pb.mean())):.2f}")
        except ValueError:
            pass


if __name__ == "__main__":
    main()
