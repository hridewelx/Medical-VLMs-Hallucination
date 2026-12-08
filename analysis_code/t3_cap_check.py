"""T3-0: does the anchor's cap bind, and does the anchored adapter sit at the cap?

Inputs are predictions.csv files from evaluating on the TRAINING items of a rung (binary items only), for
  --base     the base model              (R0)
  --plain    the unanchored adapter      (R2RT: plain LoRA on the same 500 items)
  --anchored the anchored adapter        (DIST500, lambda = 1)

Files written by ladder/memorization_train_eval.py carry no question_type/subtype columns (they are binary by
construction) and carry a split column, so this script accepts that layout directly: it filters --split
(default train), fills the missing columns and derives correct_c when absent. It does not need
analysis_code/common.py, whose 8-column contract the memorisation files never satisfied.

MEASUREMENT CAVEAT (why --raw is the default and why the number it prints is an approximation).
conf_norm is the probability of the single predicted answer TOKEN divided by the mass on the valid answer
tokens. Therefore
    correct items: conf_norm * valid_mass == P(the predicted token) == P(gold token)      [exact]
    wrong items  : (1 - conf_norm) * valid_mass == valid_mass - P(the predicted token)
The right-hand side is the gold mass only when the candidate set has exactly two tokens. The evaluation uses
casing variants (yes/Yes/YES, no/No/NO), so for wrong items this understates the gold class mass whenever the
base spreads mass across several no-variants. The script prints the mass outside the candidate set
(1 - mean valid_mass) so the size of that error is visible. For a cap check the quantity the theory bounds is
the gold mass, so a wrong-item error matters; --no-raw (unnormalised conf_norm) is not a fix, it just swaps
one error for another.

    py t3_cap_check.py --base R0_train.csv --plain R2RT_train.csv --anchored DIST500_train.csv --lam 1.0
    py t3_cap_check.py --base-only --base R0_train.csv --lam 1.0     # just p_bar and the cap it implies

Prints "P_BAR=<value>" on the last line: that is the --p-bar argument make_t_configs.py needs.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cap import cap, lam_for_cap

REQUIRED = ["uid", "gold", "pred_c", "conf_norm"]


def load_train_predictions(path, split="train"):
    """Load a predictions CSV in either layout (battery or memorisation) and keep the binary rows."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; found {list(df.columns)}")
    df = df.copy()
    if split and "split" in df.columns:
        before = len(df)
        df = df[df["split"].astype(str).str.strip() == split]
        if df.empty:
            raise ValueError(f"{path}: no rows with split == {split!r} (file had {before} rows)")
    if "question_type" not in df.columns:
        df["question_type"] = "binary"
    if "subtype" not in df.columns:
        df["subtype"] = "closed_binary"
    gold = df["gold"].astype(str).str.strip().str.lower()
    pred = df["pred_c"].astype(str).str.strip().str.lower()
    df["gold"] = gold
    df["pred_c"] = pred
    df["correct_c"] = ((pred == gold).astype(int) if "correct_c" not in df.columns
                       else df["correct_c"].astype(int))
    df["conf_norm"] = df["conf_norm"].astype(float)
    keep = gold.isin(["yes", "no"]) & df["question_type"].astype(str).eq("binary")
    dropped = int((~keep).sum())
    if dropped:
        print(f"  {path}: dropping {dropped} non-binary rows")
    out = df[keep].sort_values("uid").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"{path}: no binary rows left after filtering")
    return out


def gold_prob(df, raw):
    """Approximate P(gold). Exact on correct items; see the module docstring for the wrong-item error."""
    c = df["correct_c"].to_numpy()
    p = np.where(c == 1, df["conf_norm"].to_numpy(), 1.0 - df["conf_norm"].to_numpy())
    if raw and "valid_mass" in df.columns:
        p = p * df["valid_mass"].to_numpy()
    return pd.Series(p, index=df["uid"].to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--plain")
    ap.add_argument("--anchored")
    ap.add_argument("--base-only", action="store_true",
                    help="only the base model's mean gold probability and the cap it implies; --plain/--anchored not needed")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--split", default="train", help="keep rows with this split value; empty string keeps all")
    ap.add_argument("--raw", action=argparse.BooleanOptionalAction, default=True,
                    help="multiply by valid_mass to approximate the raw token probability")
    a = ap.parse_args()
    need = ("base",) if a.base_only else ("base", "plain", "anchored")
    missing = [k for k in need if not getattr(a, k)]
    if missing:
        ap.error("missing required arguments: " + ", ".join("--" + k for k in missing))

    if a.base_only:
        d = load_train_predictions(a.base, a.split)
        pb = float(gold_prob(d, a.raw).mean())
        print(f"binary training items: {len(d)}")
        print(f"  base     n={len(d):4d} acc={d['correct_c'].mean():.4f} mean_conf={d['conf_norm'].mean():.4f} "
              f"wrong_items={int((d['correct_c'] == 0).sum())}")
        if "valid_mass" in d.columns:
            print(f"           mass outside the valid answer tokens: {1 - d['valid_mass'].mean():.4f}")
        print()
        print(f"mean base gold probability p_bar : {pb:.4f}")
        print(f"cap at lam={a.lam}: (1+lam*p_bar)/(1+lam): {float(cap(a.lam, pb)):.4f}")
        print(f"P_BAR={pb:.6f}")
        return

    dfs = {k: load_train_predictions(getattr(a, k), a.split) for k in ("base", "plain", "anchored")}
    p = {k: gold_prob(d, a.raw) for k, d in dfs.items()}
    uids = p["base"].index.intersection(p["plain"].index).intersection(p["anchored"].index)
    if len(uids) == 0:
        raise SystemExit("no common uids: the three files do not describe the same item set")

    pb, pp, pa = p["base"][uids], p["plain"][uids], p["anchored"][uids]
    c_item = cap(a.lam, pb.to_numpy())
    cap_mean = float(np.mean(c_item))
    gap = float(pa.mean() - cap_mean)

    print(f"binary training items in common: {len(uids)}")
    for k in ("base", "plain", "anchored"):
        d = dfs[k]
        n_wrong = int((d["correct_c"] == 0).sum())
        print(f"  {k:8s} n={len(d):4d} acc={d['correct_c'].mean():.4f} mean_conf={d['conf_norm'].mean():.4f} "
              f"wrong_items={n_wrong}")
        if "valid_mass" in d.columns:
            print(f"           mass outside the valid answer tokens: {1 - d['valid_mass'].mean():.4f}")
    print()
    print(f"mean base gold probability p_bar : {pb.mean():.4f}")
    print(f"cap at lam={a.lam}: mean of (1+lam p)/(1+lam): {cap_mean:.4f}")
    print(f"unanchored adapter mean gold prob : {pp.mean():.4f} -> cap binds: {pp.mean() > cap_mean}")
    print(f"anchored adapter mean gold prob  : {pa.mean():.4f} gap to cap {gap:+.4f}")

    if pp.mean() <= cap_mean:
        print("The unanchored adapter is already below the cap. The cap does not bind, so the cap story "
              "fails at this lambda.")
    if abs(gap) <= a.tol:
        print(f"P1 holds at lam={a.lam}: within {a.tol} of the cap.")
    elif gap > 0:
        print("Anchored value is ABOVE the cap by more than the tolerance: the theory is wrong for this setup.")
    else:
        print("Anchored value is BELOW the cap by more than the tolerance: the anchor binds harder than the "
              "formula says, or the run is under-fit.")
    for c in (0.8, 0.85, 0.9):
        try:
            print(f"lambda that gives mean cap {c}: {float(lam_for_cap(c, pb.mean())):.2f}")
        except ValueError:
            pass
    print(f"P_BAR={float(pb.mean()):.6f}")


if __name__ == "__main__":
    main()
