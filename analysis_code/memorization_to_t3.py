"""Convert memorization_* prediction CSVs into the schema analysis_code/common.load_predictions
expects, and (optionally) run a zero-GPU SCREEN of the T3 cap.

Why a separate script: t3_cap_check.py and common.py stay untouched.  This script only
  * keeps rows of one split (default: train),
  * keeps closed binary items (gold is yes/no),
  * adds question_type="binary" and subtype="closed_binary" when missing,
  * writes a CSV that has every column load_predictions requires plus the original ones
    (valid_mass is kept, t3_cap_check needs it).

Usage
  python memorization_to_t3.py IN.csv OUT.csv [--split train]
  python memorization_to_t3.py --screen BASE.csv ADAPTER.csv [--lam 1.0] [--boot 2000]

The screen compares  mean p(gold class) on the training items for the adapter  with the cap
(1 + lam * p_base) / (1 + lam).  p(gold class) is approximated as conf_norm * valid_mass when
the constrained answer is right and (1 - conf_norm) * valid_mass when it is wrong.  That is the
mass on the gold CLASS (all casing variants), measured under the memorization eval prompt, not
the exact teacher-forced gold-token probability.  Use it to decide whether the cap can bind
(is the gap far larger than 0.05?), not as the P1 measurement.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

REQUIRED = ["uid", "image_key", "question_type", "subtype", "gold", "pred_c", "conf_norm", "correct_c"]


def _as01(s: pd.Series) -> pd.Series:
    m = {True: 1, False: 0, "True": 1, "False": 0, "true": 1, "false": 0, "1": 1, "0": 0, 1: 1, 0: 0}
    out = s.map(m)
    if out.isna().any():
        bad = s[out.isna()].unique()[:5]
        raise ValueError(f"correct_c has values I cannot read as 0/1: {list(bad)}")
    return out.astype(int)


def convert(df: pd.DataFrame, split: str | None = "train") -> pd.DataFrame:
    df = df.copy()
    if split is not None:
        if "split" not in df.columns:
            raise ValueError("no 'split' column; pass --split '' to keep every row")
        df = df[df["split"] == split]
    if df.empty:
        raise ValueError(f"no rows left after split == {split!r}")
    binary = df["gold"].astype(str).str.strip().str.lower().isin({"yes", "no"})
    df = df[binary].copy()
    if df.empty:
        raise ValueError("no binary (yes/no) rows")
    if "question_type" not in df.columns:
        df["question_type"] = "binary"
    if "subtype" not in df.columns:
        df["subtype"] = "closed_binary"
    df["correct_c"] = _as01(df["correct_c"])
    df["uid"] = df["uid"].astype(str)
    df["image_key"] = df["image_key"].astype(str)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"still missing columns {missing}")
    if df["uid"].duplicated().any():
        raise ValueError("duplicate uid after filtering; refusing to continue")
    if df[["conf_norm", "correct_c"]].isna().any().any():
        raise ValueError("NaN in conf_norm or correct_c")
    return df.reset_index(drop=True)


def gold_class_mass(df: pd.DataFrame) -> np.ndarray:
    """Approximate mass on the gold CLASS: conf_norm * valid_mass if right, else (1-conf_norm) * valid_mass.
    Two answer classes only, which is true for yes/no."""
    vm = df["valid_mass"].to_numpy(float)
    c = df["conf_norm"].to_numpy(float)
    ok = df["correct_c"].to_numpy(int) == 1
    return np.where(ok, c, 1.0 - c) * vm


def _boot_mean(x: np.ndarray, groups: np.ndarray, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    means = []
    for _ in range(n):
        pick = rng.choice(ug, size=len(ug), replace=True)
        means.append(np.concatenate([x[idx[g]] for g in pick]).mean())
    return np.percentile(means, [2.5, 97.5])


def screen(base_csv: str, adapter_csv: str, lam: float, n_boot: int, split: str | None = "train"):
    b = convert(pd.read_csv(base_csv), split)
    a = convert(pd.read_csv(adapter_csv), split)
    both = sorted(set(b["uid"]) & set(a["uid"]))
    b, a = b.set_index("uid").loc[both].reset_index(), a.set_index("uid").loc[both].reset_index()
    pb, pa = gold_class_mass(b), gold_class_mass(a)
    cap = (1 + lam * pb) / (1 + lam)
    groups = a["image_key"].to_numpy()
    print(f"items scored: {len(both)}  images: {len(np.unique(groups))}  lam = {lam}")
    print(f"mean p(gold class)  base     : {pb.mean():.3f}")
    print(f"mean p(gold class)  adapter  : {pa.mean():.3f}")
    print(f"cap (1+lam*p_base)/(1+lam)   : {cap.mean():.3f}")
    gap = pa - cap
    lo, hi = _boot_mean(gap, groups, n_boot)
    print(f"adapter - cap                : {gap.mean():+.3f}  95% image bootstrap [{lo:+.3f}, {hi:+.3f}]")
    print(f"accuracy base / adapter      : {b['correct_c'].mean():.3f} / {a['correct_c'].mean():.3f}")
    print(f"mean conf_norm base / adapter: {b['conf_norm'].mean():.3f} / {a['conf_norm'].mean():.3f}")
    if gap.mean() > 0.05:
        print("-> unanchored adapter sits above the cap by more than 0.05: the cap CAN bind at this lam.")
    else:
        print("-> unanchored adapter is within 0.05 of (or below) the cap: the cap does not bind here;"
              " the T3 story fails at this lam. Check with the exact teacher-forced measurement before dropping it.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="IN.csv OUT.csv   (or BASE.csv ADAPTER.csv with --screen)")
    ap.add_argument("--split", default="train", help="split to keep; '' keeps all rows")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    split = args.split or None
    if len(args.paths) != 2:
        ap.error("need exactly two paths")
    if args.screen:
        screen(args.paths[0], args.paths[1], args.lam, args.boot, split)
        return 0
    out = convert(pd.read_csv(args.paths[0]), split)
    out.to_csv(args.paths[1], index=False)
    print(f"wrote {len(out)} rows, {out['image_key'].nunique()} images -> {args.paths[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
