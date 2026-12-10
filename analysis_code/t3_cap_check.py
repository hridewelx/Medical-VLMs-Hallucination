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

--lam is the KL weight of the --anchored adapter; the default 1.0 is DIST500. For another weight pass its own file
and its own --lam (0.25, 0.5, 2, 4 for DISTL025, DISTL05, DISTL2, DISTL4). To check all weights in one go and get the
P2 ordering as well, give --sweep LAM=PATH pairs (each file is that lambda's adapter evaluated on the SAME training
items as --base and --plain, i.e. the seed-0 draw), with --base and --plain as before and no --anchored:

    py t3_cap_check.py --base R0_train.csv --plain R2RT_train.csv --sweep 0.25=L025_train.csv 0.5=L05_train.csv 1=DIST500_train.csv 2=L2_train.csv 4=L4_train.csv

Prints "P_BAR=<value>" on the last line: that is the --p-bar argument make_t_configs.py / make_ls_queue.py need.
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


def parse_sweep(items):
    """['0.25=a.csv', '1=b.csv'] -> {0.25: 'a.csv', 1.0: 'b.csv'}"""
    out = {}
    for it in items:
        lam_s, sep, path = it.partition("=")
        if not sep or not path:
            raise SystemExit(f"--sweep expects LAM=PATH, got {it!r}")
        lam = float(lam_s)
        if lam in out:
            raise SystemExit(f"--sweep gives lambda {lam:g} twice")
        out[lam] = path
    return out


def run_sweep(a):
    """P1 at every lambda and P2 across lambdas, on one shared set of training items."""
    sweep = parse_sweep(a.sweep)
    base = load_train_predictions(a.base, a.split)
    plain = load_train_predictions(a.plain, a.split)
    p_base, p_plain = gold_prob(base, a.raw), gold_prob(plain, a.raw)
    p_anch = {lam: gold_prob(load_train_predictions(path, a.split), a.raw) for lam, path in sweep.items()}
    uids = p_base.index.intersection(p_plain.index)
    for s in p_anch.values():
        uids = uids.intersection(s.index)
    if len(uids) == 0:
        raise SystemExit("no common uids: the files do not describe the same item set")
    pb, pp = p_base[uids], p_plain[uids]
    print(f"binary training items in common: {len(uids)}")
    print(f"mean base gold probability p_bar : {pb.mean():.4f}")
    print(f"unanchored adapter mean gold prob : {pp.mean():.4f}")
    print(f"tolerance {a.tol}\n")
    print(f"{'lambda':>8} {'cap':>8} {'observed':>9} {'gap':>8} {'binds':>6}  P1")
    rows = []
    for lam in sorted(p_anch):
        cap_mean = float(np.mean(cap(lam, pb.to_numpy())))
        obs = float(p_anch[lam][uids].mean())
        gap, binds = obs - cap_mean, bool(pp.mean() > cap_mean)
        if not binds:
            verdict = "n/a (cap does not bind)"
        elif abs(gap) <= a.tol:
            verdict = "holds"
        elif gap > 0:
            verdict = "MISS: above the cap (theory wrong for this setup)"
        else:
            verdict = "MISS: below the cap (binds harder than the formula, or under-fit)"
        rows.append((lam, cap_mean, obs, gap, binds, verdict))
        print(f"{lam:8g} {cap_mean:8.4f} {obs:9.4f} {gap:+8.4f} {str(binds):>6}  {verdict}")
    binding = [r for r in rows if r[4]]
    print()
    if not binding:
        print("P1: no lambda binds, so the cap story fails at every weight tested.")
    elif all(r[5] == "holds" for r in binding):
        print(f"P1 holds at every binding lambda ({', '.join(f'{r[0]:g}' for r in binding)}).")
    else:
        print("P1 FAILS at lambda " + ", ".join(f"{r[0]:g}" for r in binding if r[5] != "holds") + " (pre-registered rule: any miss is a fail).")
    obs_by_lam = [r[2] for r in rows]
    falls = all(obs_by_lam[i + 1] <= obs_by_lam[i] for i in range(len(obs_by_lam) - 1))
    print("P2 (observed value falls as lambda rises): " + ("hit" if falls else "miss") + f"  observed = {[round(v, 4) for v in obs_by_lam]}")
    print("(P2 and P3 are directional and do not rescue a P1 fail. P3 needs the battery cw@0.8 and accuracy per lambda: use arms_seed_summary.csv.)")
    print(f"P_BAR={float(pb.mean()):.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--plain")
    ap.add_argument("--anchored")
    ap.add_argument("--base-only", action="store_true",
                    help="only the base model's mean gold probability and the cap it implies; --plain/--anchored not needed")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--sweep", nargs="+", metavar="LAM=PATH",
                    help="check several lambdas at once (needs --base and --plain; replaces --anchored/--lam)")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--split", default="train", help="keep rows with this split value; empty string keeps all")
    ap.add_argument("--raw", action=argparse.BooleanOptionalAction, default=True,
                    help="multiply by valid_mass to approximate the raw token probability")
    a = ap.parse_args()
    if a.sweep and (a.base_only or a.anchored):
        ap.error("--sweep cannot be combined with --base-only or --anchored")
    need = ("base",) if a.base_only else (("base", "plain") if a.sweep else ("base", "plain", "anchored"))
    missing = [k for k in need if not getattr(a, k)]
    if missing:
        ap.error("missing required arguments: " + ", ".join("--" + k for k in missing))

    if a.sweep:
        run_sweep(a)
        return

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
