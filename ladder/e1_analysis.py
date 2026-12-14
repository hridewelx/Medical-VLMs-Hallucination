"""E1: apply PREREG_NOTE_E1_OM7.md section 7 to the OM7 evaluations. CPU.

  py e1_analysis.py

Reads outputs/e1/<model>/<run>/predictions.csv and run_info.json, and each run's report_overall.csv (constrained
instrument). Every run must be the full frozen item set (hash and count checked). Writes, under outputs/e1/<model>/:
  e1_runs.csv        one row per run: acc, mean_conf, ece10, cw@0.8 and AUROC (constrained instrument), from report_overall.csv
  e1_contrasts.csv   each registered contrast: pooled difference in points, bootstrap interval, positive modalities, per seed
  e1_by_modality.csv cw@0.8 per arm (seed mean) and modality, in percent, and every contrast per modality
Prints the verdict for C minus R0. Arms with missing runs are skipped and listed; the verdict needs R0 and all three C runs.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_lib as E

MODEL = "qwen25vl_3b"


def load_run(run, root, expect_sha, n_items):
    d = Path(root) / run
    if not (d / "predictions.csv").exists():
        return None
    info = json.load(open(d / "run_info.json"))
    assert info["items_sha256"] == expect_sha, f"{run}: evaluated on items {info['items_sha256']}, not the frozen set"
    df = pd.read_csv(d / "predictions.csv").sort_values("uid").reset_index(drop=True)
    assert len(df) == n_items and df.uid.is_unique, f"{run}: {len(df)} rows, expected {n_items}"
    rep = next(r for r in csv.DictReader(open(d / "report_overall.csv")) if r["instrument"] == "token_prob_constrained")
    summary = {"run": run, "n": len(df), "acc": float(rep["acc"]), "mean_conf": float(rep["mean_conf"]),
               "ece10": float(rep["ece10"]), "cw08_pct": 100 * float(rep["cw@0.8"]), "auroc": float(rep["auroc"])}
    df["cw"] = E.cw(df.conf_norm, df.correct_c)
    assert abs(100 * df.cw.mean() - summary["cw08_pct"]) < 1e-6, f"{run}: cw@0.8 from predictions differs from the report"
    return df[["uid", "subtype", "cw", "correct_c", "conf_norm"]], summary


def arm_items(arm, runs):
    """Per-item confident-wrong indicator averaged over the arm's seeds (section 7), or None if a run is missing."""
    frames = [runs.get(r) for r in E.ARMS[arm]]
    if any(f is None for f in frames):
        return None
    base = frames[0][["uid", "subtype"]].copy()
    for f in frames[1:]:
        assert (f.uid.values == base.uid.values).all(), "runs are not aligned on uid"
    base["cw"] = np.mean([f.cw.values for f in frames], axis=0)
    return base


def contrast(a, b, runs, n_boot=E.N_BOOT):
    A, B = arm_items(a, runs), arm_items(b, runs)
    if A is None or B is None:
        return None, None
    d = A.cw.values - B.cw.values
    m, lo, hi = E.bootstrap_mean_ci(d, n_boot=n_boot)
    per_mod = pd.Series(d, index=A.subtype.values).groupby(level=0).mean() * 100
    per_mod = per_mod.reindex(list(E.MODALITIES))
    seeds = []
    for k in range(3):
        ra = E.ARMS[a][min(k, len(E.ARMS[a]) - 1)]; rb = E.ARMS[b][min(k, len(E.ARMS[b]) - 1)]
        seeds.append(100 * (runs[ra].cw.mean() - runs[rb].cw.mean()))
    row = {"contrast": f"{a} - {b}", "pooled_pts": 100 * m, "lo_pts": 100 * lo, "hi_pts": 100 * hi,
           "positive_modalities": int((per_mod > 0).sum()), "seed0_pts": seeds[0], "seed1_pts": seeds[1], "seed2_pts": seeds[2]}
    return row, per_mod


def analyse(root=None, expect_sha=None, n_items=1225, n_boot=E.N_BOOT):
    root = Path(root or E.OUT_ROOT / MODEL)
    expect_sha = expect_sha or E.EXPECT_ITEMS_SHA256
    runs, summaries, missing = {}, [], []
    for r in E.RUN_ORDER:
        got = load_run(r, root, expect_sha, n_items)
        if got is None:
            missing.append(r); continue
        runs[r], s = got
        summaries.append(s)
    arm_mod = {}
    for arm in E.ARMS:
        A = arm_items(arm, runs)
        if A is not None:
            arm_mod[arm] = (A.groupby("subtype").cw.mean() * 100).reindex(list(E.MODALITIES))
    rows, mods = [], {}
    for a, b in E.CONTRASTS:
        row, per_mod = contrast(a, b, runs, n_boot)
        if row is not None:
            rows.append(row); mods[row["contrast"]] = per_mod
    verdict = None
    c = next((r for r in rows if r["contrast"] == "C - R0"), None)
    if c is not None:
        verdict = E.verdict(c["pooled_pts"], c["lo_pts"], c["hi_pts"], c["positive_modalities"])
    by_mod = pd.DataFrame({**{f"cw08_pct {k}": v for k, v in arm_mod.items()}, **{f"diff_pts {k}": v for k, v in mods.items()}})
    return pd.DataFrame(summaries), pd.DataFrame(rows), by_mod, verdict, missing


def main():
    root = E.OUT_ROOT / MODEL
    runs, contrasts, by_mod, verdict, missing = analyse(root)
    runs.to_csv(root / "e1_runs.csv", index=False)
    contrasts.to_csv(root / "e1_contrasts.csv", index=False)
    by_mod.to_csv(root / "e1_by_modality.csv", index_label="modality")
    pd.set_option("display.width", 200)
    print("=== runs (constrained instrument; cw08 in %) ===\n" + runs.round(4).to_string(index=False))
    print("\n=== contrasts (percentage points; 95% item bootstrap, 10,000 resamples, seed 0) ===\n" + contrasts.round(2).to_string(index=False))
    print("\n=== by modality ===\n" + by_mod.round(2).to_string())
    if missing:
        print("\nmissing runs:", ", ".join(missing))
    print(f"\nE1 verdict (C - R0, section 7): {verdict.upper() if verdict else 'not available (R0 or a C run is missing)'}")


if __name__ == "__main__":
    main()
