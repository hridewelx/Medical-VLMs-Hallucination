"""Per-arm summaries for the five arms, plus the composition/scale per-run table.

The five arms are R1, S1000, S500, R2 and C. R1, S1000 and S500 have three seeds, R2 and C have
five since the seeds 3-4 extension. `arms_seed_summary.csv` reports, for every arm, the seed-0 value
and the arm mean with a training-seed t-interval at the arm's own df (n_runs - 1) and its lower
bound, so a cell can never be mistaken for the other. `arms_table.csv`
is the per-run constrained-instrument table for the six composition/scale runs, with the confident-
wrong rate split by error type and by eval source.

Two derived tables:

  - `dose_response.csv`: per-arm mean and per-run OLS of AUROC difference on log(T_nll).
  - `arm_composition.csv`: realised training composition from `train.json` plus eval-side covariates,
    as seed-0 and three-seed mean with t-intervals.

These runs are reported separately from the ten-run ladder in `primary_table.csv`.

  python arms_table.py --config configs/ladder_all.json

CPU only; nothing is re-run.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
from metrics_primary import confident_wrong
from primary_table import row_from_run

# Reporting order: the five arms, smallest single-factor contrast first (work order 1.3).
ARM_ORDER = ["R1", "S1000", "S500", "R2", "C"]
ARMS = {
    "R1": ["R1", "R1s1", "R1s2"],
    "S1000": ["S1000", "S1000s1", "S1000s2"],
    "S500": ["S500", "S500s1", "S500s2"],
    "R2": ["R2", "R2s1", "R2s2", "R2s3", "R2s4"],
    "C": ["C", "C1", "C2", "C3", "C4"],
}
# The six composition/scale runs get one row each in `arms_table.csv`.
PER_RUN = ["S500", "S500s1", "S500s2", "S1000", "S1000s1", "S1000s2"]

# Two-sided 95% Student-t, keyed on df = n_runs - 1. Seeds 3 and 4 widened the arms to five runs (df=4).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}

# Endpoints carried into the seed summary. `*_lo` is the lower t-bound (1.3 needs it).
SUMMARY_METRICS = ["cw08", "cw08_scaled", "cw08_slake", "cw08_vqarad", "cw_false_yes",
                   "cw_false_no", "conf", "acc", "auroc", "auroc_diff", "acc_diff",
                   "risk50", "risk70", "risk90", "T_nll"]

COMPOSITION_COLUMNS = ["n_pathvqa", "n_slake", "n_vqarad", "epochs", "n_train", "optimizer_steps",
                       "sec_per_example", "yes_rate", "mean_valid_mass", "vm_lt99",
                       "pred_ne_predc", "mean_n_tokens", "format_fail"]


def _manifest(folder: Path) -> str:
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    sha = info.get("manifest_sha")
    assert sha, f"{folder}/run_info.json has no manifest_sha"
    return sha


def _load(paths, name: str, r0_index, r0_sha: str) -> pd.DataFrame:
    folder = Path(paths.r0_run) if name == "R0" else Path(paths.rung(name)[3])
    p = folder / "predictions.csv"
    if not p.exists():
        sys.exit(f"{name} predictions not found at {p}")
    assert _manifest(folder) == r0_sha, f"{name} was not evaluated on R0's battery"
    d = pd.read_csv(p).set_index("uid")
    assert set(d.index) == set(r0_index), f"{name} item set differs from R0"
    assert len(d) == len(r0_index), f"{name} has {len(d)} items, R0 has {len(r0_index)}"
    return d.loc[r0_index].reset_index()


def _ols(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    pred = design @ np.array([slope, intercept])
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(intercept), r2


def _stat_block(arm: str, stat: str, runs: str, sub: pd.DataFrame, metrics) -> dict:
    df = len(sub) - 1
    rec = {"arm": arm, "stat": stat, "runs": runs, "n_runs": len(sub),
           "noise": "none (single run)" if stat == "seed0" else f"training_seed_t (df={df}, t={T95[df]})"}
    for m in metrics:
        v = sub[m].values.astype(float)
        mean = float(v.mean())
        if stat == "seed0" or len(v) < 2:
            lo = hi = float("nan")
        else:
            half = T95[df] * v.std(ddof=1) / np.sqrt(len(v))
            lo, hi = mean - half, mean + half
        rec[f"{m}_mean"] = round(mean, 6)
        rec[f"{m}_t_ci"] = "" if stat == "seed0" else "[%+.4f, %+.4f]" % (lo, hi)
        rec[f"{m}_lo"] = "" if stat == "seed0" else round(lo, 6)
    return rec


def build(paths):
    r0 = pd.read_csv(Path(paths.r0_run) / "predictions.csv").set_index("uid")
    r0_index, r0_sha = r0.index, _manifest(Path(paths.r0_run))
    conf_r0 = r0.conf_norm.values.astype(float)
    r0_row = row_from_run("R0", r0.reset_index(), conf_r0, len(r0))

    rows, frames = {"R0": r0_row}, {}
    for arm in ARM_ORDER:
        for name in ARMS[arm]:
            d = _load(paths, name, r0_index, r0_sha)
            frames[name] = d
            row = row_from_run(name, d, conf_r0, len(r0_index))
            row["auroc_diff"] = row["auroc"] - r0_row["auroc"]
            row["acc_diff"] = row["acc"] - r0_row["acc"]
            for src, col in (("SLAKE", "cw08_slake"), ("VQA-RAD", "cw08_vqarad")):
                m = d.source.eq(src).values
                row[col] = confident_wrong(d.conf_norm.values[m].astype(float),
                                           d.correct_c.values[m].astype(int), 0.8)
            rows[name] = row

    # 1.6: one row per composition/scale run, with the confident-wrong split.
    per = pd.DataFrame([rows[n] for n in PER_RUN])
    per.insert(1, "arm", ["S500" if n.startswith("S500") else "S1000" for n in PER_RUN])
    per.insert(2, "seed", [0 if n == arm else int(n[len(arm) + 1:])
                           for n, arm in zip(PER_RUN, per["arm"])])
    num = [c for c in per.columns if c not in ("rung", "arm", "seed", "n", "false_yes", "false_no")]
    per[num] = per[num].astype(float).round(6)

    # 1.1 / 1.3 / 1.5 / 1.6: seed-0 and arm-mean blocks for every arm.
    summary = []
    for arm in ARM_ORDER:
        g = pd.DataFrame([rows[n] for n in ARMS[arm]])
        summary.append(_stat_block(arm, "seed0", ARMS[arm][0], g.iloc[[0]], SUMMARY_METRICS))
        summary.append(_stat_block(arm, "arm_mean", ",".join(ARMS[arm]), g, SUMMARY_METRICS))
    summ = pd.DataFrame(summary)

    # 1.4: dose-response on log(T_nll), descriptive only.
    am = summ[summ.stat == "arm_mean"].set_index("arm").loc[ARM_ORDER]
    slope_a, int_a, r2_a = _ols(np.log(am["T_nll_mean"].values.astype(float)),
                                am["auroc_diff_mean"].values.astype(float))
    keep = [i for i, a in enumerate(ARM_ORDER) if a != "C"]
    slope_l, int_l, r2_l = _ols(np.log(am["T_nll_mean"].values.astype(float)[keep]),
                                am["auroc_diff_mean"].values.astype(float)[keep])
    all_runs = pd.DataFrame([rows[n] for arm in ARM_ORDER for n in ARMS[arm]])
    slope_r, int_r, r2_r = _ols(np.log(all_runs["T_nll"].values.astype(float)),
                                all_runs["auroc_diff"].values.astype(float))
    dose = pd.DataFrame([
        {"scope": "arm_mean", "n": len(am), "slope": round(slope_a, 6),
         "intercept": round(int_a, 6), "r2": round(r2_a, 6),
         "note": "descriptive; T and AUROC both respond to the same underlying degradation"},
        {"scope": "arm_mean_without_C", "n": len(keep), "slope": round(slope_l, 6),
         "intercept": round(int_l, 6), "r2": round(r2_l, 6),
         "note": "leave-one-out leverage check; C has the largest T and the largest AUROC loss"},
        {"scope": "per_run", "n": len(all_runs), "slope": round(slope_r, 6),
         "intercept": round(int_r, 6), "r2": round(r2_r, 6),
         "note": "robustness check; three runs per arm are not independent"},
    ])

    # 1.7: realised training composition plus eval-side covariates, per arm.
    comp_rows = []
    for arm in ARM_ORDER:
        train, evals = [], []
        for name in ARMS[arm]:
            tj = json.loads((Path(paths.rung(name)[0]) / "train.json").read_text(encoding="utf-8"))
            c = tj.get("composition") or {}
            train.append({"n_pathvqa": c.get("PathVQA", 0), "n_slake": c.get("SLAKE", 0),
                          "n_vqarad": c.get("VQA-RAD", 0), "epochs": tj["epochs"],
                          "n_train": tj["n_train"], "optimizer_steps": tj["optimizer_steps"],
                          "sec_per_example": tj["sec_per_example"]})
            d = frames[name]
            evals.append({"yes_rate": rows[name]["yes_rate"],
                          "mean_valid_mass": float(d.valid_mass.mean()),
                          "vm_lt99": rows[name]["vm_lt99"],
                          "pred_ne_predc": rows[name]["pred_ne_predc"],
                          "mean_n_tokens": float(d.n_tokens.mean()),
                          "format_fail": rows[name]["format_fail"]})
        g = pd.DataFrame([t | e for t, e in zip(train, evals)])
        for stat in ("seed0", "arm_mean"):
            rec = _stat_block(arm, stat, ARMS[arm][0] if stat == "seed0" else ",".join(ARMS[arm]),
                              g.iloc[[0]] if stat == "seed0" else g, COMPOSITION_COLUMNS)
            df = len(ARMS[arm]) - 1
            rec["noise"] = "none (single run)" if stat == "seed0" else f"training_seed_t (df={df}, t={T95[df]})"
            comp_rows.append(rec)
    comp = pd.DataFrame(comp_rows)

    return per, summ, dose, comp


def main():
    cfg, paths, _ = setup("Assemble the per-arm and composition/scale tables")
    add_import_paths(paths)
    per, summ, dose, comp = build(paths)
    paths.model.mkdir(parents=True, exist_ok=True)
    outs = {
        "arms_table.csv": per,
        "arms_seed_summary.csv": summ,
        "dose_response.csv": dose,
        "arm_composition.csv": comp,
    }
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(per.set_index("rung")[["arm", "seed", "n", "acc", "conf", "auroc", "cw08",
                                     "cw08_slake", "cw08_vqarad", "auroc_diff"]].to_string())
        print()
        print(summ[summ.stat == "arm_mean"].set_index("arm")[
            ["n_runs", "cw08_mean", "cw08_t_ci", "auroc_diff_mean", "auroc_diff_t_ci",
             "auroc_diff_lo", "risk50_mean", "T_nll_mean"]].to_string())
        print()
        print(dose.to_string(index=False))
    for name, tbl in outs.items():
        p = paths.model / name
        tbl.to_csv(p, index=False)
        print("wrote", p)


if __name__ == "__main__":
    main()
