"""The composition/scale arms: constrained-instrument table for the six S500/S1000 runs.

One row per run (seed 0, then s1/s2), joined to R0 on `uid` and checked against R0's battery hash.
`arms_seed_summary.csv` gives each arm's mean and the training-seed t-interval (df=2) of every
endpoint and of the paired difference vs R0. These runs are reported separately from the ten-run
ladder in `primary_table.csv`.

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
from primary_table import row_from_run

# The order the arms are reported in: seed 0, then the seed-suffixed replicates.
ARMS = {
    "S500": ["S500", "S500s1", "S500s2"],
    "S1000": ["S1000", "S1000s1", "S1000s2"],
}
T_DF2 = 4.303  # two-sided 95%, df=2


def _manifest(path: Path) -> str:
    info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    sha = info.get("manifest_sha")
    assert sha, f"{path}/run_info.json has no manifest_sha"
    return sha


def t_interval(values):
    v = np.asarray(values, float)
    half = T_DF2 * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


def build(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (paths.r0_run / "predictions.csv").exists():
        sys.exit(f"R0 predictions not found at {paths.r0_run}")
    r0 = pd.read_csv(paths.r0_run / "predictions.csv")
    assert {"uid", "conf_norm", "correct_c"}.issubset(r0.columns), "R0 predictions lack conf_norm/correct_c"
    r0 = r0.set_index("uid")
    r0_sha = _manifest(paths.r0_run)
    conf_r0 = r0.conf_norm.values.astype(float)
    r0_row = row_from_run("R0", r0.reset_index(), conf_r0, len(r0))

    rows = []
    for arm, members in ARMS.items():
        for name in members:
            folder = Path(paths.rung(name)[3])
            p = folder / "predictions.csv"
            if not p.exists():
                sys.exit(f"{name} predictions not found at {p}")
            assert _manifest(folder) == r0_sha, f"{name} was not evaluated on R0's battery"
            d = pd.read_csv(p).set_index("uid")
            assert set(d.index) == set(r0.index), f"{name} item set differs from R0"
            assert len(d) == len(r0), f"{name} has {len(d)} items, R0 has {len(r0)}"
            row = row_from_run(name, d.loc[r0.index].reset_index(), conf_r0, len(r0))
            row["arm"] = arm
            row["seed"] = 0 if name == arm else int(name[len(arm) + 1:])
            row["auroc_diff"] = row["auroc"] - r0_row["auroc"]
            row["acc_diff"] = row["acc"] - r0_row["acc"]
            rows.append(row)

    out = pd.DataFrame(rows)
    num = [c for c in out.columns if c not in ("rung", "arm", "seed", "n", "false_yes", "false_no")]
    out[num] = out[num].astype(float).round(6)

    summary = []
    for arm, members in ARMS.items():
        g = out[out.arm == arm]
        rec = {"arm": arm, "runs": ",".join(members), "n_runs": len(g),
               "noise": "training_seed_t (per-seed values; df=2, t=4.303)"}
        for col in ("cw08", "cw08_scaled", "conf", "acc", "auroc", "auroc_diff", "acc_diff"):
            m, h = t_interval(g[col].values)
            rec[f"{col}_mean"] = round(m, 6)
            rec[f"{col}_t_ci"] = "[%+.4f, %+.4f]" % (m - h, m + h)
        summary.append(rec)
    return out, pd.DataFrame(summary)


def main():
    cfg, paths, _ = setup("Assemble the composition/scale arm tables")
    add_import_paths(paths)
    tbl, summ = build(paths)
    paths.model.mkdir(parents=True, exist_ok=True)
    out = paths.model / "arms_table.csv"
    sout = paths.model / "arms_seed_summary.csv"
    tbl.to_csv(out, index=False)
    summ.to_csv(sout, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tbl.set_index("rung")[["arm", "seed", "n", "acc", "conf", "auroc", "cw08",
                                     "risk50", "cw08_scaled", "auroc_diff", "acc_diff"]].to_string())
        print()
        print(summ.set_index("arm")[["n_runs", "cw08_mean", "cw08_t_ci", "acc_mean", "acc_t_ci",
                                     "auroc_diff_mean", "auroc_diff_t_ci"]].to_string())
    print("wrote", out)
    print("wrote", sout)


if __name__ == "__main__":
    main()
