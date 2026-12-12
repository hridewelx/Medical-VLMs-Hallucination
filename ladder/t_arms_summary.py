"""Per-seed summary of the T arms (T1 to T4 and T3-LS): one row per run plus the arm mean.

Why a separate file. arms_table.py cannot carry these arms: build() iterates ARM_ORDER, not ARMS, so keys added to ARMS are never
loaded, and adding the T arms to ARM_ORDER would change dose_response.csv (an OLS over the arm means) and arm_composition.csv,
both committed results. This script writes one new table and touches no existing output.

  py t_arms_summary.py --config configs/ladder_all.json

CPU only; nothing is trained or evaluated. Reads outputs/ladder/qwen25vl_3b/<rung>/eval/predictions.csv through arms_table._load,
which asserts the run was evaluated on R0's battery (same manifest_sha, same item set) and stops otherwise. Writes
outputs/ladder/qwen25vl_3b/t_arms_summary.csv with columns arm, seed, rung, n, cw08, acc, conf, auroc (cw08 as a fraction, like
the other tables). Seeds 0 to 2 of every arm are followed by an arm-mean row (seed = "mean"). LSA's seeds 3 and 4 are a separate
block, arm "LSA_seeds3-4", and are not in the LSA mean.

After writing, it compares the confident-wrong rate with the values already quoted in PREREG_ADDENDUM_2026-12.md (Results table).
DISTC and M1 must match; a mismatch there exits 1 (the CSV is still written). The other arms are reported but do not fail the run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
from metrics_primary import confident_wrong
from primary_table import row_from_run
from arms_table import _load, _manifest

T_ARMS = ["DISTC", "EP1", "EP10", "DISTL025", "DISTL05", "DIST500", "DISTL2", "DISTL4", "M1", "LSA", "LSB"]
SEEDS = (0, 1, 2)
EXTRA_SEEDS = {"LSA": (3, 4)}                     # reported as their own block, never folded into the arm mean
EXTRA_SUFFIX = "_seeds3-4"
COLUMNS = ["arm", "seed", "rung", "n", "cw08", "acc", "conf", "auroc"]
OUT_NAME = "t_arms_summary.csv"
TAU = 0.8

# cw@0.8 in percent, two decimals, from the Results table of PREREG_ADDENDUM_2026-12.md. REQUIRED arms fail the run on a mismatch.
KNOWN_CW_PCT = {
    "DISTC": [5.21, 4.52, 5.07], "M1": [3.75, 3.98, 3.31],
    "EP1": [3.92, 3.80, 5.04], "EP10": [25.24, 22.79, 23.08], "DIST500": [5.24, 5.50, 4.58],
    "DISTL4": [3.83, 3.89, 4.18], "LSA": [1.93, 2.48, 2.30], "LSB": [1.33, 1.38, 1.21],
}
REQUIRED = ("DISTC", "M1")


def rung_name(base, seed):
    """DISTC, DISTCs1, DISTCs2, ... (the run folders are named <arm> for seed 0 and <arm>s<seed> otherwise)."""
    return base if seed == 0 else f"{base}s{seed}"


def plan():
    """[(table arm, seed, rung)] in output order."""
    out = [(a, s, rung_name(a, s)) for a in T_ARMS for s in SEEDS]
    out += [(a + EXTRA_SUFFIX, s, rung_name(a, s)) for a, seeds in EXTRA_SEEDS.items() for s in seeds]
    return out


def assemble(records):
    """records: dicts with COLUMNS keys (seed an int), in plan order. Adds one mean row after each regular arm's seed rows."""
    rows, by_arm = [], {}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in by_arm.items():
        rows += rs
        if not arm.endswith(EXTRA_SUFFIX):
            mean = {"arm": arm, "seed": "mean", "rung": ",".join(r["rung"] for r in rs), "n": rs[0]["n"]}
            for k in ("cw08", "acc", "conf", "auroc"):
                mean[k] = round(float(np.mean([r[k] for r in rs])), 6)
            rows.append(mean)
    return pd.DataFrame(rows, columns=COLUMNS)


def check_known(records):
    """-> [(arm, seed, got_pct, expected_pct, ok)] for every known value present in records."""
    out = []
    for r in records:
        exp = KNOWN_CW_PCT.get(r["arm"])
        if exp is not None and r["seed"] in SEEDS:
            got = r["cw08"] * 100
            out.append((r["arm"], r["seed"], got, exp[r["seed"]], abs(got - exp[r["seed"]]) <= 0.0051))
    return out


def build_records(paths):
    r0 = pd.read_csv(Path(paths.r0_run) / "predictions.csv").set_index("uid")
    r0_index, r0_sha = r0.index, _manifest(Path(paths.r0_run))
    conf_r0 = r0.conf_norm.values.astype(float)
    records = []
    for arm, seed, rung in plan():
        d = _load(paths, rung, r0_index, r0_sha)             # asserts R0's manifest and item set, exits if the run is missing
        conf, ok = d.conf_norm.values.astype(float), d.correct_c.values.astype(int)
        cw = float(confident_wrong(conf, ok, TAU))
        row = row_from_run(rung, d, conf_r0, len(r0_index))
        if "cw08" in row and abs(float(row["cw08"]) - cw) > 1e-9:
            print(f"WARNING: {rung}: confident_wrong gives {cw:.6f}, primary_table.row_from_run gives {row['cw08']:.6f}", file=sys.stderr)
        records.append({"arm": arm, "seed": seed, "rung": rung, "n": len(d), "cw08": round(cw, 6),
                        "acc": round(float(ok.mean()), 6), "conf": round(float(conf.mean()), 6),
                        "auroc": round(float(row["auroc"]), 6)})
    return records


def main():
    cfg, paths, _ = setup("Per-seed summary of the T arms")
    add_import_paths(paths)
    records = build_records(paths)
    table = assemble(records)
    paths.model.mkdir(parents=True, exist_ok=True)
    out = Path(paths.model) / OUT_NAME
    table.to_csv(out, index=False)
    show = table.copy()
    show["cw08"] = (show["cw08"].astype(float) * 100).round(2)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show.to_string(index=False))
    print("wrote", out)
    checks = check_known(records)
    bad = [c for c in checks if not c[4]]
    for arm, seed, got, exp, _ in bad:
        print(f"DIFF  {arm} seed {seed}: cw@0.8 {got:.2f}% here, {exp:.2f}% in the addendum")
    print(f"known-value check: {len(checks) - len(bad)} of {len(checks)} match")
    if any(c[0] in REQUIRED for c in bad):
        sys.exit(f"{', '.join(REQUIRED)} must match the addendum's values; stopping with exit 1 (the CSV was written)")


if __name__ == "__main__":
    main()
