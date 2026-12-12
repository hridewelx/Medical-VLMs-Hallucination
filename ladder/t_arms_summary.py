"""Per-seed summary of the T arms (T1 to T4 and T3-LS): one row per run plus the arm mean.

Why a separate file. arms_table.py cannot carry these arms: build() iterates ARM_ORDER, not ARMS, so keys added to ARMS are never
loaded, and adding the T arms to ARM_ORDER would change dose_response.csv (an OLS over the arm means) and arm_composition.csv,
both committed results. This script writes one new table and touches no existing output.

  py t_arms_summary.py --config configs/ladder_all.json

CPU only; nothing is trained or evaluated. Reads outputs/ladder/qwen25vl_3b/<rung>/eval/predictions.csv through arms_table._load,
which asserts the run was evaluated on R0's battery (same manifest_sha, same item set) and stops otherwise. Writes
outputs/ladder/qwen25vl_3b/t_arms_summary.csv with columns arm, seed, rung, n, cw08, acc, conf, auroc, cw08_t_lo, cw08_t_hi (cw08
as a fraction, like the other tables). Seeds 0 to 2 of every arm are followed by an arm-mean row (seed = "mean") that carries the
seed t-interval of cw08 (df 2, t 4.303, the arms_seed_summary.csv convention). LSA's seeds 3 and 4 are a separate block, arm
"LSA_seeds3-4", and are not in the LSA mean.

It also writes t4_paired.csv: M1 and M1REG against DISTL4 and LSB (the T4 baselines), per-seed differences, their seed
t-interval, and whether the pass rule's 2-point bar is met in the mean and in all three seeds. Accuracy and AUROC floors are read
from the summary table, not from this file.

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

T_ARMS = ["DISTC", "EP1", "EP10", "DISTL025", "DISTL05", "DIST500", "DISTL2", "DISTL4", "M1", "M1REG", "LSA", "LSB"]
SEEDS = (0, 1, 2)
EXTRA_SEEDS = {"LSA": (3, 4)}                     # reported as their own block, never folded into the arm mean
EXTRA_SUFFIX = "_seeds3-4"
COLUMNS = ["arm", "seed", "rung", "n", "cw08", "acc", "conf", "auroc", "cw08_t_lo", "cw08_t_hi"]
OUT_NAME = "t_arms_summary.csv"
PAIRED_NAME = "t4_paired.csv"
T_CRIT = {2: 4.303}                               # two-sided 95% Student t by degrees of freedom (3 seeds -> df 2), as arms_seed_summary.csv
# T4 pass rule (PREREG_ADDENDUM_2026-12.md, lines 182-192): each margin arm against the two baselines its Results section resolves.
T4_ARMS, T4_BASELINES, T4_MARGIN = ("M1", "M1REG"), ("DISTL4", "LSB"), 0.02
TAU = 0.8

def t_interval(values):
    """(lo, hi) of the seed t-interval for the mean of `values`; (nan, nan) when the df has no entry in T_CRIT."""
    v = np.asarray(values, dtype=float)
    t = T_CRIT.get(len(v) - 1)
    if t is None:
        return float("nan"), float("nan")
    half = t * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - half), float(v.mean() + half)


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
            lo, hi = t_interval([r["cw08"] for r in rs])
            mean["cw08_t_lo"], mean["cw08_t_hi"] = round(lo, 6), round(hi, 6)
            rows.append(mean)
    return pd.DataFrame(rows, columns=COLUMNS)


def paired_t4(records):
    """One row per (margin arm, baseline): per-seed differences in cw@0.8 (arm minus baseline, fractions), their mean and seed
    t-interval, and whether the 2-point bar of the T4 pass rule is met in the mean and in every seed. Seeds 0-2, paired by seed."""
    cw = {(r["arm"], r["seed"]): r["cw08"] for r in records if r["seed"] in SEEDS}
    rows = []
    for arm in T4_ARMS:
        for base in T4_BASELINES:
            if not all((a, s) in cw for a in (arm, base) for s in SEEDS):
                continue
            d = [cw[(arm, s)] - cw[(base, s)] for s in SEEDS]
            lo, hi = t_interval(d)
            rows.append({"arm": arm, "baseline": base, **{f"diff_s{s}": round(x, 6) for s, x in zip(SEEDS, d)},
                         "diff_mean": round(float(np.mean(d)), 6), "diff_t_lo": round(lo, 6), "diff_t_hi": round(hi, 6),
                         "lower_in_all_seeds": all(x < 0 for x in d),
                         "bar_met": bool(np.mean(d) <= -T4_MARGIN and all(x <= -T4_MARGIN for x in d))})
    return pd.DataFrame(rows)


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
    paired = paired_t4(records)
    paired.to_csv(Path(paths.model) / PAIRED_NAME, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(paired.to_string(index=False))
    print("wrote", Path(paths.model) / PAIRED_NAME)
    checks = check_known(records)
    bad = [c for c in checks if not c[4]]
    for arm, seed, got, exp, _ in bad:
        print(f"DIFF  {arm} seed {seed}: cw@0.8 {got:.2f}% here, {exp:.2f}% in the addendum")
    print(f"known-value check: {len(checks) - len(bad)} of {len(checks)} match")
    if any(c[0] in REQUIRED for c in bad):
        sys.exit(f"{', '.join(REQUIRED)} must match the addendum's values; stopping with exit 1 (the CSV was written)")


if __name__ == "__main__":
    main()
