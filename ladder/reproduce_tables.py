"""Regenerate every CPU table and check it against the copy on disk.

The tables in this study are committed artefacts. This driver re-runs each generator from the
existing predictions (no GPU, no model), compares the result byte-for-byte with the file that is
already on disk, and restores that file if it differs. So a clean run proves the committed tables
are reproducible from the committed predictions.

  python reproduce_tables.py            # regenerate in a scratch pass, diff, restore; exit 1 on any mismatch
  python reproduce_tables.py --write    # regenerate and keep the new files

When the working tree is clean, the on-disk copy is the committed copy, so the default mode is the
"does this match the commit?" check. Run with `--write` first when you have deliberately changed a
generator, then review the diff.

Only the tables that exist are snapshotted; a generator that writes a new file is removed again in
the default mode. A generator that fails is reported and the whole run exits nonzero.

Two things are deliberately not covered. The MedVH tables (`outputs/medvh/`) are rebuilt from
per-item results that are kept outside the repository under the data use agreement, so a fresh clone
cannot regenerate them; `medvh_table.py` documents the steps. The figures are not covered because
PDFs are not byte-reproducible.
"""
import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # ladder/
REPO = HERE.parent
CONFIG = "ladder/configs/ladder_all.json"
# Runs that the ladder config does not declare; needed by the temperature and pooled tables.
# R3/R4, the RAD arms, the learning-rate arms and the distillation arm are extras too: the temperature
# table covers every evaluated run, so omitting them would rebuild a shorter table.
EXTRA_RUNGS = ["S500", "S500s1", "S500s2", "S1000", "S1000s1", "S1000s2",
               "R3", "R3s1", "R3s2", "R4", "R4s1", "R4s2",
               "RADB500", "RADB500s1", "RADB500s2", "RADC500", "RADC500s1", "RADC500s2",
               "LRA500", "LRA500s1", "LRA500s2", "LRB500", "LRB500s1", "LRB500s2",
               "DIST500", "DIST500s1", "DIST500s2",
               "DIST2000", "DIST2000s1", "DIST2000s2",
               # seeds 3-4 extension (Rafe, 30 Nov to 1 Dec): five-seed intervals for the distillation arms and R3
               "R3s3", "R3s4", "DIST500s3", "DIST500s4", "DIST2000s3", "DIST2000s4",
               "MIX500", "MIX500s1", "MIX500s2", "PATH500", "PATH500s1", "PATH500s2",
               # Step T (10 Dec): the arms of PREREG_ADDENDUM_2026-12.md. Same no-config path as DIST500 above:
               # LPaths.rung(name) locates a rung by name, so a rung that ladder_all.json does not declare is fine.
               "DISTC", "DISTCs1", "DISTCs2",
               "EP1", "EP1s1", "EP1s2", "EP10", "EP10s1", "EP10s2",
               "DISTL025", "DISTL025s1", "DISTL025s2", "DISTL05", "DISTL05s1", "DISTL05s2",
               "DISTL2", "DISTL2s1", "DISTL2s2", "DISTL4", "DISTL4s1", "DISTL4s2",
               "M1", "M1s1", "M1s2",
               # 12 Dec: the registered T4 weight and normaliser, class-level margin (PREREG_NOTE_M1REG_reading.md)
               "M1REG", "M1REGs1", "M1REGs2",
               "LSA", "LSAs1", "LSAs2", "LSB", "LSBs1", "LSBs2",
               # R2s3 and R2s4 have predictions on disk but R2s3/s4 are not in cfg.rungs, so they were never in the
               # table either. They are not added here because this list is not the only place that decides; see the
               # note in the Results section of PREREG_ADDENDUM_2026-12.md before extending the seed coverage.
               ]

# paired_stats.py's SEEDS carry seeds 3-4 of C and R2 (d4a5757, 8 Dec: five-seed pair tables). Those runs are not in
# EXTRA_RUNGS, which also feeds temperature_xfit (whose committed table keeps them out), so only the pair tables get them.
PAIRED_RUNGS = EXTRA_RUNGS + ["C3", "C4", "R2s3", "R2s4"]

# (label, path relative to the repo root, command without the interpreter)
TABLES = [
    ("primary", "ladder/outputs/ladder/qwen25vl_3b/primary_table.csv",
     ["ladder/primary_table.py", "--config", CONFIG]),
    ("arms", "ladder/outputs/ladder/qwen25vl_3b/arms_table.csv",
     ["ladder/arms_table.py", "--config", CONFIG]),
    ("arms_seed_summary", "ladder/outputs/ladder/qwen25vl_3b/arms_seed_summary.csv",
     ["ladder/arms_table.py", "--config", CONFIG]),
    ("dose_response", "ladder/outputs/ladder/qwen25vl_3b/dose_response.csv",
     ["ladder/arms_table.py", "--config", CONFIG]),
    ("arm_composition", "ladder/outputs/ladder/qwen25vl_3b/arm_composition.csv",
     ["ladder/arms_table.py", "--config", CONFIG]),
    ("ladder", "ladder/outputs/ladder/qwen25vl_3b/ladder_table.csv",
     ["ladder/ladder_table.py", "--config", CONFIG]),
    ("temperature", "ladder/outputs/ladder/qwen25vl_3b/temperature_table.csv",
     ["ladder/temperature.py", "--config", CONFIG]),
    ("temperature_xfit", "ladder/outputs/ladder/qwen25vl_3b/temperature_xfit_table.csv",
     ["ladder/temperature_xfit.py", "--config", CONFIG, "--extra-rungs", *EXTRA_RUNGS]),
    # One invocation writes both tables; the per-run table still covers only the ladder runs.
    ("paired", "ladder/outputs/ladder/qwen25vl_3b/paired_table.csv",
     ["ladder/paired_stats.py", "--config", CONFIG, "--extra-rungs", *PAIRED_RUNGS,
      "--arms", "C", "R2", "S500", "S1000"]),
    ("pooled", "ladder/outputs/ladder/qwen25vl_3b/pooled_table.csv",
     ["ladder/paired_stats.py", "--config", CONFIG, "--extra-rungs", *PAIRED_RUNGS,
      "--arms", "C", "R2", "S500", "S1000"]),
    ("compositions", "ladder/outputs/ladder/qwen25vl_3b/compositions.csv",
     ["ladder/composition_check.py"]),
    # One invocation writes both memorization tables from the two committed prediction files.
    ("memorization_table", "ladder/outputs/ladder/qwen25vl_3b/memorization/memorization_table.csv",
     ["ladder/memorization_table.py", "--config", CONFIG]),
    ("memorization_gaps", "ladder/outputs/ladder/qwen25vl_3b/memorization/memorization_gaps.csv",
     ["ladder/memorization_table.py", "--config", CONFIG]),
    ("memorization_R2_table", "ladder/outputs/ladder/qwen25vl_3b/memorization_R2/memorization_table.csv",
     ["ladder/memorization_r2.py", "table", "--config", CONFIG]),
    ("memorization_R2_gaps", "ladder/outputs/ladder/qwen25vl_3b/memorization_R2/memorization_gaps.csv",
     ["ladder/memorization_r2.py", "table", "--config", CONFIG]),
    ("transplant_runs", "ladder/outputs/ladder/qwen25vl_3b/transplant_runs.csv",
     ["ladder/transplant_decomp.py"]),
    ("transplant_arms", "ladder/outputs/ladder/qwen25vl_3b/transplant_arms.csv",
     ["ladder/transplant_decomp.py"]),
    ("claims_holm", "ladder/outputs/ladder/qwen25vl_3b/claims_holm.csv",
     ["ladder/claims_holm.py"]),
    # One invocation writes both Step T tables (per-seed summary with seed t-intervals, and the paired T4 comparison).
    ("t_arms_summary", "ladder/outputs/ladder/qwen25vl_3b/t_arms_summary.csv",
     ["ladder/t_arms_summary.py", "--config", CONFIG]),
    ("t4_paired", "ladder/outputs/ladder/qwen25vl_3b/t4_paired.csv",
     ["ladder/t_arms_summary.py", "--config", CONFIG]),
    ("format_decomposition", "e0_medvlm/outputs/e0/format_decomposition.csv",
     ["e0_medvlm/e0_paired_auroc.py"]),
    ("paired_auroc", "e0_medvlm/outputs/e0/paired_auroc_table.csv",
     ["e0_medvlm/e0_paired_auroc.py"]),
]

# Generators that write more than one table are run once; skip the duplicate command.
SEEN = set()


def snapshot(paths, scratch: Path) -> dict:
    """Copy every existing table into `scratch`; return {relative path: existed}."""
    existed = {}
    for _, rel, _ in paths:
        src = REPO / rel
        existed[rel] = src.exists()
        if existed[rel]:
            dst = scratch / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return existed


def restore(paths, existed, scratch: Path):
    for _, rel, _ in paths:
        src = scratch / rel
        dst = REPO / rel
        if existed[rel]:
            shutil.copy2(src, dst)
        elif dst.exists():
            dst.unlink()


def first_diff(a: Path, b: Path) -> str:
    """A short human-readable difference between two CSVs."""
    try:
        la = a.read_text(encoding="utf-8").splitlines()
        lb = b.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return f"could not read for comparison: {exc}"
    for i, (x, y) in enumerate(zip(la, lb), start=1):
        if x != y:
            return f"line {i}:\n    on disk: {x[:200]}\n    rebuilt: {y[:200]}"
    if len(la) != len(lb):
        return f"row count differs: on disk {len(la) - 1} data rows, rebuilt {len(lb) - 1}"
    return "files differ but no line-level difference was found (line endings?)"


def main():
    ap = argparse.ArgumentParser(description="Regenerate and verify every CPU table")
    ap.add_argument("--write", action="store_true", help="keep the regenerated tables instead of restoring")
    ap.add_argument("--only", action="append", default=[],
                    help="run only the named table(s); repeatable (default: all)")
    args = ap.parse_args()

    wanted = set(args.only)
    paths = [t for t in TABLES if not wanted or t[0] in wanted]
    unknown = wanted - {t[0] for t in TABLES}
    if unknown:
        sys.exit(f"unknown --only value(s): {sorted(unknown)}; known: {[t[0] for t in TABLES]}")

    scratch = Path(tempfile.mkdtemp(prefix="reproduce_tables_"))
    existed = snapshot(paths, scratch)
    failures, mismatches = [], []

    try:
        for label, rel, cmd in paths:
            if tuple(cmd) in SEEN:
                continue
            SEEN.add(tuple(cmd))
            print(f"\n### {label}: {' '.join(cmd)}", flush=True)
            proc = subprocess.run([sys.executable, *cmd], cwd=REPO)
            owned = [r for _, r, c in paths if tuple(c) == tuple(cmd)]
            if proc.returncode != 0:
                for r in owned:
                    failures.append((r, f"generator exited {proc.returncode}"))
                continue
            # Compare every table this command owns.
            for other_rel in owned:
                dst, snap = REPO / other_rel, scratch / other_rel
                if not dst.exists():
                    mismatches.append((other_rel, "generator did not write the file"))
                elif not existed[other_rel]:
                    mismatches.append((other_rel, "new file (was not on disk before)"))
                elif not filecmp.cmp(snap, dst, shallow=False):
                    mismatches.append((other_rel, first_diff(snap, dst)))
    finally:
        if args.write:
            shutil.rmtree(scratch, ignore_errors=True)
            print("\nkept the regenerated tables")
        else:
            restore(paths, existed, scratch)
            shutil.rmtree(scratch, ignore_errors=True)
            print("\nrestored the on-disk tables")

    print("\n=== summary ===")
    bad = {rel for rel, _ in mismatches} | {rel for rel, _ in failures}
    for label, rel, _ in paths:
        status = "ok" if rel not in bad else ("written" if args.write and rel not in {r for r, _ in failures} else "FAIL")
        print(f"  {status:7s} {rel}")

    if failures:
        print("\ngenerator failures:")
        for rel, msg in failures:
            print(f"  [{rel}] {msg}")
    if mismatches:
        print("\ndifferences from the on-disk copy:")
        for rel, msg in mismatches:
            print(f"  [{rel}] {msg}")

    if failures:
        sys.exit(1)
    if mismatches and not args.write:
        sys.exit(1)
    if mismatches:
        print(f"\n{len(paths)} tables regenerated; {len(mismatches)} changed")
    else:
        print(f"\nall {len(paths)} tables reproduce exactly")


if __name__ == "__main__":
    main()
