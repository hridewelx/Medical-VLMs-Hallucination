"""Regenerate every CPU table from the committed predictions and compare it with the file on disk.

  python reproduce_tables.py            # exit 1 on any mismatch; files are restored
  python reproduce_tables.py --write    # keep the new files

Not covered: MedVH tables (per-item data is outside the repository) and figures (PDFs are not byte-reproducible).
"""
import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent  # ladder/
REPO = HERE.parent
CONFIG = "ladder/configs/ladder_all.json"
# Runs outside the ladder config. The temperature table covers every evaluated run.
EXTRA_RUNGS = ["S500", "S500s1", "S500s2", "S1000", "S1000s1", "S1000s2",
               "R3", "R3s1", "R3s2", "R4", "R4s1", "R4s2",
               "RADB500", "RADB500s1", "RADB500s2", "RADC500", "RADC500s1", "RADC500s2",
               "LRA500", "LRA500s1", "LRA500s2", "LRB500", "LRB500s1", "LRB500s2",
               "DIST500", "DIST500s1", "DIST500s2",
               "DIST2000", "DIST2000s1", "DIST2000s2",
               # seeds 3-4 extension
               "R3s3", "R3s4", "DIST500s3", "DIST500s4", "DIST2000s3", "DIST2000s4",
               "MIX500", "MIX500s1", "MIX500s2", "PATH500", "PATH500s1", "PATH500s2",
               # arms of PREREG_ADDENDUM_2026-12.md
               "DISTC", "DISTCs1", "DISTCs2",
               "EP1", "EP1s1", "EP1s2", "EP10", "EP10s1", "EP10s2",
               "DISTL025", "DISTL025s1", "DISTL025s2", "DISTL05", "DISTL05s1", "DISTL05s2",
               "DISTL2", "DISTL2s1", "DISTL2s2", "DISTL4", "DISTL4s1", "DISTL4s2",
               "M1", "M1s1", "M1s2",
               # PREREG_NOTE_M1REG_reading.md
               "M1REG", "M1REGs1", "M1REGs2",
               "LSA", "LSAs1", "LSAs2", "LSB", "LSBs1", "LSBs2",
               # R2s3 and R2s4 are left out on purpose; see the Results section of PREREG_ADDENDUM_2026-12.md.
               ]

# Seeds 3-4 of C and R2 go into the pair tables only, not the temperature table.
PAIRED_RUNGS = EXTRA_RUNGS + ["C3", "C4", "R2s3", "R2s4"]

# (label, path from the repo root, command)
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
    # writes both tables
    ("paired", "ladder/outputs/ladder/qwen25vl_3b/paired_table.csv",
     ["ladder/paired_stats.py", "--config", CONFIG, "--extra-rungs", *PAIRED_RUNGS,
      "--arms", "C", "R2", "S500", "S1000"]),
    ("pooled", "ladder/outputs/ladder/qwen25vl_3b/pooled_table.csv",
     ["ladder/paired_stats.py", "--config", CONFIG, "--extra-rungs", *PAIRED_RUNGS,
      "--arms", "C", "R2", "S500", "S1000"]),
    ("compositions", "ladder/outputs/ladder/qwen25vl_3b/compositions.csv",
     ["ladder/composition_check.py"]),
    # writes both memorization tables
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
    # writes both step T tables
    ("t_arms_summary", "ladder/outputs/ladder/qwen25vl_3b/t_arms_summary.csv",
     ["ladder/t_arms_summary.py", "--config", CONFIG]),
    ("t4_paired", "ladder/outputs/ladder/qwen25vl_3b/t4_paired.csv",
     ["ladder/t_arms_summary.py", "--config", CONFIG]),
    ("format_decomposition", "e0_medvlm/outputs/e0/format_decomposition.csv",
     ["e0_medvlm/e0_paired_auroc.py"]),
    ("paired_auroc", "e0_medvlm/outputs/e0/paired_auroc_table.csv",
     ["e0_medvlm/e0_paired_auroc.py"]),
]

# run a generator once even if it writes several tables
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
    """Short difference between two CSVs."""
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
            # every table this command writes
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
