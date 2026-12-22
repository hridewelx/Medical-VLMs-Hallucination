"""OE: run the seven registered open-ended evaluations one after another, each in its own process. Finished runs are
skipped and an interrupted run resumes, so the same command continues after a stop.

  py run_oe.py              # all runs
  py run_oe.py --only R0    # a subset
  py run_oe.py --dry-run    # print what would run
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import oe_lib as L


def finished(rung: str, n: int, out: Path = L.OUT) -> bool:
    f = out / rung / "answers.jsonl"
    return (out / rung / "run_info.json").exists() and f.exists() and sum(1 for l in open(f, encoding="utf-8") if l.strip()) == n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", choices=L.RUNS); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv); n = json.load(open(L.ID_FILE))["n"]; runs = [r for r in L.RUNS if not a.only or r in a.only]; bad = []
    for i, r in enumerate(runs, 1):
        if finished(r, n):
            print("skip (finished):", r); continue
        cmd = [sys.executable, str(ROOT / "eval_oe.py"), "--rung", r]; print(f"\n>>> [{i}/{len(runs)}] {r}", flush=True)
        if a.dry_run:
            print("   ", " ".join(cmd)); continue
        t0 = time.time(); rc = subprocess.call(cmd, cwd=str(ROOT)); print(f"{r}: exit {rc}, {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc:
            bad.append(r)
    print("\nOE queue finished;", f"failures: {', '.join(bad)}" if bad else "no failures"); return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
