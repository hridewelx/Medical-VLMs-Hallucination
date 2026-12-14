"""E1: run the 19 registered OM7 evaluations one after another, each in its own process (PREREG_NOTE_E1_OM7.md, section 6).

  py run_e1.py                 # all runs, in the registered order (R0 and C first); finished runs are skipped
  py run_e1.py --only R0 CRT   # a subset
  py run_e1.py --dry-run       # print what would run

A run counts as finished when its predictions.csv and run_info.json exist and greedy.jsonl has all 1,225 items. An
interrupted run resumes from its greedy.jsonl, so after a power cut the same command continues. Create a file named STOP
in ladder/ to stop after the current run. Each run is logged to outputs/e1/<model>/e1_log.jsonl.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import e1_lib as E

CONFIG = "configs/ladder_all.json"
MODEL = "qwen25vl_3b"
N_ITEMS = 1225


def finished(rung, model=MODEL, n=N_ITEMS):
    d = E.OUT_ROOT / model / rung
    g = d / "greedy.jsonl"
    if not ((d / "predictions.csv").exists() and (d / "run_info.json").exists() and g.exists()):
        return False
    with open(g, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) >= n


def command(rung):
    return [sys.executable, str(ROOT / "eval_e1.py"), "--config", str(ROOT / CONFIG), "--rung", rung]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the E1 evaluations")
    ap.add_argument("--only", nargs="*", help="run only these")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    runs = [r for r in E.RUN_ORDER if not a.only or r in a.only]
    unknown = set(a.only or []) - set(E.RUN_ORDER)
    assert not unknown, f"not registered E1 runs: {sorted(unknown)}"
    log = E.OUT_ROOT / MODEL / "e1_log.jsonl"
    failures = []
    for i, r in enumerate(runs, 1):
        if (ROOT / "STOP").exists():
            print("STOP file found; stopping."); break
        if finished(r):
            print(f"skip (finished): {r}"); continue
        cmd = command(r)
        print(f"\n>>> [{i}/{len(runs)}] {r}\n    {' '.join(cmd)}")
        if a.dry_run:
            continue
        t0 = time.time(); rc = subprocess.call(cmd, cwd=str(ROOT))
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rung": r, "rc": rc,
                                "minutes": round((time.time() - t0) / 60, 1)}) + "\n")
        if rc != 0:
            failures.append(r); print(f"FAILED: {r} (exit {rc}); continuing")
    print("\nE1 queue finished;", f"failures: {', '.join(failures)}" if failures else "no failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
