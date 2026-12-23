"""E1M: the unexposed set on the three added models (PREREG_NOTE_E1M_OTHER_MODELS.md). Evaluation only, nothing trains.

  py run_e1m.py                        # all 27 runs; finished runs are skipped
  py run_e1m.py --model internvl35_2b  # one model
  py run_e1m.py --dry-run              # print what would run

Order: R0 and C of every model first (12 runs, the effect), then R2 and LSA (15 runs). Each run is its own process, resumes
from its greedy.jsonl, and is logged to outputs/e1/<model>/e1_log.jsonl. A file named STOP in ladder/ stops after the
current run. The base run of each model is the same as `eval_e1.py --rung R0` with that model's config.
"""
import argparse
import json
import subprocess
import sys
import time

import e1_lib as E
from run_e1 import ROOT, finished

SEEDS = lambda arm: [arm, f"{arm}s1", f"{arm}s2"]                                     # noqa: E731
C = ["C", "C1", "C2"]
MODELS = {"internvl35_2b": {"config": "d2_internvl35_c.json", "arms": {"C": C, "R2": SEEDS("R2"), "LSA": SEEDS("LSA")}},
          "qwen3vl_2b": {"config": "d2_qwen3vl_c.json", "arms": {"C": C, "R2": SEEDS("R2"), "LSA": SEEDS("LSA")}},
          "qwen25vl_7b_nf4": {"config": "d3_qwen7b_c.json", "arms": {"C": C, "R2": SEEDS("R2")}}}


def queue(models=None) -> list:
    use = [m for m in MODELS if not models or m in models]
    first = [(m, r) for m in use for r in ["R0", *MODELS[m]["arms"]["C"]]]
    return first + [(m, r) for m in use for a, rs in MODELS[m]["arms"].items() if a != "C" for r in rs]


def command(model, rung):
    return [sys.executable, str(ROOT / "eval_e1.py"), "--config", str(ROOT / "configs" / MODELS[model]["config"]), "--rung", rung]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the E1M evaluations")
    ap.add_argument("--model", nargs="*", choices=list(MODELS)); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv); runs, failures, times = queue(a.model), [], []
    for i, (m, r) in enumerate(runs, 1):
        if (ROOT / "STOP").exists():
            print("STOP file found; stopping."); break
        if finished(r, m):
            print(f"[{i}/{len(runs)}] {m} {r}: finished, skipped"); continue
        left = f", about {sum(times) / len(times) * (len(runs) - i + 1):.0f} min left" if times else ""
        print(f"\n>>> [{i}/{len(runs)}] {m} {r}{left}\n    {' '.join(command(m, r))}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time(); rc = subprocess.call(command(m, r), cwd=str(ROOT)); mins = (time.time() - t0) / 60
        log = E.OUT_ROOT / m / "e1_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rung": r, "rc": rc, "minutes": round(mins, 1)}) + "\n")
        if rc == 0:
            times.append(mins)
        else:
            failures.append(f"{m}/{r}"); print(f"FAILED: {m} {r} (exit {rc}); continuing")
    print("\nE1M queue finished;", f"failures: {', '.join(failures)}" if failures else "no failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
