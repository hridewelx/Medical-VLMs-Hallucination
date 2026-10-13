"""Train one rung and evaluate its adapter on the frozen battery. Each stage runs in its own process so GPU memory is freed.

  python run_rung.py --config configs/ladder.json --rung R1
  python run_rung.py --config configs/smoke.json  --rung SMOKE      # 12 examples, a handful of battery items
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, setup


def extra(ap):
    ap.add_argument("--rung", required=True)
    ap.add_argument("--skip-train", action="store_true"); ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")


def main():
    cfg, paths, args = setup("Train + evaluate one rung", extra)
    assert args.rung in cfg.rungs, f"unknown rung {args.rung}; config has {cfg.rungs}"
    fwd = (["--config", args.config] if args.config else []) + [x for kv in args.set for x in ("--set", kv)] + ["--rung", args.rung]
    stages = []
    if not args.skip_train: stages.append(("train_rung.py", []))
    if not args.skip_eval: stages.append(("eval_rung.py", ["--skip-smoke"] if args.skip_smoke else []))
    for script, more in stages:
        print(f"\n######## {script} --rung {args.rung}", flush=True)
        rc = subprocess.call([sys.executable, str(ROOT / script), *fwd, *more])
        if rc != 0: sys.exit(f"{script} failed (exit {rc}); fix it and rerun with the matching --skip flag")


if __name__ == "__main__":
    main()
