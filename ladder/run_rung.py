"""Train one rung and evaluate its adapter on the frozen battery. Each stage runs in its own process so GPU memory is freed.

  python run_rung.py --config configs/ladder.json --rung R1
  python run_rung.py --config configs/slake_only.json --rung S500 --seed 0
  python run_rung.py --config configs/smoke.json  --rung SMOKE      # 12 examples, a handful of battery items
  python run_rung.py --config configs/T2_ep10_ckpt.json --rung EP10K --seed 0 --save-epochs 1,2,5   # checkpoints of the long run

Adapter weights are kept on disk by default (~230 MB per run). `--no-keep-adapter` drops
`adapter/adapter_model.safetensors` after evaluation; `adapter_config.json` is always kept.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, setup


def extra(ap):
    ap.add_argument("--rung", required=True)
    ap.add_argument("--seed", type=int, help="override cfg.seed; must be in cfg.seeds when that is set")
    ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True,
                    help="keep adapter weights after evaluation (default: keep)")
    ap.add_argument("--skip-train", action="store_true"); ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--save-epochs", default=None, help="forwarded to train_rung.py: comma-separated epochs to checkpoint")


def main():
    cfg, paths, args = setup("Train + evaluate one rung", extra)
    assert args.rung in cfg.rungs, f"unknown rung {args.rung}; config has {cfg.rungs}"
    fwd = (["--config", args.config] if args.config else []) + [x for kv in args.set for x in ("--set", kv)] + ["--rung", args.rung]
    if args.seed is not None:
        fwd += ["--seed", str(args.seed)]
    stages = []
    if not args.skip_train:
        # weights must survive until eval; run_rung drops them itself after eval (below)
        stages.append(("train_rung.py", ["--keep-adapter"] + (["--save-epochs", args.save_epochs] if args.save_epochs else [])))
    if not args.skip_eval: stages.append(("eval_rung.py", ["--skip-smoke"] if args.skip_smoke else []))
    for script, more in stages:
        print(f"\n######## {script} --rung {args.rung}", flush=True)
        rc = subprocess.call([sys.executable, str(ROOT / script), *fwd, *more])
        if rc != 0: sys.exit(f"{script} failed (exit {rc}); fix it and rerun with the matching --skip flag")
    if not args.keep_adapter and not args.skip_eval:
        weights = Path(paths.rung(args.rung)[2]) / "adapter_model.safetensors"
        if weights.exists():
            weights.unlink()
            print("dropped adapter weights (--no-keep-adapter):", weights)


if __name__ == "__main__":
    main()
