"""Stage: evaluate one rung's adapter on the frozen battery with E0's instruments (and the same E0 report). GPU.

  python eval_rung.py --config configs/ladder.json --rung R1 [--skip-smoke]
  python eval_rung.py --config configs/T2_ep10_ckpt.json --rung EP10K --seed 0 --checkpoint-epoch 2 --skip-smoke

--checkpoint-epoch N evaluates the adapter saved after epoch N of that rung's own training run
(<rung>/checkpoints/ep<N>/adapter, written by train_rung.py --save-epochs) and writes to <rung>/checkpoints/ep<N>/eval.
The final epoch is the rung's own adapter: evaluate it without this flag.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SUPPORTED_SEEDS, add_import_paths, setup


def extra(ap):
    ap.add_argument("--rung", required=True); ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--seed", type=int, help="override cfg.seed; must be in cfg.seeds when that is set")
    ap.add_argument("--checkpoint-epoch", type=int, default=None,
                    help="evaluate <rung>/checkpoints/ep<N>/adapter into <rung>/checkpoints/ep<N>/eval instead of the final adapter")


def e0_config(cfg, paths):
    from e0.config import Config
    return Config(model=cfg.model, seed=cfg.seed, max_visual_tokens=cfg.max_visual_tokens, max_new_tokens=cfg.max_new_tokens,
                  dtype=cfg.dtype, attn=cfg.attn, n_samples=cfg.n_samples, temperature=cfg.temperature,
                  run_consistency=cfg.run_consistency, run_verbalised=cfg.run_verbalised,
                  require_full_images=cfg.require_full_images and not cfg.eval_limit, extra_image_roots=cfg.extra_image_roots,
                  smoke_n=cfg.smoke_n, out_dir=str(paths.e0_out)).validate()


def load_battery(cfg, paths):
    """The frozen battery through E0's own loader, which re-checks the hash. Returns (items, subs, man, img_paths, partial)."""
    from e0.config import Paths as E0Paths
    from e0.stage import load_inputs
    ecfg = e0_config(cfg, paths)
    items, subs, man, img_paths = load_inputs(ecfg, E0Paths(ecfg))
    print(f"battery as loaded: {len(items)} items, {man['n_images']} images, items_sha256 {man['items_sha256']}")
    partial = False
    if cfg.eval_limit:
        c1k = set(subs[1000]); pick = [it for it in items if it["uid"] in c1k]      # drawn from C1k so the consistency / verbalised passes run too
        step = max(1, len(pick) // cfg.eval_limit); items = pick[::step][:cfg.eval_limit]; partial = True
        print(f"PARTIAL RUN: evaluating {len(items)} of the {man['n_items']} battery items (wiring check only)")
    return ecfg, items, subs, man, img_paths, partial


def main():
    cfg, paths, args = setup("Evaluate one rung on the frozen battery", extra)
    if args.seed is not None:
        if cfg.seeds is not None:
            assert args.seed in cfg.seeds, f"--seed {args.seed} not in config seeds {cfg.seeds}"
        assert args.seed in SUPPORTED_SEEDS, f"seeds are {SUPPORTED_SEEDS} only"
        cfg.seed = args.seed
    add_import_paths(paths)
    import torch
    ecfg, items, subs, man, img_paths, partial = load_battery(cfg, paths)
    rung_dir, _, adapter, eval_dir = paths.rung(args.rung)
    if args.checkpoint_epoch is not None:
        ck = rung_dir / "checkpoints" / f"ep{args.checkpoint_epoch}"
        adapter, eval_dir = ck / "adapter", ck / "eval"
        assert adapter.exists(), (f"{adapter} not found. Train the rung with --save-epochs including {args.checkpoint_epoch} "
                                  f"(the last epoch is the rung's own adapter: evaluate it without --checkpoint-epoch).")
    assert adapter.exists(), f"{adapter} not found. Run train_rung.py --rung {args.rung} first."
    eval_dir.mkdir(parents=True, exist_ok=True)
    from adapter_runner import AdapterRunner
    from e0.passes import run_all_passes
    from e0.report import run_report
    runner = AdapterRunner(ecfg, img_paths, adapter).load()
    uids = {i["uid"] for i in items}
    if not args.skip_smoke: runner.smoke_test(items, len([u for u in subs[1000] if u in uids]))
    json.dump({"rung": args.rung, "cfg": ecfg.to_dict(), "dtype": str(runner.dtype), "model": runner.spec["hf"], "adapter": str(adapter),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "manifest_sha": man["items_sha256"],
               "battery_n_full": man["n_items"], "battery_n_evaluated": len(items), "partial": partial,
               **({"checkpoint_epoch": args.checkpoint_epoch} if args.checkpoint_epoch is not None else {})},
              open(eval_dir / "run_info.json", "w"), indent=2)
    p = SimpleNamespace(run=eval_dir)       # E0's passes/report only need a `.run` folder
    run_all_passes(runner, items, subs, ecfg, p)
    run_report(items, subs, ecfg, p)
    print("eval done ->", eval_dir)


if __name__ == "__main__":
    main()
