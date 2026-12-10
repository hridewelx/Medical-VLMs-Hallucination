"""Stage: train one rung with the pilot's cmd_train on the first N items of the seeded pool order. GPU.

  python train_rung.py --config configs/ladder.json --rung R1 [--seed 0] [--save-epochs 1,2,5]

Adapter weights are kept by default (~230 MB per run): pass `--no-keep-adapter` only when you have
decided you will never need to re-evaluate that run.

--save-epochs keeps the adapter after those epochs of THIS run under <rung>/checkpoints/ep<N>/adapter (the last epoch is the
rung's own adapter) and lists them in train.json. They are checkpoints of the long run, not separate short runs.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SUPPORTED_SEEDS, add_import_paths, optimizer_steps, setup
import pool_lib as PL


def extra(ap):
    ap.add_argument("--rung", required=True)
    ap.add_argument("--seed", type=int, help="override cfg.seed; must be in cfg.seeds when that is set")
    ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True,
                    help="keep adapter weights on disk (default: keep)")
    ap.add_argument("--save-epochs", default=None,
                    help="comma-separated 1-based epochs to checkpoint, each between 1 and cfg.epochs (default: none)")


def parse_save_epochs(text, epochs):
    """'1,2,5' -> [1, 2, 5]; None or '' -> None. Checked here so a typo fails before the model is loaded."""
    if not text:
        return None
    eps = sorted({int(x) for x in text.split(",") if x.strip()})
    assert eps and all(1 <= e <= epochs for e in eps), f"--save-epochs {text!r}: every epoch must be between 1 and {epochs}"
    return eps


def load_pool(paths):
    assert paths.pool_jsonl.exists() and paths.pool_report.exists(), "No pool yet. Run train_pool.py first."
    rep = json.load(open(paths.pool_report))
    assert PL.file_sha256(paths.pool_jsonl) == rep["pool_sha256"], "train_pool.jsonl changed since train_pool.py wrote it"
    return [json.loads(l) for l in open(paths.pool_jsonl)], rep


def main():
    cfg, paths, args = setup("Train one rung", extra)
    if args.seed is not None:
        if cfg.seeds is not None:
            assert args.seed in cfg.seeds, f"--seed {args.seed} not in config seeds {cfg.seeds}"
        assert args.seed in SUPPORTED_SEEDS, f"seeds are {SUPPORTED_SEEDS} only"
        cfg.seed = args.seed
    assert args.rung in cfg.rungs, f"unknown rung {args.rung}; config has {cfg.rungs}"
    save_epochs = parse_save_epochs(args.save_epochs, cfg.epochs)
    add_import_paths(paths)
    pool, rep = load_pool(paths)
    from e0.config import EXPECT_ITEMS_SHA256
    assert rep["battery_items_sha256"] == EXPECT_ITEMS_SHA256, "the pool was deduped against a different battery than the frozen v1"
    comp_requested = cfg.effective_composition()
    n = cfg.rungs[args.rung]
    rows = PL.select_rung(pool, n, cfg.seed, comp_requested or None)
    comp = PL.composition(rows)
    # exact-count check: every source named in the composition arm gets exactly round(n * fraction)
    for source, frac in (comp_requested or {}).items():
        want = int(round(n * float(frac)))
        got = comp.get(source, 0)
        assert got == want, f"{args.rung}: composition wants {source}={want}, draw has {got}"
    assert sum(comp.values()) == n, f"{args.rung}: draw has {sum(comp.values())} items, wanted {n}"
    print(f"{args.rung}: {len(rows)} examples from a pool of {len(pool)} | composition {comp}")
    rung_dir, work, adapter, _ = paths.rung(args.rung)
    from train_wrap import pilot_fingerprint, train_rung
    res = train_rung(cfg, rows, paths.pool, work, adapter, paths.pilot, save_epochs=save_epochs)
    res.update(rung=args.rung, composition=comp, composition_requested=comp_requested,
               pool_sha256=rep["pool_sha256"], pilot_src=pilot_fingerprint(paths.pilot),
               first_ids=[r["pool_id"] for r in rows[:3]],
               optimizer_steps=optimizer_steps(cfg.epochs, len(rows), cfg.accum))
    json.dump(res, open(rung_dir / "train.json", "w"), indent=2)
    if not args.keep_adapter:
        weights = Path(adapter) / "adapter_model.safetensors"
        if weights.exists():
            weights.unlink()
            print("dropped adapter weights (--no-keep-adapter):", weights)
    print("train done ->", rung_dir / "train.json")


if __name__ == "__main__":
    main()
