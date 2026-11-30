"""Train one arm from an explicit draw file (draws/<name>.json from make_draw.py), then evaluate it. GPU.

Same wrappers as train_rung.py (the pilot's cmd_train via train_wrap), same pool guards, same eval
(eval_rung.py). Only the row selection differs: pool_ids come from the draw file instead of
select_rung. Output goes to outputs/ladder/qwen25vl_3b/<rung>/ exactly like every other rung.

  py train_draw.py --config configs/ladder_scale.json --rung RADC500 --draw draws/RADC500.json --seed 0
  py train_draw.py --config configs/ladder_scale.json --rung RADC500 --draw draws/RADC500.json --seed 0 --skip-eval

Match the optimizer-step count of the arm you compare against (R2 = 63 steps = 500 items x 2 epochs / 16);
the step count is printed and recorded in train.json.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, SUPPORTED_SEEDS, add_import_paths, optimizer_steps, r2_reference_steps, setup  # noqa: E402
import pool_lib as PL  # noqa: E402
from train_rung import load_pool  # noqa: E402


def extra(ap):
    ap.add_argument("--rung", required=True)
    ap.add_argument("--draw", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip-eval", action="store_true")


def main():
    cfg, paths, args = setup("Train one arm from a draw file", extra)
    if args.seed is not None:
        assert args.seed in SUPPORTED_SEEDS, f"seeds are {SUPPORTED_SEEDS} only"
        cfg.seed = args.seed
    draw_path = Path(args.draw)
    draw = json.load(open(draw_path))
    add_import_paths(paths)
    pool, rep = load_pool(paths)
    from e0.config import EXPECT_ITEMS_SHA256
    assert rep["battery_items_sha256"] == EXPECT_ITEMS_SHA256, "pool was deduped against a different battery than frozen v1"
    assert draw["pool_sha256"] == rep["pool_sha256"], "draw was built against a different pool"
    ids = draw["pool_ids"]
    assert len(ids) == draw["n"] == len(set(ids)), "draw has wrong size or duplicates"
    by_id = {r["pool_id"]: r for r in pool}
    missing = [i for i in ids if i not in by_id]
    assert not missing, f"{len(missing)} draw ids not in the pool, e.g. {missing[:3]}"
    rows = [by_id[i] for i in ids]
    comp = PL.composition(rows)
    steps = optimizer_steps(cfg.epochs, len(rows), cfg.accum)
    print(f"{args.rung}: {len(rows)} examples | composition {comp} | strategy {draw['strategy']} | "
          f"effective cells {draw.get('effective_cells')} | {steps} optimizer steps (R2 reference: {r2_reference_steps()})")
    if steps != r2_reference_steps():
        print("WARNING: step count differs from R2; compare against an arm with the same steps or say so in the paper")
    rung_dir, work, adapter, _ = paths.rung(args.rung)
    rung_dir.mkdir(parents=True, exist_ok=True)
    from train_wrap import pilot_fingerprint, train_rung
    res = train_rung(cfg, rows, paths.pool, work, adapter, paths.pilot)
    res.update(rung=args.rung, composition=comp, composition_requested=None, pool_sha256=rep["pool_sha256"],
               pilot_src=pilot_fingerprint(paths.pilot), first_ids=[r["pool_id"] for r in rows[:3]], optimizer_steps=steps,
               draw_file=str(draw_path), draw_sha256=hashlib.sha256(open(draw_path, "rb").read()).hexdigest(),
               draw_strategy=draw["strategy"], draw_cells=draw.get("cells"), effective_cells=draw.get("effective_cells"),
               top1_share=draw.get("top1_share"), modality_filter=draw.get("modality_filter"))
    json.dump(res, open(rung_dir / "train.json", "w"), indent=2)
    print("train done ->", rung_dir / "train.json")
    if not args.skip_eval:
        fwd = (["--config", args.config] if args.config else []) + [x for kv in args.set for x in ("--set", kv)]
        cmd = [sys.executable, str(ROOT / "eval_rung.py"), *fwd, "--rung", args.rung, "--seed", str(cfg.seed)]
        print("\n######## eval_rung.py --rung", args.rung, flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(f"eval_rung.py failed (exit {rc}); rerun it alone with the same arguments")
    if not args.keep_adapter:
        w = Path(adapter) / "adapter_model.safetensors"
        if w.exists():
            w.unlink(); print("dropped adapter weights:", w)


if __name__ == "__main__":
    main()
