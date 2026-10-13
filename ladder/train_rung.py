"""Stage: train one rung with the pilot's cmd_train on the first N items of the seeded pool order. GPU.

  python train_rung.py --config configs/ladder.json --rung R1
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
import pool_lib as PL


def extra(ap): ap.add_argument("--rung", required=True)


def load_pool(paths):
    assert paths.pool_jsonl.exists() and paths.pool_report.exists(), "No pool yet. Run train_pool.py first."
    rep = json.load(open(paths.pool_report))
    assert PL.file_sha256(paths.pool_jsonl) == rep["pool_sha256"], "train_pool.jsonl changed since train_pool.py wrote it"
    return [json.loads(l) for l in open(paths.pool_jsonl)], rep


def main():
    cfg, paths, args = setup("Train one rung", extra)
    assert args.rung in cfg.rungs, f"unknown rung {args.rung}; config has {cfg.rungs}"
    add_import_paths(paths)
    pool, rep = load_pool(paths)
    from e0.config import EXPECT_ITEMS_SHA256
    assert rep["battery_items_sha256"] == EXPECT_ITEMS_SHA256, "the pool was deduped against a different battery than the frozen v1"
    rows = PL.select_rung(pool, cfg.rungs[args.rung], cfg.seed, cfg.pool_ratio or None)
    comp = PL.composition(rows)
    print(f"{args.rung}: {len(rows)} examples from a pool of {len(pool)} | composition {comp}")
    rung_dir, work, adapter, _ = paths.rung(args.rung)
    from train_wrap import pilot_fingerprint, train_rung
    res = train_rung(cfg, rows, paths.pool, work, adapter, paths.pilot)
    res.update(rung=args.rung, composition=comp, pool_sha256=rep["pool_sha256"], pilot_src=pilot_fingerprint(paths.pilot),
               first_ids=[r["pool_id"] for r in rows[:3]], optimizer_steps=-(-cfg.epochs * len(rows) // cfg.accum))
    json.dump(res, open(rung_dir / "train.json", "w"), indent=2)
    print("train done ->", rung_dir / "train.json")


if __name__ == "__main__":
    main()
