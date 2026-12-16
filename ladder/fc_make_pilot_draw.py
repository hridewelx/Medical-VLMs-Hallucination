"""FC pilot draw (FCP500): 500 pool items for the one fresh Qwen2.5-VL-3B run of the FC pilot (PREREG_NOTE_FC_FORECAST.md).

Deterministic, from the committed pool only (no model, no run output): the items of R2's five seed draws
(select_rung, n = 500, seeds 0 to 4, 10% SLAKE) are excluded, and each source then takes R2 seed 0's count from a
seeded shuffle of its remaining items. Written to draws/FCP500.json in train_draw.py's format.

  py fc_make_pilot_draw.py
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pool_lib as PL                                    # noqa: E402

SEED = 20261216
RATIO = {"SLAKE": 0.10}


def build(pool: list, pool_sha: str) -> dict:
    used = {r["pool_id"] for s in range(5) for r in PL.select_rung(pool, 500, s, RATIO)}
    counts = PL.composition(PL.select_rung(pool, 500, 0, RATIO))
    rng = random.Random(SEED)
    ids = []
    for src in sorted(counts):
        free = sorted(r["pool_id"] for r in pool if r["source"] == src and r["pool_id"] not in used)
        rng.shuffle(free)
        ids += free[:counts[src]]
    rng.shuffle(ids)
    assert len(ids) == 500 == len(set(ids)) and not (set(ids) & used)
    return {"name": "FCP500", "strategy": "fresh: R2 seed-0 source counts, excluding R2 seeds 0-4", "n": 500,
            "seed": SEED, "source": "pool", "pool_sha256": pool_sha, "counts": counts, "pool_ids": ids}


def main():
    from config import load_config, LPaths
    from train_rung import load_pool
    paths = LPaths(load_config(None))
    pool, rep = load_pool(paths)
    draw = build(pool, rep["pool_sha256"])
    out = HERE / "draws" / "FCP500.json"
    assert not out.exists(), f"{out} exists; the pilot draw is written once"
    json.dump(draw, open(out, "w"), indent=1)
    print(f"wrote {out}: {draw['counts']}")


if __name__ == "__main__":
    main()
