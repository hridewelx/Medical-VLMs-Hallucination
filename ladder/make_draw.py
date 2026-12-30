"""Build a fixed-size draw from the SLAKE slice of the pool. CPU. Needs slake_meta.csv from pool_metadata.py.

  py make_draw.py --name RADB500 --n 500 --strategy stratified   --seed 0
  py make_draw.py --name RADC500 --n 500 --strategy concentrated --seed 0

Strategies: natural (random), stratified (even over modality x location cells), concentrated (most frequent cells first).
--modality restricts the slice first. Writes draws/<name>.json for train_draw.py.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def allocate_even(sizes, n, rng):
    """As even as possible, never above a cell's size. Returns {cell: count}."""
    alloc = {c: 0 for c in sizes}
    remaining = n
    while remaining > 0:
        active = [c for c in sizes if alloc[c] < sizes[c]]
        if not active:
            raise ValueError(f"asked for {n} items but the cells only hold {sum(sizes.values())}")
        give = max(1, remaining // len(active))
        rng.shuffle(active)
        for c in active:
            add = min(give, sizes[c] - alloc[c], remaining)
            alloc[c] += add; remaining -= add
            if remaining == 0:
                break
    return alloc


def build(cells, n, strategy, rng):
    """cells: {cell: [pool_id, ...]} -> list of n pool_ids."""
    for ids in cells.values():
        ids.sort()
    total = sum(len(v) for v in cells.values())
    if n > total:
        raise ValueError(f"N={n} exceeds the {total} items available")
    if strategy == "natural":
        flat = [i for ids in cells.values() for i in ids]
        flat.sort(); rng.shuffle(flat)
        return flat[:n]
    if strategy == "stratified":
        alloc = allocate_even({c: len(v) for c, v in cells.items()}, n, rng)
        out = []
        for c in sorted(cells, key=str):
            ids = list(cells[c]); rng.shuffle(ids); out += ids[:alloc[c]]
        return out
    if strategy == "concentrated":
        out = []
        for c in sorted(cells, key=lambda c: (-len(cells[c]), str(c))):
            ids = list(cells[c]); rng.shuffle(ids)
            out += ids[:n - len(out)]
            if len(out) == n:
                break
        return out
    raise ValueError(strategy)


def narrowness(cell_counts):
    n = sum(cell_counts.values())
    p = [c / n for c in cell_counts.values() if c]
    return {"effective_cells": round(math.exp(-sum(x * math.log(x) for x in p)), 2), "top1_share": round(max(p), 4),
            "cells_used": len(p)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--strategy", choices=["natural", "stratified", "concentrated"], required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--modality", default=None)
    ap.add_argument("--cell-cols", nargs="+", default=["modality", "location"])
    ap.add_argument("--pool-dir", default=str(ROOT / "outputs/ladder/pool"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pool_dir = Path(a.pool_dir)
    rep = json.load(open(pool_dir / "pool_report.json"))
    meta = list(csv.DictReader(open(pool_dir / "slake_meta.csv", newline="", encoding="utf-8")))
    if a.modality:
        meta = [m for m in meta if m["modality"].lower() == a.modality.lower()]
        assert meta, f"no SLAKE pool items with modality {a.modality}"
    cells = {}
    for m in meta:
        cells.setdefault(tuple(m[c] for c in a.cell_cols), []).append(m["pool_id"])
    ids = build(cells, a.n, a.strategy, random.Random(a.seed))
    assert len(ids) == a.n == len(set(ids)), "draw has wrong size or duplicates"
    by_id = {m["pool_id"]: tuple(m[c] for c in a.cell_cols) for m in meta}
    counts = {}
    for i in ids:
        k = " | ".join(by_id[i]); counts[k] = counts.get(k, 0) + 1
    out = {"name": a.name, "strategy": a.strategy, "n": a.n, "seed": a.seed, "source": "SLAKE", "modality_filter": a.modality,
           "cell_cols": a.cell_cols, "pool_sha256": rep["pool_sha256"], "cells": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
           **narrowness(counts), "pool_ids": ids}
    path = Path(a.out) if a.out else ROOT / "draws" / f"{a.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}: n={a.n}, {out['cells_used']} cells, effective cells {out['effective_cells']}, top-1 share {out['top1_share']}")
    for k, v in list(out["cells"].items())[:8]:
        print(f"   {v:5d}  {k}")


if __name__ == "__main__":
    main()
