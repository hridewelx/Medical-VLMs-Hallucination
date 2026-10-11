"""Resume-safe passes. Each writes one JSONL line per item as it goes, so a dead session keeps its progress."""
from __future__ import annotations

import json
import os
import time

from tqdm.auto import tqdm


def jl_read(path):
    return {json.loads(l)["uid"]: json.loads(l) for l in open(path)} if os.path.exists(path) else {}


def run_pass(path, todo_items, fn, name=None):
    done = jl_read(path)
    todo = [it for it in todo_items if it["uid"] not in done]
    t0 = time.time()
    with open(path, "a") as fh:
        for it in tqdm(todo, desc=name or path.stem):
            fh.write(json.dumps(fn(it)) + "\n"); fh.flush()
    print(f"{path.stem}: {len(done)} cached + {len(todo)} new in {time.time()-t0:.0f}s")
    return jl_read(path)


def run_all_passes(runner, items, subs, cfg, paths):
    U = {it["uid"]: it for it in items}
    c1k = [U[u] for u in subs[1000] if u in U]
    G = run_pass(paths.run / "greedy.jsonl", items, runner.greedy_item)
    if cfg.run_consistency: run_pass(paths.run / "consistency.jsonl", c1k, lambda it: runner.cons_item(it, G))
    if cfg.run_verbalised: run_pass(paths.run / "verbalised.jsonl", c1k, lambda it: runner.verb_item(it, G))
    return G
