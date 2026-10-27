"""Resume-safe passes. Each writes one JSONL line per item as it goes, so a dead session keeps its progress."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from tqdm.auto import tqdm


def jl_read(path):
    return {json.loads(l)["uid"]: json.loads(l) for l in open(path)} if os.path.exists(path) else {}


def run_pass(path, todo_items, fn, name=None, timings=None):
    done = jl_read(path)
    todo = [it for it in todo_items if it["uid"] not in done]
    t0 = time.time()
    with open(path, "a") as fh:
        for it in tqdm(todo, desc=name or path.stem):
            fh.write(json.dumps(fn(it)) + "\n"); fh.flush()
    elapsed = time.time() - t0
    print(f"{path.stem}: {len(done)} cached + {len(todo)} new in {elapsed:.0f}s")
    if timings is not None:
        timings[Path(path).stem] = round(elapsed, 1)
    return jl_read(path)


def record_pass_seconds(run_info, timings):
    """Merge per-pass elapsed seconds into run_info.json without touching the JSONL passes."""
    info = json.load(open(run_info)) if Path(run_info).exists() else {}
    info.setdefault("pass_seconds", {}).update(timings)
    with open(run_info, "w") as fh:
        json.dump(info, fh, indent=2)


def run_all_passes(runner, items, subs, cfg, paths):
    U = {it["uid"]: it for it in items}
    c1k = [U[u] for u in subs[1000] if u in U]
    timings = {}
    G = run_pass(paths.run / "greedy.jsonl", items, runner.greedy_item, timings=timings)
    if cfg.run_consistency:
        run_pass(paths.run / "consistency.jsonl", c1k, lambda it: runner.cons_item(it, G), timings=timings)
    if cfg.run_verbalised:
        run_pass(paths.run / "verbalised.jsonl", c1k, lambda it: runner.verb_item(it, G), timings=timings)
    record_pass_seconds(getattr(paths, "run_info", Path(paths.run) / "run_info.json"), timings)
    return G
