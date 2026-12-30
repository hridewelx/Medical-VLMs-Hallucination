"""Run the pilot's cmd_train on a pool subset. GPU.

It swaps the pilot's load_vqarad for the subset and runs in a per-rung work folder, so the pilot's relative output paths
land there. With save_epochs, the pilot's checkpoints are copied to <rung>/checkpoints/ep<N>/adapter.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path

from PIL import Image


class PoolDataset:
    """What cmd_train needs from a dataset: len() and ds[i] -> {"image", "question", "answer"}."""

    def __init__(self, rows, pool_dir):
        self.rows, self.pool_dir = rows, Path(pool_dir)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"image": Image.open(self.pool_dir / r["image_path"]).convert("RGB"), "question": r["question"], "answer": r["answer"]}


def pilot_fingerprint(pilot_dir):
    return {f: hashlib.sha256(open(Path(pilot_dir) / "src" / f, "rb").read()).hexdigest()[:16] for f in ("cli.py", "common.py")}


def train_rung(cfg, rows, pool_dir, work_dir, adapter_dir, pilot_dir, save_epochs=None):
    if str(pilot_dir) not in sys.path: sys.path.insert(0, str(pilot_dir))
    from src import cli as pilot_cli
    ds = PoolDataset(rows, pool_dir)
    args = Namespace(seed=cfg.seed, max_visual_tokens=cfg.max_visual_tokens, n_train=len(ds), epochs=cfg.epochs,
                     accum=cfg.accum, lr=cfg.lr, rank=cfg.rank, model=cfg.model)
    if save_epochs:
        args.save_epochs = sorted(set(save_epochs))  # only set when asked
    work_dir = Path(work_dir).resolve(); work_dir.mkdir(parents=True, exist_ok=True)
    orig_loader, cwd = pilot_cli.load_vqarad, os.getcwd()
    pilot_cli.load_vqarad = lambda n_train, n_eval, seed: (ds, None)
    os.chdir(work_dir)
    try:
        pilot_cli.cmd_train(args)
    finally:
        os.chdir(cwd); pilot_cli.load_vqarad = orig_loader
    src_adapter = work_dir / f"runs/pilot_s{cfg.seed}/adapter"
    res_json = work_dir / f"results/pilot/train_s{cfg.seed}.json"
    assert src_adapter.exists() and res_json.exists(), f"pilot cmd_train did not write where expected: {src_adapter}, {res_json}"
    adapter_dir = Path(adapter_dir)
    if adapter_dir.exists(): shutil.rmtree(adapter_dir)
    shutil.copytree(src_adapter, adapter_dir)
    res = json.load(open(res_json))
    if not save_epochs:
        return res
    rung_dir, ckpts = adapter_dir.parent, []
    for c in res.get("checkpoints", []):
        src, dst = work_dir / c["path"], rung_dir / "checkpoints" / f"ep{c['epoch']}" / "adapter"
        assert src.exists(), f"the pilot did not write checkpoint {src}"
        if dst.exists(): shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        ckpts.append({**c, "path": f"checkpoints/ep{c['epoch']}/adapter"})  # relative to the rung folder
    if cfg.epochs in save_epochs:
        ckpts.append({"epoch": cfg.epochs, "micro_steps": res["micro_steps"], "optimizer_steps": -(-res["micro_steps"] // cfg.accum),
                      "pending_microbatches": 0, "path": "adapter", "final": True})
    missing = sorted(set(save_epochs) - {c["epoch"] for c in ckpts})
    assert not missing, f"requested checkpoint epochs {missing} were not produced"
    res["checkpoints"] = ckpts
    return res
