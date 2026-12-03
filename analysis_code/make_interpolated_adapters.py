"""A3: build adapters interpolated toward the base model. Scaling lora_B by alpha gives W + alpha * (B A), exactly.

    python analysis_code/make_interpolated_adapters.py --ladder-dir ladder

reads the adapters that exist under ladder/outputs/ladder/qwen25vl_3b (C and R2 by default), writes
<run>_a025 / _a050 / _a075 next to them, and writes ladder/configs/A3_interp.json plus
ladder/queue_A3.json in the repository's queue format. Evaluate the new folders with the repository's
own entry point:

    python ladder/run_queue.py --jobs queue_A3.json --eval-only

alpha = 0 is the base model and alpha = 1 already exists. Requires torch/safetensors for the bf16 weights.
If an adapter is missing (step 0), it is skipped; retrain it first and run this again.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def scale_lora_B(tensors: dict, alpha: float) -> dict:
    """Return a copy with every lora_B tensor multiplied by alpha. Works on numpy arrays or torch tensors."""
    out = {}
    n = 0
    for k, v in tensors.items():
        if "lora_B" in k:
            out[k] = v * alpha
            n += 1
        else:
            out[k] = v
    if n == 0:
        raise ValueError("no lora_B tensors found")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder-dir", default="ladder")
    ap.add_argument("--model", default="qwen25vl_3b")
    ap.add_argument("--runs", nargs="+", default=["C", "R2"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    a = ap.parse_args()
    from safetensors.torch import load_file, save_file

    ladder = Path(a.ladder_dir)
    root = ladder / "outputs" / "ladder" / a.model
    cdir = ladder / "configs"
    cdir.mkdir(parents=True, exist_ok=True)
    rungs, jobs = {}, []
    for run in a.runs:
        src = root / run
        w = src / "adapter" / "adapter_model.safetensors"
        if not w.exists():
            print(f"skip {run}: {w} not found (see step0_audit.py)")
            continue
        t = load_file(str(w))
        tj = src / "train.json"
        n_items = 500
        if tj.exists():
            n_items = int(json.loads(tj.read_text()).get("n_train") or n_items)
        for al in a.alphas:
            tag = f"{run}_a{int(round(al * 100)):03d}"
            d = root / tag / "adapter"
            d.mkdir(parents=True, exist_ok=True)
            save_file({k: v.contiguous() for k, v in scale_lora_B(t, al).items()}, str(d / "adapter_model.safetensors"))
            shutil.copy(src / "adapter" / "adapter_config.json", d / "adapter_config.json")
            if tj.exists():
                shutil.copy(tj, root / tag / "train.json")
            rungs[tag] = n_items
            jobs.append({"config": "configs/A3_interp.json", "rung": tag})
            print("wrote", d)
    if not jobs:
        raise SystemExit("no source adapters found; nothing to interpolate (retrain C/R2 first)")

    (cdir / "A3_interp.json").write_text(json.dumps(
        {"model": a.model, "seeds": [0], "rungs": rungs}, indent=2) + "\n")
    qp = ladder / "queue_A3.json"
    qp.write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"wrote {cdir / 'A3_interp.json'} and {len(jobs)} jobs to {qp}")
    print(f"run: python ladder/run_queue.py --jobs queue_A3.json --eval-only")


if __name__ == "__main__":
    main()
