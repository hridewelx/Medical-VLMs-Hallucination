"""A3: build adapters interpolated toward the base model. Scaling lora_B by alpha gives W + alpha * (B A), exactly.

    python make_interpolated_adapters.py --src ladder/outputs/ladder/qwen25vl_3b/C --alphas 0.25 0.5 0.75 \\
        --dst ladder/outputs/ladder/qwen25vl_3b

creates <dst>/C_a025/adapter/ (weights and adapter_config.json) and copies train.json. Evaluate each new folder with the
repository's own evaluation entry point so the outputs have the same format. I have not seen that script, so check how
it finds the adapter (rung name versus path) and whether it needs a config entry for the new folder name.
Requires torch for bf16 weights. alpha = 0 is the base model and alpha = 1 already exists.
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--src", required=True)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    from safetensors.torch import load_file, save_file

    src = Path(a.src)
    t = load_file(str(src / "adapter" / "adapter_model.safetensors"))
    for al in a.alphas:
        tag = f"{src.name}_a{int(round(al * 100)):03d}"
        d = Path(a.dst) / tag / "adapter"
        d.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in scale_lora_B(t, al).items()}, str(d / "adapter_model.safetensors"))
        shutil.copy(src / "adapter" / "adapter_config.json", d / "adapter_config.json")
        if (src / "train.json").exists():
            shutil.copy(src / "train.json", Path(a.dst) / tag / "train.json")
        print("wrote", d)


if __name__ == "__main__":
    main()
