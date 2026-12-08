"""Run configuration, fixed constants and output paths. Nothing here touches the GPU."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

# frozen-battery constants: change these and the freeze check in battery.py will stop the run
MEDHEVAL_SHA = "7f7d980e676890ed99513f4629fd4d5af19bc8b9"
EXPECT_ITEMS_SHA256 = "c8413f31ea75b5d392822c56c853d25fd4e9cf4a1a64b4629e700b66aa3b4243"
SUBSET_SIZES = (1000, 2000)     # C1k (consistency + verbalised) inside B2k inside the full battery
# Recorded in run_info.json, not computed anywhere. Check the report against it by hand.
E0_RULE = "PASS if format_ok>=0.95, n=3471 paired, strict acc>0.446 floor, confidences finite, no missing images"

# fp16_ok=False -> overflows in fp16 (NaN logits)
MODEL_REGISTRY = {
    "qwen25vl_3b": dict(hf="Qwen/Qwen2.5-VL-3B-Instruct", kind="qwen", fp16_ok=True),
    "gemma3_4b_it": dict(hf="google/gemma-3-4b-it", kind="auto", fp16_ok=False),
    "medgemma_4b_it": dict(hf="google/medgemma-4b-it", kind="auto", fp16_ok=False),
    # D1 screen / D2 replication candidates. call_kw keeps one global view per image so visual tokens stay comparable to
    # Qwen's 256 cap; it is applied by Runner.prep below, by screen_d1.py, and by the pilot's build_inputs for non-Qwen models.
    "smolvlm2_2b": dict(hf="HuggingFaceTB/SmolVLM2-2.2B-Instruct", kind="auto", fp16_ok=False, call_kw=dict(do_image_splitting=False)),
    "internvl3_2b": dict(hf="OpenGVLab/InternVL3-2B-hf", kind="auto", fp16_ok=False, call_kw=dict(crop_to_patches=False)),
    "qwen25vl_7b": dict(hf="Qwen/Qwen2.5-VL-7B-Instruct", kind="qwen", fp16_ok=True),
    # intended: same weights in 4-bit NF4 through bitsandbytes (pinned in requirements-lock.txt); the bf16 weights alone are
    # about 15.4 GiB. NOT IMPLEMENTED: Runner.load and the pilot's load_base refuse quant entries rather than silently
    # loading full-precision weights, so this key cannot run until a bitsandbytes path is added.
    "qwen25vl_7b_nf4": dict(hf="Qwen/Qwen2.5-VL-7B-Instruct", kind="qwen", fp16_ok=True, quant="nf4"),
    # D1 tier A: pinned environment, no new packages.
    "internvl35_2b": dict(hf="OpenGVLab/InternVL3_5-2B-HF", kind="auto", fp16_ok=False, call_kw=dict(crop_to_patches=False)),
    "qwen3vl_2b": dict(hf="Qwen/Qwen3-VL-2B-Instruct", kind="auto", fp16_ok=False,
                       call_kw=dict(size=dict(shortest_edge=65536, longest_edge=262144))),
}


@dataclass
class Config:
    model: str = "gemma3_4b_it"
    seed: int = 0
    max_visual_tokens: int = 256     # Qwen-only, ignored by Gemma and MedGemma. 256 -> 256*28*28 pixels
    max_new_tokens: int = 8
    dtype: str = "auto"              # auto | bf16 | fp16
    attn: str = "sdpa"
    n_samples: int = 5               # consistency samples per item
    temperature: float = 0.7
    run_consistency: bool = True
    run_verbalised: bool = True
    require_full_images: bool = True # False only for smoke tests, items without an image are then dropped
    extra_image_roots: list = field(default_factory=list)
    smoke_n: int = 24
    out_dir: str = ""                # "" -> ./outputs
    medheval_dir: str = ""           # "" -> clone into <out_dir>/MedHEval, set to reuse an existing clone

    def validate(self):
        assert self.model in MODEL_REGISTRY, f"unknown model {self.model!r}; known: {sorted(MODEL_REGISTRY)}"
        assert self.dtype in ("auto", "bf16", "fp16"), f"dtype must be auto, bf16 or fp16, got {self.dtype!r}"
        assert not E0_RULE.startswith("TODO"), "Write your E0 pass rule in E0_RULE (e0/config.py) first."
        return self

    def to_dict(self):
        return asdict(self)


def load_config(config_path: str | None = None, overrides: list[str] | None = None) -> Config:
    """JSON file first, then key=value overrides (values parsed as JSON where possible)."""
    data = json.load(open(config_path)) if config_path else {}
    for kv in overrides or []:
        k, _, v = kv.partition("=")
        try:
            data[k] = json.loads(v)
        except json.JSONDecodeError:
            data[k] = v
    known = {f.name for f in fields(Config)}
    bad = set(data) - known
    assert not bad, f"unknown config keys: {sorted(bad)}"
    return Config(**data).validate()


class Paths:
    """Every file the pipeline reads or writes, in one place.

    Results and raw downloads are kept apart: results live under out_dir
    (outputs/), downloads under a sibling data/ directory. Models that share
    a battery share the downloads.
    """

    def __init__(self, cfg: Config):
        self.out = Path(cfg.out_dir) if cfg.out_dir else Path("outputs")
        self.data = self.out.parent / "data"
        self.e0 = self.out / "e0"
        self.run = self.e0 / cfg.model                  # per-model outputs: jsonl passes, predictions.csv, reports, figures
        self.medheval = Path(cfg.medheval_dir) if cfg.medheval_dir else self.data / "MedHEval"
        self.slake = self.data / "slake"
        self.vqarad = self.data / "vqarad"
        self.items = self.e0 / "battery_items.json"
        self.subsets = self.e0 / "battery_subsets.json"
        self.manifest = self.e0 / "battery_manifest.json"
        self.image_paths = self.e0 / "image_paths.json"
        self.image_hashes = self.e0 / "battery_images.json"
        self.run_info = self.run / "run_info.json"
        self.run.mkdir(parents=True, exist_ok=True)
