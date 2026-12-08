"""Ladder config, paths, and the hook-up to the pilot and E0 code. Nothing here touches the GPU."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # the ladder/ folder; relative paths in the config resolve against it
# training seeds this stage accepts. 0-2 are the original three; 3-4 extend the same arms (U4).
SUPPORTED_SEEDS = (0, 1, 2, 3, 4)


def optimizer_steps(epochs: int, n_examples: int, accum: int) -> int:
    return -(-epochs * n_examples // accum)


def r2_reference_steps() -> int:
    """R2's committed optimizer-step count, read from configs/ladder_all.json.

    The composition arms are matched to the same number of steps as R2; deriving it here keeps the
    assertion honest if R2's size or epochs ever change.
    """
    ref = json.load(open(ROOT / "configs" / "ladder_all.json"))
    return optimizer_steps(ref.get("epochs", 2), ref["rungs"]["R2"], ref.get("accum", 16))


@dataclass
class LadderConfig:
    model: str = "qwen25vl_3b"          # a key of e0_medvlm/e0/config.py MODEL_REGISTRY; outputs go to outputs/ladder/<model>/
    seed: int = 0                       # one seed in this stage
    rungs: dict = field(default_factory=lambda: {"R1": 100, "R2": 500})
    # optimizer settings: the pilot's, identical for every rung (only the number of examples changes)
    epochs: int = 2
    accum: int = 16
    lr: float = 1e-4
    rank: int = 16
    max_visual_tokens: int = 256
    # eval: identical to E0
    max_new_tokens: int = 8
    dtype: str = "auto"
    attn: str = "sdpa"
    n_samples: int = 5
    temperature: float = 0.7
    run_consistency: bool = True
    run_verbalised: bool = True
    smoke_n: int = 24
    eval_limit: int = 0                 # >0: evaluate only this many evenly spaced battery items (wiring checks; the result is marked partial)
    require_full_images: bool = True
    extra_image_roots: list = field(default_factory=list)
    # pool
    pool_sources: list = field(default_factory=lambda: ["vqa_rad", "slake", "pathvqa"])
    # chosen, not derived: radiology share of every rung. 10% of R4 (10000) is 1000, which is half
    # the radiology pool, so R4 keeps headroom and R5 can resample. Says nothing about radiology
    # fine-tuning on its own; that claim needs the fixed-N composition arms.
    pool_ratio: dict = field(default_factory=lambda: {"SLAKE": 0.10})
    # the composition arm: source -> fraction of every rung. None means "use pool_ratio", which is
    # the ladder's historical mix. Fractions must sum to <= 1; the remainder comes from the other
    # sources in pool proportion.
    composition: dict | None = None
    # explicit seed list for a config that will be run at several seeds; `seed` stays the seed of
    # this invocation. None means the single-seed behaviour of the original ladder configs.
    seeds: list | None = None
    dhash_max_dist: int = 4             # near-duplicate image threshold (Hamming bits of the 64-bit dhash); 0 = exact dhash only
    # where things live (relative paths resolve against ladder/)
    pilot_dir: str = "../pilot"
    e0_dir: str = "../e0_medvlm"
    e0_out: str = "../e0_medvlm/outputs"    # E0 outputs: battery_*.json, qwen25vl_3b/ (R0)
    out_dir: str = "outputs"

    def validate(self):
        # Fail on a mistyped model key at config load, not hours later at model load. e0/config.py imports no torch, so this
        # is cheap; the path is the same one add_import_paths sets up later (setup() calls validate before add_import_paths).
        e0_dir = _res(self.e0_dir)
        assert e0_dir.exists(), f"{e0_dir} not found; set e0_dir in the config"
        if str(e0_dir) not in sys.path: sys.path.insert(0, str(e0_dir))
        from e0.config import MODEL_REGISTRY
        assert self.model in MODEL_REGISTRY, f"unknown model {self.model!r}; known: {sorted(MODEL_REGISTRY)}"
        assert self.seed in SUPPORTED_SEEDS, f"seeds are {SUPPORTED_SEEDS} only"
        assert all(isinstance(v, int) and v > 0 for v in self.rungs.values()), "rung sizes must be positive ints"
        if self.seeds is not None:
            assert self.seeds, "seeds must be a non-empty list when set"
            assert all(s in SUPPORTED_SEEDS for s in self.seeds), f"seeds are {SUPPORTED_SEEDS} only"
            assert self.seed in self.seeds, f"seed {self.seed} is not in seeds {self.seeds}"
        comp = self.effective_composition()
        if comp:
            assert all(0 < float(f) <= 1 for f in comp.values()), f"composition fractions must be in (0, 1]: {comp}"
            assert sum(float(f) for f in comp.values()) <= 1 + 1e-9, f"composition fractions sum above 1: {comp}"
            assert all(s in {"SLAKE", "VQA-RAD", "PathVQA"} for s in comp), f"unknown source in composition: {comp}"
        # The composition/scale arms are matched to R2's 63 optimizer steps. Derive that number
        # from the committed R2 config rather than hardcoding it.
        if set(self.rungs) & {"S500", "S1000"}:
            exp = optimizer_steps(self.epochs, max(self.rungs.values()), self.accum)
            ref = r2_reference_steps()
            assert exp == ref, (f"optimizer_steps would be {exp}, but R2's committed config gives {ref}; "
                                f"adjust epochs/accum so the composition arm is step-matched")
        return self

    def effective_composition(self):
        return self.composition if self.composition is not None else self.pool_ratio

    def to_dict(self): return asdict(self)


def _res(p: str) -> Path:
    p = Path(p); return p if p.is_absolute() else (ROOT / p).resolve()


class LPaths:
    def __init__(self, cfg: LadderConfig):
        self.pilot = _res(cfg.pilot_dir); self.e0_dir = _res(cfg.e0_dir); self.e0_out = _res(cfg.e0_out)
        self.out = _res(cfg.out_dir) / "ladder"
        self.pool = self.out / "pool"
        self.pool_jsonl = self.pool / "train_pool.jsonl"
        self.pool_report = self.pool / "pool_report.json"
        self.model = self.out / cfg.model
        self.table = self.model / "ladder_table.csv"
        self.battery_images = self.e0_out / "e0" / "battery_images.json"
        self.battery_items = self.e0_out / "e0" / "battery_items.json"
        self.r0_run = self.e0_out / "e0" / cfg.model

    def rung(self, name):
        d = self.model / name
        return d, d / "pilot_work", d / "adapter", d / "eval"


def add_import_paths(paths: LPaths):
    """e0 (package `e0`) and the pilot (package `src`) are imported from where they live; nothing is copied."""
    for p in (paths.e0_dir, paths.pilot):
        assert p.exists(), f"{p} not found; set pilot_dir / e0_dir in the config"
        if str(p) not in sys.path: sys.path.insert(0, str(p))


def load_config(config_path=None, overrides=None) -> LadderConfig:
    data = json.load(open(config_path)) if config_path else {}
    for kv in overrides or []:
        k, _, v = kv.partition("=")
        try:
            data[k] = json.loads(v)
        except json.JSONDecodeError:
            # windows paths are not valid JSON, so strip the quotes a shell added and keep the text
            data[k] = v[1:-1] if len(v) > 1 and v[0] == v[-1] and v[0] in "\"'" else v
    bad = set(data) - {f.name for f in fields(LadderConfig)}
    assert not bad, f"unknown config keys: {sorted(bad)}"
    return LadderConfig(**data).validate()


def setup(description, extra=None, argv=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config"); ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    if extra: extra(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    return cfg, LPaths(cfg), args
