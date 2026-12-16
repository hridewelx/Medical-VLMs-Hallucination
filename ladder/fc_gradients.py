"""FC gradients (GPU): base values and count-sketched LoRA-B gradients at the untrained adapter, for the FC forecast
(analysis_code/fc_forecast.py; registration ladder/PREREG_NOTE_FC_FORECAST.md).

The model is loaded and wrapped exactly as a training run does (pilot load_base, wrap_lora at rank 16 after
seed_everything(0)), so A holds its seed-0 initialisation and B = 0. Only the B matrices get gradients; the model runs in
eval mode (no LoRA dropout) under the training dtype's autocast.

Units:
- training row: d = logit P(supervised span), w = 1 / n_supervised_tokens; w * softplus(-d) equals the HF training loss.
- battery item: binary z = log mass(yes) - log mass(no); multiple choice u = log mass(c) - log mass(other options), c the
  base's choice. Prompts, chat template and answer-token sets are E0's (e0/battery.py make_prompt, Runner._label_ids).

Passes:
1. preconditioner: the full batches of the reference draw's first epoch, in training order. Each batch gradient is
   clipped at norm 1.0 as in training; P = 1 / max(sqrt(mean G^2), floor), floor = FLOOR_FRAC x the median of sqrt(mean G^2).
2. sketches: per unit, the count sketch of P^(1/2) g (all units) and of g (training rows), the exact squared norms, and
   the base value. Written in chunks, so an interrupted pass resumes.

  py fc_gradients.py --model qwen25vl_3b --plan fc_plan_qwen25vl_3b.json --out outputs/fc/qwen25vl_3b
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LABELS = ["yes", "no", "A", "B", "C", "D", "E", "F"]
SKETCH_DIM = 2 ** 16
SKETCH_SEED = 20261216
FLOOR_FRAC = 0.01
CHUNK = 128
RANK = 16
MAX_VISUAL_TOKENS = 256


# ----------------------------------------------------------------------------- tokens and inputs
def label_ids(tok, labels=LABELS) -> dict:
    """E0's answer-token sets (e0/model.py Runner._label_ids), so the forecast reads the same masses as the instrument."""
    out = {}
    for lab in labels:
        ids = set()
        for v in {lab, lab.capitalize(), lab.upper(), lab.lower()}:
            for s in (v, " " + v):
                e = tok.encode(s, add_special_tokens=False)
                if e and tok.decode([e[0]]).strip().lower() == lab.lower():
                    ids.add(e[0])
        out[lab] = sorted(ids)
    return out


def eval_inputs(proc, it, img, call_kw=None):
    """E0's prompt for a battery item (Runner.user_msg + Runner.prep), as model inputs on the CPU."""
    from e0.battery import make_prompt
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": make_prompt(it)}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return proc(text=[text], images=[img], return_tensors="pt", add_special_tokens=False, **(call_kw or {}))


# ----------------------------------------------------------------------------- the adapter at B = 0
def b_params(model) -> list:
    """(name, param) for every LoRA B matrix, sorted by name. Turns gradients off everywhere else."""
    out = []
    for n, p in model.named_parameters():
        is_b = "lora_B" in n
        p.requires_grad_(is_b)
        if is_b:
            out.append((n, p))
    assert out, "no lora_B parameters: wrap the model with LoRA first"
    out.sort(key=lambda t: t[0])
    nonzero = [n for n, p in out if float(p.detach().abs().max()) != 0.0]
    assert not nonzero, f"LoRA B is not zero at the start: {nonzero[:3]}"
    return out


def train_value(model, batch):
    """-> (d, w, loss). d = log P - log(1 - P) for the supervised span's probability P; w * softplus(-d) == HF loss."""
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**inputs).logits[0, :-1].float()
    tgt = batch["labels"][0, 1:].to(logits.device)
    m = tgt != -100
    n = int(m.sum())
    assert n > 0, "no supervised tokens"
    lp = torch.log_softmax(logits[m], -1).gather(1, tgt[m][:, None]).squeeze(1)
    log_p = torch.clamp(lp.sum(), max=-1e-7)
    d = log_p - torch.log(-torch.expm1(log_p))
    return d, 1.0 / n, float(-log_p.detach()) / n


def eval_value(model, enc, it, lbl):
    """-> (v, chosen). Binary: z = log mass(yes) - log mass(no). Multiple choice: u for the base's choice c."""
    logits = model(**enc).logits[0, -1].float()
    lp = torch.log_softmax(logits, -1)
    binary = it["question_type"] == "binary"
    labels = ["yes", "no"] if binary else sorted(it["options"])
    lm = {l: torch.logsumexp(lp[lbl[l]], 0) for l in labels}
    if binary:
        v = lm["yes"] - lm["no"]
        return v, ("yes" if float(v.detach()) > 0 else "no")
    c = max(labels, key=lambda l: float(lm[l].detach()))
    return lm[c] - torch.logsumexp(torch.stack([lm[l] for l in labels if l != c]), 0), c


def grads(value, params) -> list:
    return [g.detach().float() for g in torch.autograd.grad(value, [p for _, p in params])]


class CountSketch:
    """Count sketch of a list of tensors with fixed sizes: E<S a, S b> = <a, b>. Hash and signs are seeded per position."""

    def __init__(self, sizes, dim: int = SKETCH_DIM, seed: int = SKETCH_SEED, device="cpu"):
        assert dim % 2 == 0
        g = torch.Generator().manual_seed(seed)
        self.dim, self.idx, self.sgn = dim, [], []
        h = dim // 2
        for n in sizes:          # two independent count sketches, one per half of the buckets, each scaled by 1/sqrt(2)
            idx = [torch.randint(0, h, (int(n),), generator=g), h + torch.randint(0, h, (int(n),), generator=g)]
            sgn = [(torch.randint(0, 2, (int(n),), generator=g) * 2 - 1).float() / math.sqrt(2) for _ in range(2)]
            self.idx.append([i.to(device) for i in idx])
            self.sgn.append([s.to(device) for s in sgn])

    def __call__(self, tensors, scales=None) -> torch.Tensor:
        """The concatenation of the two half-sketches: its inner products are the mean of the two halves' estimates;
        each half alone, times 2, is an independent estimate (fc_forecast.kernels(half=0 or 1))."""
        out = torch.zeros(self.dim, dtype=torch.float32, device=self.idx[0][0].device)
        for k, t in enumerate(tensors):
            x = t.reshape(-1).float()
            if scales is not None:
                x = x * scales[k].reshape(-1)
            for idx, sgn in zip(self.idx[k], self.sgn[k]):
                out.index_add_(0, idx, x * sgn)
        return out


# ----------------------------------------------------------------------------- passes
def preconditioner(model, params, batches, accum: int = 16, clip: float = 1.0, eps: float = 1e-8,
                   floor_frac: float = FLOOR_FRAC) -> dict:
    """P from the full accumulation batches of `batches` (training inputs in micro-step order). Returns the per-tensor
    sqrt(P), ref_norm2 (mean squared norm of the clipped batch gradients), the number of batches and the floored share."""
    acc = [torch.zeros_like(p, dtype=torch.float32) for _, p in params]
    sq = [torch.zeros_like(p, dtype=torch.float32) for _, p in params]
    norms2, nb, micro = [], 0, 0
    for batch in batches:
        d, w, _ = train_value(model, batch)
        coef = -w * float(torch.sigmoid(-d)) / accum
        for a, g in zip(acc, grads(d, params)):
            a.add_(g, alpha=coef)
        micro += 1
        if micro % accum == 0:
            norm = math.sqrt(sum(float((a * a).sum()) for a in acc))
            f = min(1.0, clip / (norm + 1e-6))
            for s, a in zip(sq, acc):
                s.add_((a * f) ** 2)
                a.zero_()
            norms2.append((norm * f) ** 2)
            nb += 1
    assert nb > 0, "the reference draw has no full accumulation batch"
    rms = [torch.sqrt(s / nb) for s in sq]
    floor = floor_frac * float(torch.cat([r.reshape(-1) for r in rms]).median())
    floored = sum(int((r < floor).sum()) for r in rms) / sum(r.numel() for r in rms)
    sqrt_p = [1.0 / torch.sqrt(torch.clamp(r, min=floor) + eps) for r in rms]
    return {"sqrt_p": sqrt_p, "ref_norm2": float(np.mean(norms2)), "n_batches": nb, "floor": floor,
            "floored_share": floored}


def sketch_unit(sk: CountSketch, g, sqrt_p, raw: bool) -> dict:
    pre = [x * s for x, s in zip(g, sqrt_p)]
    out = {"pre": sk(pre).cpu().numpy(), "pre_norm2": float(sum(float((x * x).sum()) for x in pre))}
    if raw:
        out["raw"] = sk(g).cpu().numpy()
        out["raw_norm2"] = float(sum(float((x * x).sum()) for x in g))
    return out


def pack(sketches: np.ndarray):
    """float16 storage with a float32 scale per row."""
    scale = np.abs(sketches).max(axis=1, keepdims=True).astype(np.float32)
    scale[scale == 0] = 1.0
    return (sketches / scale * 60000.0).astype(np.float16), scale / 60000.0


def unpack(values, scale) -> np.ndarray:
    return values.astype(np.float32) * scale


# ----------------------------------------------------------------------------- rows of a training run
def rows_for(spec: dict, pool: list) -> list:
    """A run's training rows in draw order: {"config", "rung", "seed"} through select_rung, or {"draw": file} through the
    draw's pool_ids (train_rung.py and train_draw.py)."""
    import pool_lib as PL
    if "draw" in spec:
        by_id = {r["pool_id"]: r for r in pool}
        return [by_id[i] for i in json.load(open(HERE / spec["draw"]))["pool_ids"]]
    from config import load_config
    cfg = load_config(str(HERE / spec["config"]))
    cfg.seed = int(spec["seed"])
    return PL.select_rung(pool, cfg.rungs[spec["rung"]], cfg.seed, cfg.effective_composition() or None)


def check_first_ids(rows, train_json: Path):
    """Guard: the rebuilt draw must start with the pool ids the real run recorded."""
    if train_json.exists():
        rec = json.load(open(train_json)).get("first_ids")
        if rec:
            got = [r["pool_id"] for r in rows[:len(rec)]]
            assert got == rec, f"{train_json}: rebuilt draw starts {got}, the run recorded {rec}"


# ----------------------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True, help="JSON: reference run spec and training run specs (see the note)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from config import load_config, LPaths, add_import_paths
    cfg = load_config(None, [f"model={a.model}"]); paths = LPaths(cfg); add_import_paths(paths)
    from src.common import seed_everything, load_base, build_inputs, pick_dtype
    from src.cli import wrap_lora
    from train_rung import load_pool
    from eval_rung import load_battery
    from PIL import Image

    plan = json.load(open(a.plan))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pool, _ = load_pool(paths)
    pool_dir = paths.pool

    seed_everything(0)
    model, proc, dtype = load_base(MAX_VISUAL_TOKENS, model=a.model) if a.model != "qwen25vl_3b" else load_base(MAX_VISUAL_TOKENS)
    model = wrap_lora(model, RANK)
    model.eval()
    params = b_params(model)
    sizes = [p.numel() for _, p in params]
    sk = CountSketch(sizes, device=model.device)
    ctx = lambda: torch.autocast("cuda", dtype=dtype)
    print(f"[fc] {a.model}: {sum(sizes)/1e6:.1f}M B-parameters in {len(sizes)} tensors; sketch dim {SKETCH_DIM}")

    def train_batch(r):
        img = Image.open(pool_dir / r["image_path"]).convert("RGB")
        return build_inputs(proc, img, r["question"], r["answer"]).to(model.device)

    # 1. preconditioner from the reference draw's first epoch, in training order
    p_file = out / "preconditioner.pt"
    if p_file.exists():
        pre = torch.load(p_file, map_location=model.device)
    else:
        ref = plan["reference"]
        rows = rows_for(ref, pool)
        check_first_ids(rows, paths.model / ref["rung"] / "train.json")
        import random as _r
        order = list(range(len(rows))); _r.Random(int(ref["seed"])).shuffle(order)
        t0 = time.time()
        with ctx():
            pre = preconditioner(model, params, (train_batch(rows[i]) for i in order))
        torch.save(pre, p_file)
        json.dump({k: v for k, v in pre.items() if k != "sqrt_p"} | {"minutes": round((time.time() - t0) / 60, 1),
                  "reference": ref}, open(out / "preconditioner.json", "w"), indent=2)
    sqrt_p = pre["sqrt_p"]

    # 2. units: every training row of every planned run (union by pool_id), then the battery
    units, seen = [], set()
    for spec in plan["runs"]:
        rows = rows_for(spec, pool)
        if "rung" in spec:
            check_first_ids(rows, paths.model / spec.get("run", spec["rung"]) / "train.json")
        for r in rows:
            if r["pool_id"] not in seen:
                seen.add(r["pool_id"]); units.append(("train", r))
    ecfg, items, _, _, img_paths, _ = load_battery(cfg, paths)
    lbl = label_ids(proc.tokenizer)
    call_kw = dict(getattr(proc, "d2_call_kw", {}) or {})
    units += [("eval", it) for it in items]
    print(f"[fc] {sum(u[0] == 'train' for u in units)} training rows, {len(items)} battery items")

    for c0 in range(0, len(units), CHUNK):
        f = out / f"units_{c0 // CHUNK:05d}.npz"
        if f.exists():
            continue
        recs = []
        for kind, x in units[c0:c0 + CHUNK]:
            with ctx():
                if kind == "train":
                    d, w, loss = train_value(model, train_batch(x))
                    rec = {"id": x["pool_id"], "kind": "train", "v0": float(d), "w": w, "loss0": loss, "chosen": ""}
                    rec.update(sketch_unit(sk, grads(d, params), sqrt_p, raw=True))
                else:
                    enc = eval_inputs(proc, x, Image.open(img_paths[x["image_key"]]).convert("RGB"), call_kw).to(model.device)
                    if "pixel_values" in enc:
                        enc["pixel_values"] = enc["pixel_values"].to(dtype)
                    v, chosen = eval_value(model, enc, x, lbl)
                    rec = {"id": x["uid"], "kind": "binary" if x["question_type"] == "binary" else "mc",
                           "v0": float(v), "w": float("nan"), "loss0": float("nan"), "chosen": chosen}
                    rec.update(sketch_unit(sk, grads(v, params), sqrt_p, raw=False))
            recs.append(rec)
        pre_v, pre_s = pack(np.stack([r["pre"] for r in recs]))
        has_raw = [r for r in recs if "raw" in r]
        raw_v, raw_s = pack(np.stack([r["raw"] for r in has_raw])) if has_raw else (np.zeros((0, SKETCH_DIM), np.float16), np.zeros((0, 1), np.float32))
        np.savez(f, id=np.array([r["id"] for r in recs]), kind=np.array([r["kind"] for r in recs]),
                 v0=np.array([r["v0"] for r in recs]), w=np.array([r["w"] for r in recs]),
                 loss0=np.array([r["loss0"] for r in recs]), chosen=np.array([r["chosen"] for r in recs]),
                 pre=pre_v, pre_scale=pre_s, pre_norm2=np.array([r["pre_norm2"] for r in recs]),
                 raw_id=np.array([r["id"] for r in has_raw], dtype=str), raw=raw_v, raw_scale=raw_s,
                 raw_norm2=np.array([r["raw_norm2"] for r in has_raw]))
        print(f"[fc] chunk {c0 // CHUNK} done ({min(c0 + CHUNK, len(units))}/{len(units)})", flush=True)
    json.dump({"model": a.model, "plan": plan, "sketch_dim": SKETCH_DIM, "sketch_seed": SKETCH_SEED,
               "floor_frac": FLOOR_FRAC, "rank": RANK, "n_units": len(units)}, open(out / "manifest.json", "w"), indent=2)


if __name__ == "__main__":
    main()
