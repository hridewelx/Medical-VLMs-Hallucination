"""Model loading, dtype choice, the three confidence instruments, and the smoke test. Needs torch + a GPU."""
from __future__ import annotations

import collections
import gc
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from .battery import make_prompt
from .config import MODEL_REGISTRY
from .parsers import (parse_answer, parse_binary, parse_binary_medheval, parse_conf, parse_mc, parse_mc_medheval)

GEN_GREEDY = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
VERB_PROMPT = "How confident are you that your answer is correct? Reply with only a number from 0 to 100."


class SmokeTestFailed(RuntimeError):
    pass


def choose_dtype(requested: str, capability: int, fp16_ok: bool):
    """Explicit request wins. Otherwise bf16 on bf16 GPUs; on T4/P100 fp16 only for models that survive it."""
    if requested == "bf16": return torch.bfloat16
    if requested == "fp16": return torch.float16
    if capability >= 8: return torch.bfloat16
    return torch.float16 if fp16_ok else torch.bfloat16


def quant_kwargs(spec: dict, dtype, model_key: str = "") -> dict:
    """from_pretrained keywords for a registry entry's quantization. None -> {} (the unchanged full-precision load).
    'nf4' -> bitsandbytes 4-bit NF4 with double quantization and compute in the run's dtype, the same settings as the D1
    screen. Anything else is refused, so a quantized key can never load silently in full precision."""
    quant = spec.get("quant")
    if quant is None:
        return {}
    if quant != "nf4":
        raise NotImplementedError(f"{model_key} requests quantization {quant!r}; only 'nf4' (bitsandbytes 4-bit) is implemented.")
    if dtype is None:
        return {"quant": "nf4"}
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)}


def hf_token():
    return os.environ.get("HF_TOKEN")


def free_gpu():
    """Drop leftovers from a failed earlier run in the same process (notebook use)."""
    for a in ("last_traceback", "last_value", "last_type", "last_exc"):
        if hasattr(sys, a): setattr(sys, a, None)
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


class Runner:
    def __init__(self, cfg, img_paths: dict):
        self.cfg = cfg
        self.spec = MODEL_REGISTRY[cfg.model]
        self.img_paths = img_paths
        self.model = self.proc = self.tok = None
        self.dtype = None
        self.eos: set = set()
        self.lbl: dict = {}

    # loading
    def load(self):
        cfg, spec = self.cfg, self.spec
        quant_kwargs(spec, None, cfg.model)          # refuses an unknown quantization before anything is loaded
        free_gpu()
        assert torch.cuda.is_available(), "Turn on a GPU"
        used = torch.cuda.memory_allocated() / 2**30
        assert used < 0.5, f"{used:.1f} GiB is still allocated by an earlier run. Restart the kernel and run again."
        cc = torch.cuda.get_device_capability(0)[0]
        self.dtype = choose_dtype(cfg.dtype, cc, spec["fp16_ok"])
        print(f"dtype {self.dtype} (config {cfg.dtype!r}, compute capability {cc}.x, attention {cfg.attn})")
        if self.dtype == torch.bfloat16 and cc < 8:
            print("bf16 is emulated on this GPU, so expect it to be slow; the smoke test prints an estimate.")
        if self.dtype == torch.float16 and not spec["fp16_ok"]:
            print("WARNING: fp16 was forced for a model that overflows in fp16. Expect NaN logits.")
        tok_kw = {"token": hf_token()} if hf_token() else {}
        from transformers import AutoProcessor
        if spec["kind"] == "qwen":
            from transformers import Qwen2_5_VLForConditionalGeneration as M
            self.proc = AutoProcessor.from_pretrained(spec["hf"], min_pixels=16 * 28 * 28,
                                                      max_pixels=cfg.max_visual_tokens * 28 * 28, **tok_kw)
        else:
            from transformers import AutoModelForImageTextToText as M
            self.proc = AutoProcessor.from_pretrained(spec["hf"], **tok_kw)
        q_kw = quant_kwargs(spec, self.dtype, cfg.model)  # {} for every non-quantized model, so their load is unchanged
        try:
            self.model = M.from_pretrained(spec["hf"], dtype=self.dtype, device_map={"": 0}, attn_implementation=cfg.attn,
                                           **q_kw, **tok_kw)
        except TypeError:   # older transformers call it torch_dtype
            self.model = M.from_pretrained(spec["hf"], torch_dtype=self.dtype, device_map={"": 0}, attn_implementation=cfg.attn,
                                           **q_kw, **tok_kw)
        self.model.eval()
        self.tok = self.proc.tokenizer
        self.eos = set()
        for t in ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>"]:
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and self.tok.convert_ids_to_tokens(i) == t: self.eos.add(i)
        if self.tok.eos_token_id is not None: self.eos.add(self.tok.eos_token_id)
        print(f"{spec['hf']} loaded in {self.dtype}{' with NF4 4-bit weights' if q_kw else ''} | GPU memory {torch.cuda.memory_allocated()/2**30:.2f} GiB | EOS ids {sorted(self.eos)}")
        self.lbl = self._label_ids(["yes", "no", "A", "B", "C", "D", "E", "F"])
        print("answer-token ids:", {k: v[:3] for k, v in self.lbl.items()})
        assert all(self.lbl.values()), "an answer label has no token id; tokenizer behaves unexpectedly"
        return self

    def _label_ids(self, labels):
        out = {}
        for lab in labels:
            ids = set()
            for v in {lab, lab.capitalize(), lab.upper(), lab.lower()}:
                for s in (v, " " + v):
                    e = self.tok.encode(s, add_special_tokens=False)
                    if e and self.tok.decode([e[0]]).strip().lower() == lab.lower(): ids.add(e[0])
            out[lab] = sorted(ids)
        return out

    # inputs
    def load_img(self, it):
        return Image.open(self.img_paths[it["image_key"]]).convert("RGB")

    def prep(self, messages, img):
        text = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[text], images=[img], return_tensors="pt", add_special_tokens=False,
                        **self.spec.get("call_kw", {})).to(self.model.device)
        if "pixel_values" in enc: enc["pixel_values"] = enc["pixel_values"].to(self.dtype)
        return enc

    @staticmethod
    def user_msg(it):
        return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": make_prompt(it)}]}

    def _decode(self, gen_ids):
        n = next((k for k, t in enumerate(gen_ids) if t in self.eos), len(gen_ids))
        return self.tok.decode(gen_ids[:n], skip_special_tokens=True), n

    # instruments
    @torch.no_grad()
    def greedy_item(self, it):
        enc = self.prep([self.user_msg(it)], self.load_img(it)); L = enc["input_ids"].shape[1]
        out = self.model.generate(**enc, max_new_tokens=self.cfg.max_new_tokens, output_logits=True,
                                  return_dict_in_generate=True, **GEN_GREEDY)
        gen = out.sequences[0, L:].tolist()
        text, n = self._decode(gen)
        lp0 = torch.log_softmax(out.logits[0][0].float(), -1)
        labels = ["yes", "no"] if it["question_type"] == "binary" else sorted(it["options"])
        mass = {l: float(lp0[self.lbl[l]].exp().sum()) for l in labels}
        vm = sum(mass.values()); pc = max(mass, key=mass.get)
        if it["question_type"] == "binary":
            pred, pred_mhe = parse_binary(text), parse_binary_medheval(text)
        else:
            pred, pred_mhe = parse_mc(text, it["options"]), parse_mc_medheval(text, it["options"])
        return {"uid": it["uid"], "text": text, "pred": pred, "pred_mhe": pred_mhe, "pred_c": pc,
                "conf_first": float(lp0[gen[0]].exp()) if n > 0 else float("nan"),
                "conf_norm": mass[pc] / vm if vm > 0 else float("nan"), "valid_mass": vm, "n_tokens": n}

    @torch.no_grad()
    def cons_item(self, it, greedy):
        cfg = self.cfg
        enc = self.prep([self.user_msg(it)], self.load_img(it)); L = enc["input_ids"].shape[1]
        base_seed = cfg.seed * 1_000_003 + int(hashlib.md5(it["uid"].encode()).hexdigest()[:8], 16) % 1_000_003
        preds = []
        for i in range(cfg.n_samples):      # one sample per call keeps peak memory at the single-sequence level
            torch.manual_seed(base_seed + i)    # a fresh seed per sample; reusing one seed would repeat the same sample
            out = self.model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0,
                                      repetition_penalty=1.0, num_return_sequences=1, return_dict_in_generate=True)
            preds.append(parse_answer(it, self._decode(out.sequences[0, L:].tolist())[0]))
        gp = greedy[it["uid"]]["pred"]
        counts = collections.Counter(p for p in preds if p is not None)
        return {"uid": it["uid"], "samples": preds,
                "conf_cons": float(np.mean([p == gp for p in preds])) if gp is not None else float("nan"),
                "modal_frac": (max(counts.values()) / len(preds)) if counts else float("nan")}

    @torch.no_grad()
    def verb_item(self, it, greedy):
        msgs = [self.user_msg(it),
                {"role": "assistant", "content": [{"type": "text", "text": greedy[it["uid"]]["text"] or "unknown"}]},
                {"role": "user", "content": [{"type": "text", "text": VERB_PROMPT}]}]
        enc = self.prep(msgs, self.load_img(it)); L = enc["input_ids"].shape[1]
        out = self.model.generate(**enc, max_new_tokens=6, return_dict_in_generate=True, **GEN_GREEDY)
        t, _ = self._decode(out.sequences[0, L:].tolist())
        return {"uid": it["uid"], "verb_text": t, "conf_verb": parse_conf(t)}

    # diagnostics
    def locate_nonfinite(self, it, max_show=4):
        """One forward pass with hooks; the first modules, in execution order, whose output is NaN/inf or beyond fp16 range."""
        hits, hooks = [], []
        def mk(name):
            def hook(mod, args, out):
                o = out[0] if isinstance(out, (tuple, list)) else out
                if torch.is_tensor(o) and o.is_floating_point() and len(hits) < max_show:
                    o = o.detach().float()
                    if not torch.isfinite(o).all(): hits.append((name, "non-finite"))
                    elif o.abs().max() > 65504: hits.append((name, f"max |x| {o.abs().max():.3g} (beyond fp16 range)"))
            return hook
        for name, m in self.model.named_modules():
            if type(m).__name__.endswith(("DecoderLayer", "EncoderLayer", "MultiModalProjector")) or name.endswith("lm_head"):
                hooks.append(m.register_forward_hook(mk(name)))
        try:
            with torch.no_grad(): self.model(**self.prep([self.user_msg(it)], self.load_img(it)))
        finally:
            for h in hooks: h.remove()
        return hits

    def smoke_test(self, items, n_c1k):
        """24 evenly spaced items. Raises SmokeTestFailed on NaN logits or unreadable answers."""
        cfg = self.cfg
        t0 = time.time()
        step = max(1, len(items) // cfg.smoke_n)
        probe = [self.greedy_item(items[i]) for i in range(0, len(items), step)][:cfg.smoke_n]
        s_item = (time.time() - t0) / len(probe)    # includes warm-up, so a slight over-estimate
        # s/item ratios measured on the Qwen E0 run: consistency (5 samples) about 3.7x greedy, verbalised about 1.2x greedy
        est_h = s_item * (len(items) + (3.7 * n_c1k if cfg.run_consistency else 0) + (1.2 * n_c1k if cfg.run_verbalised else 0)) / 3600
        print(f"smoke test took {time.time()-t0:.0f}s ({s_item:.2f} s/item) -> full run about {est_h:.1f} h")
        if est_h > 8:
            print("WARNING: that is a long run. The passes resume from their JSONL files, "
                  "so you can stop and continue at any point.")
        gold = {it["uid"]: it["gold"] for it in items}
        # gate on the rule the report uses, an answer the parser can read. Label mass is a weaker, separate signal:
        # a model that answers "Not clearly." puts almost no mass on yes/no but is still answering.
        fmt = np.mean([p["pred"] is not None for p in probe])
        mass_ok = np.mean([p["valid_mass"] > 0.5 for p in probe])
        nan = any(math.isnan(p["conf_first"]) for p in probe)
        acc = np.mean([p["pred"] == gold[p["uid"]] for p in probe])
        emptied = np.mean([p["n_tokens"] == 0 for p in probe])
        badlogits = any(math.isnan(p["valid_mass"]) for p in probe)
        for p in probe[:4]: print(repr(p["text"]), p["pred"], round(p["conf_first"], 3), round(p["valid_mass"], 3))
        print(f"smoke: readable answers {fmt:.2f} | label mass {mass_ok:.2f} | nan {nan} | acc {acc:.2f} | empty answers {emptied:.2f} | NaN logits {badlogits}")
        unreadable = [p for p in probe if p["pred"] is None]
        if unreadable: print("unreadable:", [(p["text"][:18], p["uid"]) for p in unreadable[:6]])
        if badlogits:
            try: where = self.locate_nonfinite(items[0])
            except Exception as e: where = [("locate_nonfinite failed", repr(e)[:150])]
            print("first non-finite activations:", where or "none found in a plain forward pass")
            if self.dtype == torch.float16:
                why = ("NaN logits in fp16. Gemma-3 and MedGemma overflow in fp16. Use --set dtype=auto or dtype=bf16 "
                       "(emulated and slow on a T4/P100) or a bf16 GPU such as an L4 or A100.")
            else:
                why = (f"NaN logits even in {self.dtype}. Try --set attn=eager. If it persists, read the module list above: "
                       "the first entry is where the values blow up. Check the transformers version too (Gemma-3 needs >= 4.50).")
        elif emptied == 1.0:
            why = ("the model returned end-of-text as its very first token on every item, so the prompt or chat template is "
                   "wrong for this model rather than the dtype.")
        else:
            why = "look at the probe lines above before running the full battery."
        if not (fmt >= 0.8 and not nan):
            raise SmokeTestFailed("Smoke test failed. " + why)
        return {"s_item": s_item, "est_hours": est_h, "readable": float(fmt), "acc": float(acc)}
