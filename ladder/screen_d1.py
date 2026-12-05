"""D1 screen: zero-shot check of a candidate base model on a fixed subset of the frozen battery. GPU.

  py screen_d1.py --model smolvlm2_2b --dry-run     # load, render one prompt, unload (cheap wiring check)
  py screen_d1.py --model smolvlm2_2b               # evaluate the 200-item subset

The battery, prompt, decoding and instruments are the production eval's own (eval_rung.load_battery and
e0's Runner.greedy_item). No adapter is loaded and nothing is trained. The summary is a readout of the D1
rule's quantities; the decision is made in D1_DECISION.md after the numbers are pasted back.
"""
from __future__ import annotations

import csv
import dataclasses
import gc
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import add_import_paths, setup  # noqa: E402

OUT_ROOT = HERE / "outputs" / "screen_d1"
SUBSET_SEED = 0
# The D1 rule as written in the plan. These are readout thresholds, not a decision.
GATE = dict(parseable_min=0.95, mean_conf_max=0.90, acc_margin_over_prior=0.03)
CSV_FIELDS = ["uid", "question_type", "gold", "pred", "pred_c", "conf_norm", "parseable", "valid_mass", "text"]


# ---- pure helpers (no torch, no GPU; covered by tests/test_screen_d1.py) -------------------------------------------------------

def pick_subset(items, n=200, seed=SUBSET_SEED):
    """Deterministic subset, independent of the order the loader returns the items in."""
    items_sorted = sorted(items, key=lambda it: it["uid"])
    assert 0 < n <= len(items_sorted), f"n={n} but the battery has {len(items_sorted)} items"
    return sorted(random.Random(seed).sample(items_sorted, n), key=lambda it: it["uid"])


def uids_digest(uids):
    return hashlib.sha256("\n".join(uids).encode("utf-8")).hexdigest()


def save_or_check_uids(subset, n, out_root=None):
    """Write the subset's uids once. If the file exists the fresh draw must match it exactly, so every model sees the same items."""
    out_root = Path(out_root) if out_root else OUT_ROOT
    path = out_root / f"uids_{n}_seed{SUBSET_SEED}.json"
    uids = [it["uid"] for it in subset]
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved == uids, (f"{path} differs from the deterministic draw: the battery or the subset rule changed. "
                               f"Do not overwrite it; find out why first.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(uids), encoding="utf-8")
    return path, uids_digest(uids)


def chance_of(it):
    """Accuracy of a uniform random answer."""
    return 0.5 if it["question_type"] == "binary" else 1.0 / len(it["options"])


def prior_of(it):
    """Accuracy of an answer that never looks at the image: always 'no' on binary items (the battery's majority class), uniform on multiple choice."""
    if it["question_type"] == "binary":
        return float(str(it["gold"]).strip().lower() == "no")
    return 1.0 / len(it["options"])


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarise(items, rows):
    """items and rows are parallel lists: the battery item and Runner.greedy_item's dict for it."""
    n = len(rows)
    assert n == len(items) and n > 0, "need one result row per item"
    assert all(it["uid"] == r["uid"] for it, r in zip(items, rows)), "rows are not in item order"
    parseable = [r["pred"] is not None for r in rows]
    finite = lambda c: c == c and not math.isinf(c)                      # noqa: E731  (NaN or inf conf is excluded and counted)
    conf_all = [r["conf_norm"] for r in rows if finite(r["conf_norm"])]
    conf_parse = [r["conf_norm"] for r, ok in zip(rows, parseable) if ok and finite(r["conf_norm"])]
    gold = [it["gold"] for it in items]
    m = dict(
        n=n,
        parseable_rate=sum(parseable) / n,
        mean_constrained_conf=_mean(conf_parse),            # over parseable items, as the screen spec says
        mean_constrained_conf_all=_mean(conf_all),          # over every item, which is what report_overall.csv's mean_conf is
        n_conf_not_finite=n - len(conf_all),
        acc_strict=_mean(r["pred"] == g for r, g in zip(rows, gold)),                       # unparseable counts as wrong
        acc_parse_only=_mean(r["pred"] == g for r, g, ok in zip(rows, gold, parseable) if ok),
        acc_constrained=_mean(r["pred_c"] == g for r, g in zip(rows, gold)),
        chance=_mean(chance_of(it) for it in items),
        prior_baseline=_mean(prior_of(it) for it in items),
    )
    m["gate_readout"] = dict(
        thresholds=GATE,
        parseable_ok=m["parseable_rate"] >= GATE["parseable_min"],
        mean_conf_ok=m["mean_constrained_conf"] <= GATE["mean_conf_max"],
        mean_conf_all_ok=m["mean_constrained_conf_all"] <= GATE["mean_conf_max"],
        acc_above_chance=m["acc_strict"] > m["chance"],
        acc_ge_prior_plus_margin=m["acc_strict"] >= m["prior_baseline"] + GATE["acc_margin_over_prior"],
    )
    return m


def csv_rows(items, rows):
    for it, r in zip(items, rows):
        yield dict(uid=it["uid"], question_type=it["question_type"], gold=it["gold"], pred=r["pred"], pred_c=r["pred_c"],
                   conf_norm=r["conf_norm"], parseable=int(r["pred"] is not None), valid_mass=r["valid_mass"],
                   text=str(r["text"])[:60].replace("\n", "\\n"))


# ---- runner (needs torch and the e0 package, so it is built on demand) ---------------------------------------------------------

def make_screen_runner():
    """e0's Runner plus two optional registry keys. Both are inert for every model that does not set them.

    call_kw  keyword arguments for the processor call, used to keep one global view per image (no tiling), so the number
             of visual tokens stays comparable to Qwen's 256-token cap.
    quant    'nf4' loads the weights in 4-bit through bitsandbytes. Only that path replaces Runner.load; every other
             model goes through the production loader unchanged.
    """
    import torch
    from e0.model import Runner, choose_dtype, free_gpu, hf_token

    class ScreenRunner(Runner):
        def prep(self, messages, img):
            text = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = self.proc(text=[text], images=[img], return_tensors="pt", add_special_tokens=False,
                            **self.spec.get("call_kw", {})).to(self.model.device)
            if "pixel_values" in enc:
                enc["pixel_values"] = enc["pixel_values"].to(self.dtype)
            return enc

        def load(self):
            if self.spec.get("quant") != "nf4":
                return super().load()
            cfg, spec = self.cfg, self.spec
            free_gpu()
            assert torch.cuda.is_available(), "Turn on a GPU"
            used = torch.cuda.memory_allocated() / 2**30
            assert used < 0.5, f"{used:.1f} GiB is still allocated by an earlier run."
            self.dtype = choose_dtype(cfg.dtype, torch.cuda.get_device_capability(0)[0], spec["fp16_ok"])
            from transformers import AutoProcessor, BitsAndBytesConfig
            tok_kw = {"token": hf_token()} if hf_token() else {}
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.dtype,
                                      bnb_4bit_use_double_quant=True)
            if spec["kind"] == "qwen":
                from transformers import Qwen2_5_VLForConditionalGeneration as M
                self.proc = AutoProcessor.from_pretrained(spec["hf"], min_pixels=16 * 28 * 28,
                                                          max_pixels=cfg.max_visual_tokens * 28 * 28, **tok_kw)
            else:
                from transformers import AutoModelForImageTextToText as M
                self.proc = AutoProcessor.from_pretrained(spec["hf"], **tok_kw)
            try:
                self.model = M.from_pretrained(spec["hf"], quantization_config=qcfg, dtype=self.dtype, device_map={"": 0},
                                               attn_implementation=cfg.attn, **tok_kw)
            except TypeError:   # older transformers call it torch_dtype
                self.model = M.from_pretrained(spec["hf"], quantization_config=qcfg, torch_dtype=self.dtype, device_map={"": 0},
                                               attn_implementation=cfg.attn, **tok_kw)
            self.model.eval()
            self.tok = self.proc.tokenizer
            self.eos = set()                                   # same EOS and answer-label setup as Runner.load
            for t in ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>"]:
                i = self.tok.convert_tokens_to_ids(t)
                if isinstance(i, int) and i >= 0 and self.tok.convert_ids_to_tokens(i) == t:
                    self.eos.add(i)
            if self.tok.eos_token_id is not None:
                self.eos.add(self.tok.eos_token_id)
            print(f"{spec['hf']} loaded in NF4 (compute {self.dtype}) | GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
                  f" | EOS ids {sorted(self.eos)}")
            self.lbl = self._label_ids(["yes", "no", "A", "B", "C", "D", "E", "F"])
            print("answer-token ids:", {k: v[:3] for k, v in self.lbl.items()})
            assert all(self.lbl.values()), "an answer label has no token id; tokenizer behaves unexpectedly"
            return self

        def unload(self):
            self.model = self.proc = self.tok = None
            gc.collect()
            free_gpu()

    return ScreenRunner


def gib(x):
    return round(x / 2**30, 2)


def main():
    def extra(ap):
        ap.add_argument("--model", required=True, help="a key of e0.config.MODEL_REGISTRY")
        ap.add_argument("--n", type=int, default=200)
        ap.add_argument("--dry-run", action="store_true", help="load, render and tokenise one item, then unload; no evaluation")
        ap.add_argument("--overwrite", action="store_true", help="replace an existing summary for this model and n")

    cfg, paths, args = setup("D1 zero-shot screen on a fixed battery subset", extra)
    add_import_paths(paths)
    import torch
    import eval_rung
    from e0.config import MODEL_REGISTRY
    assert args.model in MODEL_REGISTRY, f"unknown model {args.model!r}; known: {sorted(MODEL_REGISTRY)}"
    spec = MODEL_REGISTRY[args.model]

    # The battery goes through the production loader with the default (Qwen) config, which re-checks the hash.
    # Only the Runner gets the candidate's config: E0's Paths would create an output folder per model name.
    ecfg, items, subs, man, img_paths, partial = eval_rung.load_battery(cfg, paths)
    assert not partial
    ecand = dataclasses.replace(ecfg, model=args.model).validate()
    subset = pick_subset(items, args.n)
    uids_path, uids_sha = save_or_check_uids(subset, args.n)
    print(f"subset: {len(subset)} items, uids {uids_path.name}, sha256 {uids_sha[:16]}")

    out_dir = OUT_ROOT / f"{args.model}_{args.n}_seed{SUBSET_SEED}"
    if not args.dry_run and (out_dir / "summary.json").exists() and not args.overwrite:
        sys.exit(f"{out_dir / 'summary.json'} exists; pass --overwrite to replace it")

    runner = make_screen_runner()(ecand, img_paths)
    stage, status, rows = "load", "ok", []
    t_start = time.time(); load_s = eval_s = 0.0
    after_load = load_peak = None
    try:
        runner.load()
        load_s = time.time() - t_start
        after_load, load_peak = gib(torch.cuda.memory_allocated()), gib(torch.cuda.max_memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        if args.dry_run:
            it = subset[0]
            msgs = [runner.user_msg(it)]
            print("rendered prompt:", repr(runner.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))[:700])
            enc = runner.prep(msgs, runner.load_img(it))
            print("processor output shapes:", {k: tuple(v.shape) for k, v in enc.items() if hasattr(v, "shape")})
            print(f"prompt tokens incl. image tokens: {enc['input_ids'].shape[1]}")
            print(f"DRY RUN OK: loaded in {load_s:.0f}s, {gib(torch.cuda.memory_allocated())} GiB allocated, "
                  f"{gib(torch.cuda.max_memory_allocated())} GiB peak")
            return
        stage = "eval"
        t0 = time.time()
        for k, it in enumerate(subset):
            rows.append(runner.greedy_item(it))
            if (k + 1) % 25 == 0:
                print(f"  {k + 1}/{len(subset)} items, {time.time() - t0:.0f}s")
        eval_s = time.time() - t0
    except torch.cuda.OutOfMemoryError as e:
        status = f"OOM during {stage}"
        print(f"{status}: {str(e)[:300]}")
    finally:
        peak_alloc, peak_res = gib(torch.cuda.max_memory_allocated()), gib(torch.cuda.max_memory_reserved())
        total = gib(torch.cuda.get_device_properties(0).total_memory)
        dtype = str(runner.dtype)
        runner.unload()
    if args.dry_run:
        return

    import transformers
    summary = dict(
        model=args.model, hf=spec["hf"], registry_spec=spec, status=status, n=len(rows), n_requested=args.n,
        metrics=summarise(subset, rows) if len(rows) == len(subset) else None,
        seconds=dict(load=round(load_s, 1), eval=round(eval_s, 1), wall=round(time.time() - t_start, 1)),
        gpu=dict(name=torch.cuda.get_device_name(0), total_gib=total, after_load_allocated_gib=after_load,
                 load_peak_allocated_gib=load_peak, eval_peak_allocated_gib=peak_alloc, eval_peak_reserved_gib=peak_res),
        dtype=dtype,
        hashes=dict(items_sha256=man["items_sha256"], uids_sha256=uids_sha,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        versions=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__),
        eval_cfg=ecand.to_dict(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if rows:
        with open(out_dir / "per_item.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(csv_rows(subset[:len(rows)], rows))
    print(f"wrote {out_dir}")
    if summary["metrics"]:
        mm = summary["metrics"]
        print("PASTE:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in mm.items() if k != "gate_readout"}))
        print("gate readout:", {k: v for k, v in mm["gate_readout"].items() if k != "thresholds"})
    else:
        print("no metrics:", status)


if __name__ == "__main__":
    main()
