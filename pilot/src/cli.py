import argparse, csv, math, os, random, time
import torch
import torch.nn.functional as F
from .common import (SEEDS, seed_everything, env_report, peak_gb, save_json, load_base, DEFAULT_MODEL, resolve_model,
                     load_vqarad, build_inputs, lm_lora_targets, pick_dtype)
from .metrics import first_word, summarize


def _load_base(a):
    """load_base for the model the command line (or ladder/train_wrap.py) names. The default model keeps the original
    one-argument call, so anything that replaces load_base with a one-argument function still works."""
    model = getattr(a, "model", DEFAULT_MODEL)
    return load_base(a.max_visual_tokens) if model == DEFAULT_MODEL else load_base(a.max_visual_tokens, model=model)


def wrap_lora(model, rank):
    from peft import LoraConfig, get_peft_model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, bias="none",
                     target_modules=lm_lora_targets(model), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[lora] trainable params: {trainable/1e6:.1f}M")
    return model


@torch.no_grad()
def cmd_eval(a):
    seed_everything(a.seed)
    model, proc, _ = _load_base(a)
    if a.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)     # unmerged: same path for R0 and fine-tuned
    model.eval()
    _, evalset = load_vqarad(1, a.n_eval, a.seed)
    tok = proc.tokenizer
    eos = set(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    yn_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes", "no", "No")]
    rows, t0 = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for i, ex in enumerate(evalset):
        enc = build_inputs(proc, ex["image"], ex["question"]).to(model.device)
        out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                             output_logits=True, return_dict_in_generate=True)
        gen = out.sequences[0, enc["input_ids"].shape[1]:].tolist()
        n_ans = next((k for k, t in enumerate(gen) if t in eos), len(gen))
        lps = [torch.log_softmax(out.logits[k][0].float(), -1) for k in range(max(n_ans, 1))]
        tok_lp = [lps[k][gen[k]].item() for k in range(n_ans)]
        text = tok.decode(gen[:n_ans], skip_special_tokens=True)
        pred, gold = first_word(text), str(ex["answer"]).strip().lower()
        rows.append({
            "i": i, "gold": gold, "text": text, "pred": pred, "correct": int(pred == gold),
            "conf_first": math.exp(tok_lp[0]) if tok_lp else float("nan"),
            "conf_seq": math.exp(sum(tok_lp)) if tok_lp else float("nan"),
            "mass_yesno_first": float(sum(lps[0].exp()[yn_ids]).item()),   # harness check: is the answer format being followed?
            "n_tokens": n_ans,
        })
    res = {"tag": a.tag, "adapter": a.adapter, "seed": a.seed, "model": resolve_model(getattr(a, "model", DEFAULT_MODEL))["hf"],
           "n": len(rows),
           "eval_seconds": round(time.time() - t0, 1), **peak_gb(),
           "format_ok_rate": float(sum(r["mass_yesno_first"] > 0.5 for r in rows) / len(rows)),
           "first_token": summarize(rows, "conf_first"), "sequence": summarize(rows, "conf_seq")}
    print(res)
    save_json(res, f"results/pilot/eval_{a.tag}.json")
    with open(f"results/pilot/eval_{a.tag}_preds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def make_scaler_ctx(dtype):
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))
    return scaler


def cmd_train(a):
    seed_everything(a.seed)
    model, proc, dtype = _load_base(a)
    model = wrap_lora(model, a.rank)
    train, _ = load_vqarad(a.n_train, 1, a.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 2))   # 2-step warmup, then constant
    scaler = make_scaler_ctx(dtype)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    micro, tokens, losses, times = 0, 0, [], []

    def opt_step():
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        opt.zero_grad(set_to_none=True)

    from tqdm.auto import tqdm
    # Optional per-epoch checkpoints (ladder T2). 1-based epoch numbers; empty unless a caller sets a.save_epochs, in which
    # case nothing below runs and the training run is exactly what it was before this option existed.
    save_epochs, saved = set(getattr(a, "save_epochs", None) or ()), []
    # Logging only (block K, 14 Dec 2026): the mean training loss of every epoch, so each checkpoint can be paired with
    # its own epoch's loss. Nothing here feeds back into training.
    epoch_losses = []
    for ep in range(a.epochs):
        order = list(range(len(train))); random.Random(a.seed + ep).shuffle(order)
        for idx in tqdm(order, desc=f"epoch {ep}", unit="ex"):
            ex = train[idx]
            batch = build_inputs(proc, ex["image"], ex["question"], ex["answer"]).to(model.device)
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch).loss / a.accum
            scaler.scale(loss).backward()
            micro += 1
            if micro % a.accum == 0:
                opt_step()
            torch.cuda.synchronize(); times.append(time.time() - t0)
            tokens += batch["input_ids"].numel(); losses.append(loss.item() * a.accum)
        epoch_losses.append(round(sum(losses[-len(train):]) / len(train), 4))
        print(f"[epoch {ep}] mean loss {sum(losses[-len(train):])/len(train):.4f}")
        if (ep + 1) in save_epochs and (ep + 1) < a.epochs:
            # Weights after the optimizer steps taken so far. Micro-batches still in the accumulation buffer
            # (micro % accum) are NOT applied here: they carry into the next epoch exactly as in an uninterrupted run.
            # The last epoch is not saved here; it is the final adapter below, which also includes the closing partial step.
            ck = f"runs/pilot_s{a.seed}/checkpoints/ep{ep + 1}/adapter"
            model.save_pretrained(ck)
            saved.append({"epoch": ep + 1, "epoch_loss": epoch_losses[-1], "micro_steps": micro, "optimizer_steps": micro // a.accum,
                          "pending_microbatches": micro % a.accum, "path": ck})
    if micro % a.accum != 0:
        opt_step()
    out_dir = f"runs/pilot_s{a.seed}"
    model.save_pretrained(f"{out_dir}/adapter")
    total = sum(times)
    model_key = getattr(a, "model", DEFAULT_MODEL)
    res = {"seed": a.seed, "n_train": a.n_train, "epochs": a.epochs, "accum": a.accum, "lr": a.lr, "rank": a.rank,
           "model": model_key, "max_visual_tokens": a.max_visual_tokens,
           # the pixel budget is only wired into the Qwen2.5-VL loader; other models use their registry call_kw instead
           "max_visual_tokens_applied": resolve_model(model_key)["kind"] == "qwen", "dtype": str(dtype), "micro_steps": micro,
           "sec_per_example": round(total / micro, 2), "examples_per_sec": round(micro / total, 3),
           "tokens_per_sec": round(tokens / total, 1), "mean_seq_len": round(tokens / micro, 1),
           "first_epoch_loss": round(sum(losses[:len(train)]) / len(train), 4),
           "last_epoch_loss": round(sum(losses[-len(train):]) / len(train), 4), "epoch_losses": epoch_losses, **peak_gb()}
    if saved:
        res["checkpoints"] = saved
    print(res)
    save_json(res, f"results/pilot/train_s{a.seed}.json")


def cmd_distill(a):
    """Base-anchored distillation memory test.
    adapter_off : teacher = the same model with the LoRA adapter disabled (no second copy in memory).
    second_copy : teacher = a separately loaded frozen base (what a naive implementation does)."""
    seed_everything(a.seed)
    model, proc, dtype = _load_base(a)
    teacher = None
    if a.mode == "second_copy":
        spec = resolve_model(getattr(a, "model", DEFAULT_MODEL))
        try:
            if spec["kind"] == "qwen":
                from transformers import Qwen2_5_VLForConditionalGeneration
                teacher = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    spec["hf"], torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0}).eval()
            else:
                from transformers import AutoModelForImageTextToText
                teacher = AutoModelForImageTextToText.from_pretrained(
                    spec["hf"], dtype=dtype, attn_implementation="sdpa", device_map={"": 0}).eval()
        except torch.cuda.OutOfMemoryError:
            save_json({"mode": a.mode, "result": "OOM while loading the second copy", **peak_gb()},
                      "results/pilot/distill_second_copy.json"); return
    model = wrap_lora(model, a.rank)
    train, _ = load_vqarad(a.steps, 1, a.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    scaler = make_scaler_ctx(dtype)
    model.train(); torch.cuda.reset_peak_memory_stats()
    status, times = "fits", []
    try:
        for i in range(a.steps):
            ex = train[i]
            b = build_inputs(proc, ex["image"], ex["question"], ex["answer"]).to(model.device)
            tb = {k: v for k, v in b.items() if k != "labels"}
            torch.cuda.synchronize(); t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                if teacher is None:
                    with model.disable_adapter():
                        t_logits = model(**tb).logits
                else:
                    t_logits = teacher(**tb).logits
            with torch.autocast("cuda", dtype=dtype):
                out = model(**b)
            m = b["labels"][:, 1:] != -100
            s = out.logits[:, :-1][m].float(); t = t_logits[:, :-1][m].float()
            kl = F.kl_div(F.log_softmax(s, -1), F.softmax(t, -1), reduction="batchmean")
            scaler.scale(out.loss + a.kl_weight * kl).backward()
            scaler.unscale_(opt); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t0)
    except torch.cuda.OutOfMemoryError:
        status = "OOM"
    res = {"mode": a.mode, "status": status, "steps_done": len(times),
           "sec_per_example": round(sum(times) / max(len(times), 1), 2), **peak_gb()}
    print(res); save_json(res, f"results/pilot/distill_{a.mode}.json")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    def common(sp):
        sp.add_argument("--seed", type=int, default=0, choices=SEEDS)
        sp.add_argument("--max_visual_tokens", type=int, default=256)
        sp.add_argument("--model", default=DEFAULT_MODEL, help="a key of e0_medvlm/e0/config.py MODEL_REGISTRY")
    sp = sub.add_parser("env"); sp.set_defaults(fn=lambda a: save_json(env_report(), "results/pilot/env.json") or print(env_report()))
    sp = sub.add_parser("eval"); common(sp)
    sp.add_argument("--adapter", default="none"); sp.add_argument("--tag", required=True)
    sp.add_argument("--n_eval", type=int, default=200); sp.add_argument("--max_new_tokens", type=int, default=8)
    sp.set_defaults(fn=cmd_eval)
    sp = sub.add_parser("train"); common(sp)
    sp.add_argument("--n_train", type=int, default=100); sp.add_argument("--epochs", type=int, default=2)
    sp.add_argument("--accum", type=int, default=16); sp.add_argument("--lr", type=float, default=1e-4)  # placeholder lr
    sp.add_argument("--rank", type=int, default=16)
    sp.add_argument("--save_epochs", type=lambda s: [int(x) for x in s.split(",") if x.strip()], default=None,
                    help="comma-separated 1-based epochs to checkpoint (before the last epoch); default: none")
    sp.set_defaults(fn=cmd_train)
    sp = sub.add_parser("distill"); common(sp)
    sp.add_argument("--mode", choices=["adapter_off", "second_copy"], required=True)
    sp.add_argument("--steps", type=int, default=8); sp.add_argument("--rank", type=int, default=16)
    sp.add_argument("--lr", type=float, default=1e-4); sp.add_argument("--kl_weight", type=float, default=1.0)
    sp.set_defaults(fn=cmd_distill)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
