"""D1 smoke test: a few LoRA steps at batch 1 with gradient checkpointing, through the pilot's own wrap_lora. GPU.

  py smoke_lora_d1.py --model smolvlm2_2b [--steps 20] [--items 4] [--budget-gib 10.5]

What it checks: the model loads with E0's model-aware Runner loader (screen_d1.make_screen_runner), LoRA attaches to the
language tower only (the pilot's real wrap_lora / lm_lora_targets), a forward and backward pass runs at batch 1, peak
memory stays inside the budget, and the loss on a handful of cycled items goes down (memorization of those few items,
not evidence of learning).
What it does NOT check: the production training path. Batches come from build_batch below, not from the pilot's
build_inputs/_template_inputs, and the loop below is not cmd_train (no accumulation or GradScaler); unlike production it
also keeps the template's trailing newline in the supervised span. Production masking is unit-tested offline in
ladder/tests/test_d2_wiring.py, and the pilot's non-Qwen load_base still needs one GPU dry run (d2_kind, image-token
count) before D2 training. The adapter is never saved. The items are battery items; nothing is evaluated here.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import add_import_paths, setup  # noqa: E402
from screen_d1 import OUT_ROOT, SUBSET_SEED, make_screen_runner, pick_subset  # noqa: E402

# Module-name fragments of everything that is not the language tower. pilot/src/common.py's lm_lora_targets only
# excludes names containing "visual", which is Qwen's vision tower; SmolVLM2 and InternVL name theirs differently.
NON_LM_KEYS = ("vision", "visual", "image", "connector", "projector", "merger")


def is_non_lm(name):
    return any(k in name.lower() for k in NON_LM_KEYS)


def build_batch(runner, it):
    """Prompt plus gold answer through the model's own chat template; loss on the answer part only."""
    img = runner.load_img(it)
    user = runner.user_msg(it)
    answer = {"role": "assistant", "content": [{"type": "text", "text": str(it["gold"])}]}
    prompt_text = runner.proc.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    full_text = runner.proc.apply_chat_template([user, answer], tokenize=False, add_generation_prompt=False)
    assert full_text.startswith(prompt_text), ("chat template: the generation prompt is not a prefix of the prompt+answer text, "
                                               "so the labels cannot be masked this way; look at both strings")
    kw = runner.spec.get("call_kw", {})
    enc_p = runner.proc(text=[prompt_text], images=[img], return_tensors="pt", add_special_tokens=False, **kw)
    full = runner.proc(text=[full_text], images=[img], return_tensors="pt", add_special_tokens=False, **kw)
    labels = full["input_ids"].clone()
    labels[:, : enc_p["input_ids"].shape[1]] = -100
    full = full.to(runner.model.device)
    if "pixel_values" in full:
        full["pixel_values"] = full["pixel_values"].to(runner.dtype)
    batch = dict(full)
    batch["labels"] = labels.to(runner.model.device)
    return batch, int((labels != -100).sum())


def main():
    def extra(ap):
        ap.add_argument("--model", required=True, help="a key of e0.config.MODEL_REGISTRY")
        ap.add_argument("--steps", type=int, default=20)
        ap.add_argument("--items", type=int, default=4, help="distinct items cycled through the steps")
        ap.add_argument("--rank", type=int, default=16)
        ap.add_argument("--budget-gib", type=float, default=10.5, help="peak allocated GiB allowed (plan: 10.5 for up to 3B, 14.5 for 4B)")

    cfg, paths, args = setup("D1 LoRA smoke test", extra)
    add_import_paths(paths)
    import dataclasses
    import torch
    import eval_rung
    from e0.config import MODEL_REGISTRY
    assert args.model in MODEL_REGISTRY, f"unknown model {args.model!r}; known: {sorted(MODEL_REGISTRY)}"
    from src import cli as pilot_cli, common as pilot_common     # the pilot, imported from where it lives

    ecfg, items, subs, man, img_paths, partial = eval_rung.load_battery(cfg, paths)
    ecand = dataclasses.replace(ecfg, model=args.model).validate()
    pool = pick_subset(items, 200, SUBSET_SEED)[: args.items]

    result = dict(model=args.model, hf=MODEL_REGISTRY[args.model]["hf"], steps_requested=args.steps, items=args.items,
                  budget_gib=args.budget_gib, status="ok", stage="load")
    runner = make_screen_runner()(ecand, img_paths)
    losses, secs = [], []
    try:
        runner.load()
        result["after_load_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        result["stage"] = "wrap_lora"

        def lm_only_targets(model):
            names = pilot_common.lm_lora_targets(model)
            kept = [n for n in names if not is_non_lm(n)]
            assert kept, "no language-model LoRA targets left after excluding the vision-side modules"
            print(f"[lora] {len(kept)} language-model targets kept, {len(names) - len(kept)} vision-side modules excluded")
            print("[lora] first targets:", kept[:3], "| prefixes:", sorted({n.split('.layers.')[0] for n in kept})[:4])
            result["n_lora_targets"] = len(kept)
            return kept

        pilot_cli.lm_lora_targets = lm_only_targets          # wrap_lora looks this name up in its own module; no file is patched
        model = pilot_cli.wrap_lora(runner.model, args.rank)
        stray = [n for n, p in model.named_parameters() if p.requires_grad and is_non_lm(n)]
        result["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        result["trainable_outside_language_tower"] = len(stray)
        assert not stray, f"trainable parameters outside the language tower: {stray[:3]}"

        result["stage"] = "batches"
        batches = [build_batch(runner, it) for it in pool]
        result["supervised_tokens_per_item"] = [n for _, n in batches]

        result["stage"] = "train"
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        for step in range(args.steps):
            batch, _ = batches[step % len(batches)]
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=runner.dtype):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); secs.append(time.time() - t0)
            losses.append(float(loss))
            print(f"  step {step + 1}/{args.steps} loss {losses[-1]:.4f} {secs[-1]:.2f}s")
            if not (losses[-1] == losses[-1]) or abs(losses[-1]) == float("inf"):
                result["status"] = "non-finite loss"
                break
    except torch.cuda.OutOfMemoryError as e:
        result["status"] = f"OOM during {result['stage']}"
        print(result["status"], str(e)[:300])
    finally:
        result["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        result["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        result["gpu_total_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)

    if result["status"] == "ok" and len(losses) >= 10:
        k = min(5, len(losses) // 2)
        result["loss_first"], result["loss_last"] = round(statistics.mean(losses[:k]), 4), round(statistics.mean(losses[-k:]), 4)
        result["loss_decreased"] = result["loss_last"] < result["loss_first"]
        result["sec_per_step_median"] = round(statistics.median(secs), 2)
    result["gate_readout"] = dict(
        no_oom=result["status"] == "ok",
        peak_allocated_within_budget=result["peak_allocated_gib"] <= args.budget_gib,
        loss_decreased=result.get("loss_decreased"),
        lora_language_tower_only=result.get("trainable_outside_language_tower") == 0,
    )
    result["losses"] = [round(x, 4) for x in losses]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / f"smoke_{args.model}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print("PASTE:", json.dumps({k: v for k, v in result.items() if k != "losses"}))
    runner.unload()


if __name__ == "__main__":
    main()
