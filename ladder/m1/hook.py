"""Training-time wiring: wrap the PeftModel forward, count rows, patch the pilot's wrap_lora.

Imports:     margin.penalty_term, classes.build_answer_space.
Imported by: train_margin.py (install_margin only).

The teacher is the same network with the adapter disabled, recomputed every step like train_distill.py (measured 1.34x
train time). It runs in training mode, which equals eval mode when the base has no dropout. If base dropout is found
the teacher pass runs in eval mode instead, with every module's train/eval flag restored exactly afterwards.
"""
from __future__ import annotations

import sys
from collections import Counter
from contextlib import contextmanager

import torch

from .classes import build_answer_space
from .margin import penalty_term


def active_base_dropout(model):
    """Dropout that is live in the base path in training mode: nn.Dropout outside the LoRA branches and non-zero
    attention_dropout in the configs. Expected for Qwen2.5-VL: []. LoRA dropout is skipped when the adapter is disabled."""
    found = []
    for name, m in model.named_modules():
        if "lora_" not in name and isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.p > 0:
            found.append([name, float(m.p)])
    cfg = getattr(model, "config", None)
    for c in (cfg, getattr(cfg, "text_config", None), getattr(cfg, "vision_config", None)):
        if c is not None and getattr(c, "attention_dropout", 0):
            found.append(["config.attention_dropout", float(c.attention_dropout)])
    return found


@contextmanager
def teacher_mode(pm, eval_teacher):
    """Optionally switch the model to eval for the teacher pass, then restore every module's flag exactly."""
    if not eval_teacher:
        yield
        return
    flags = {m: m.training for m in pm.modules()}
    pm.eval()
    try:
        yield
    finally:
        for m, f in flags.items():
            m.training = f


def new_stats(space):
    return {"answer_rows": 0, "first_rows": 0, "rows": 0, "micro_steps": 0, "penalty_sum": 0.0, "gap_sum": 0.0,
            "by_label": Counter(), "skipped": Counter(), "skipped_tokens": Counter(),
            "labels": list(space.classes), "class_sizes": {k: len(v) for k, v in space.classes.items()},
            "teacher_dropout": []}


def record(stats, info, space):
    """Fold one micro-batch's penalty_term info into the running stats."""
    stats["micro_steps"] += 1
    stats["rows"] += info["n_sup"]
    stats["answer_rows"] += len(info["labels"])
    stats["first_rows"] += len(info["labels"]) + len(info["skipped"])
    stats["by_label"].update(info["labels"])
    for gold, reason in info["skipped"]:
        stats["skipped"][reason] += 1
        if reason == "not_in_class":
            stats["skipped_tokens"][space.text(gold)] += 1
    stats["penalty_sum"] += info["pen_sum"]
    stats["gap_sum"] += info["gap_sum"]


def make_forward(pm, fwd, weight, space, stats, eval_teacher=False, level="class", norm="token"):
    """Wrap a PeftModel forward: in training mode with labels, loss = CE + weight * penalty."""

    def forward(*args, **kw):
        out = fwd(*args, **kw)
        labels = kw.get("labels")
        if not pm.training or labels is None:
            return out
        teacher_kw = {k: v for k, v in kw.items() if k != "labels"}
        with torch.no_grad(), pm.disable_adapter(), teacher_mode(pm, eval_teacher):
            t_logits = fwd(*args, **teacher_kw).logits
        pen, info = penalty_term(out.logits, t_logits, labels, space, level=level, norm=norm)
        record(stats, info, space)
        if pen is not None:
            out.loss = out.loss + weight * pen
        return out

    return forward


def install_margin(pilot_dir, weight, tokenizer_name, mc_letters, level="class", norm="token"):
    """Patch the pilot's wrap_lora so the returned model adds the margin penalty while training. Returns the stats dict.
    level ("class" | "token") and norm ("token" | "row") select the margin and its normaliser; see margin.py."""
    from transformers import AutoTokenizer
    sys.path.insert(0, str(pilot_dir))
    from src import cli as pilot_cli
    assert hasattr(pilot_cli, "wrap_lora"), "the pilot has no wrap_lora to patch; read pilot/src/cli.py cmd_train"
    space = build_answer_space(AutoTokenizer.from_pretrained(tokenizer_name), mc_letters)
    print("answer classes (token ids): " + ", ".join(f"{k} {v}" for k, v in space.classes.items()))
    print(f"answer row = {space.answer_len} supervised tokens ending in id {space.end_id}, first token in a class")
    stats, original = new_stats(space), pilot_cli.wrap_lora

    def wrap(*a, **kw):
        pm = original(*a, **kw)
        stats["teacher_dropout"] = found = active_base_dropout(pm)
        if found:
            print(f"WARNING: dropout is live in the base path {found}; the teacher pass will run in eval mode.")
        pm.forward = make_forward(pm, pm.forward, weight, space, stats, eval_teacher=bool(found), level=level, norm=norm)
        return pm

    pilot_cli.wrap_lora = wrap
    return stats
