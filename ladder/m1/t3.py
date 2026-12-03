"""Exact T3-0 statistics at the answer position (analysis only, never used in training).

Imports:     margin.find_answer_rows / class_margin, an AnswerSpace from classes.py.
Imported by: your T3-0 evaluation script.

Feed it logits from two eval-mode, no-grad passes over the TRAINING inputs with the training collate: adapter on
(student) and adapter off (teacher = base). The anchor's per-token minimiser is
    p*(y) = (1[y = gold] + lam * p_base(y)) / (1 + lam)
so the cap on the gold token is (1 + lam p_base(token)) / (1 + lam) and on the gold CLASS (all casing variants)
(1 + lam p_base(class)) / (1 + lam). P1 as pre-registered names the gold token; conf_norm reads the class.
"""
from __future__ import annotations

import torch

from .margin import class_margin, find_answer_rows


@torch.no_grad()
def answer_position_stats(student_logits, teacher_logits, labels, space, lam=1.0):
    """One dict per answer row (same row definition as the training loss)."""
    rows, _, _ = find_answer_rows(labels, space)
    out = []
    for b, t, label in rows:
        gold = int(labels[b, t + 1])
        gcls = space.classes[label]
        others = sorted({i for l in space.others(label) for i in space.classes[l]})
        zs, zt = student_logits[b, t].float(), teacher_logits[b, t].float()
        ps, pt = torch.softmax(zs, -1), torch.softmax(zt, -1)
        r = {"batch_idx": b, "label": label, "gold": gold,
             "p_tok_student": float(ps[gold]), "p_tok_base": float(pt[gold]),
             "p_cls_student": float(ps[gcls].sum()), "p_cls_base": float(pt[gcls].sum()),
             "p_oth_student": float(ps[others].sum()), "p_oth_base": float(pt[others].sum()),
             "margin_student": float(class_margin(zs, space, label)), "margin_base": float(class_margin(zt, space, label))}
        r["p_rest_student"] = 1.0 - r["p_cls_student"] - r["p_oth_student"]
        r["p_rest_base"] = 1.0 - r["p_cls_base"] - r["p_oth_base"]
        r["share_student"] = r["p_cls_student"] / (r["p_cls_student"] + r["p_oth_student"])
        r["share_base"] = r["p_cls_base"] / (r["p_cls_base"] + r["p_oth_base"])
        r["cap_tok"] = (1 + lam * r["p_tok_base"]) / (1 + lam)
        r["cap_cls"] = (1 + lam * r["p_cls_base"]) / (1 + lam)
        out.append(r)
    return out
