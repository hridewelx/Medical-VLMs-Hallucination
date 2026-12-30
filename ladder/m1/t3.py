"""T3-0 statistics at the answer position, from adapter-on and adapter-off passes over the training inputs. Analysis only.

The anchor's cap is (1 + lam p_base) / (1 + lam), on the gold token or on its class. P1 names the token; conf_norm reads
the class.
"""
from __future__ import annotations

import torch

from .margin import class_margin, find_answer_rows


@torch.no_grad()
def answer_position_stats(student_logits, teacher_logits, labels, space, lam=1.0):
    """One dict per answer row (rows as in the training loss)."""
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
