"""Margin maths and answer-row detection. Pure tensor functions.

    m    = logsumexp(z[gold class]) - max over competing classes of logsumexp(z[class])
    loss = CE + weight * sum over answer rows of max(0, m_student - m_base)^2 / n_supervised_tokens

On a correct binary row m equals logit(conf_norm), the scale cw@0.8 is read on.
norm="row" divides by answer rows instead. level="token" scores one id; it is casing-sensitive, so penalty_term refuses it
when the base puts less than MIN_BASE_SHARE of its class mass on that id.
"""
from __future__ import annotations

import numpy as np
import torch

IGNORE = -100
LEVELS = ("class", "token")
NORMS = ("token", "row")
TOKEN_LEVEL_LABELS = ("yes", "no")  # families level="token" is defined for
MIN_BASE_SHARE = 0.10  # base mass on the scored id over its class


def margin_penalty(m_student, m_base):
    """max(0, m_student - m_base)^2, for floats, arrays and tensors."""
    d = m_student - m_base
    return d.clamp(min=0.0) ** 2 if hasattr(d, "clamp") else np.maximum(d, 0.0) ** 2


def class_margin(z, space, label):
    """Log-odds of the gold class against the best other class, from raw logits."""
    gold = torch.logsumexp(z[space.ids_tensor(label, z.device)], dim=0)
    others = [torch.logsumexp(z[space.ids_tensor(l, z.device)], dim=0) for l in space.others(label)]
    return gold - torch.stack(others).max()


def token_margin(z, space, label, gold_id, merge_ids=None):
    """log p(gold token) - max log p over the ids of the competing classes, from raw logits.

    The gold class's other casings do not compete. The probability mass of `merge_ids` is added to the gold id's."""
    ids = [int(gold_id)] + [int(i) for i in (merge_ids or ())]
    gold = torch.logsumexp(z[torch.as_tensor(ids, dtype=torch.long, device=z.device)], dim=0)
    others = torch.cat([z[space.ids_tensor(l, z.device)] for l in space.others(label)])
    return gold - others.max()


def base_share(z, space, label, token_id):
    """p(id) over the probability mass of its class."""
    return float(torch.exp(z[int(token_id)] - torch.logsumexp(z[space.ids_tensor(label, z.device)], dim=0)))


def find_answer_rows(labels, space):
    """-> (rows [(batch_idx, position, label)], skipped [(gold_id, reason)], n_supervised).

    logits[b, position] produced the first supervised token. A row counts only if its supervised span is exactly
    [answer token, end token] and the answer token is in a class."""
    lab = labels[:, 1:]
    rows, skipped = [], []
    for b in range(lab.shape[0]):
        idx = torch.nonzero(lab[b] != IGNORE).flatten().tolist()
        if not idx:
            continue
        gold = int(lab[b, idx[0]])
        if len(idx) != space.answer_len or (space.end_id is not None and int(lab[b, idx[-1]]) != space.end_id):
            skipped.append((gold, "not_single_token_answer"))
        elif space.label_of(gold) is None:
            skipped.append((gold, "not_in_class"))
        else:
            rows.append((b, idx[0], space.label_of(gold)))
    return rows, skipped, int((lab != IGNORE).sum())


def penalty_term(student_logits, teacher_logits, labels, space, level="class", norm="token"):
    """-> (penalty or None, info). Divided by supervised tokens (norm="token") or by answer rows (norm="row")."""
    assert level in LEVELS, f"level must be one of {LEVELS}, got {level!r}"
    assert norm in NORMS, f"norm must be one of {NORMS}, got {norm!r}"
    rows, skipped, n_sup = find_answer_rows(labels, space)
    pens, gaps, shares = [], [], []
    for b, t, label in rows:
        if level == "class":
            ms = class_margin(student_logits[b, t].float(), space, label)
            mt = class_margin(teacher_logits[b, t].float(), space, label)
        else:
            if label not in TOKEN_LEVEL_LABELS:
                raise ValueError(f"level='token' is defined for {TOKEN_LEVEL_LABELS} only, got an answer row labelled {label!r}. "
                                 "Use level='class', or draw yes/no items only.")
            gold = int(labels[b, t + 1])  # the id the label wrote
            zt = teacher_logits[b, t].float()
            share = base_share(zt, space, label, gold)
            if share < MIN_BASE_SHARE:
                raise ValueError(f"level='token': the base puts {share:.4f} of its {label!r} class mass on id {gold} "
                                 f"({space.text(gold)!r}), below {MIN_BASE_SHARE}. The base writes a different casing of this answer, so "
                                 "a token-level margin would measure the casing shift the training labels teach, not confidence. "
                                 "Use level='class' (the scale of conf_norm).")
            shares.append(share)
            ms = token_margin(student_logits[b, t].float(), space, label, gold)
            mt = token_margin(zt, space, label, gold)
        pens.append(margin_penalty(ms, mt))
        gaps.append((ms - mt).detach())
    info = {"n_sup": n_sup, "labels": [r[2] for r in rows], "skipped": skipped, "pen_sum": 0.0, "gap_sum": 0.0,
            "base_gold_share": shares}
    if not pens:
        return None, info
    total = torch.stack(pens).sum()
    info.update(pen_sum=float(total.detach()), gap_sum=float(torch.stack(gaps).sum()))
    return total / (n_sup if norm == "token" else len(pens)), info
