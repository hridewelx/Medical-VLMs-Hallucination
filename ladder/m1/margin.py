"""Margin maths and answer-row detection. Pure tensor functions: no model, no tokenizer, no I/O.

Imports:     torch, numpy.  An AnswerSpace (classes.py) is passed in by the caller.
Imported by: hook.py (training loss), t3.py (exact cap statistics).

    m    = logsumexp(z[gold class]) - max over competing classes of logsumexp(z[class])      (raw logits z)
    loss = CE + weight * sum_over_answer_rows max(0, m_student - m_base)^2 / n_supervised_tokens

n_supervised_tokens is the denominator of the HF cross-entropy and of the anchor's KL (batchmean), so `weight` is the
same per-token weight as in train_distill.py. The log-softmax normaliser cancels in m, so raw logits are enough.
"""
from __future__ import annotations

import numpy as np
import torch

IGNORE = -100


def margin_penalty(m_student, m_base):
    """One-sided squared hinge: 0 when the student is no sharper than the base, else (m_s - m_b)^2.
    Works on Python floats, numpy scalars/arrays and torch tensors."""
    d = m_student - m_base
    return d.clamp(min=0.0) ** 2 if hasattr(d, "clamp") else np.maximum(d, 0.0) ** 2


def class_margin(z, space, label):
    """Log-odds of the gold class against the best other class, from one row of raw logits."""
    gold = torch.logsumexp(z[space.ids_tensor(label, z.device)], dim=0)
    others = [torch.logsumexp(z[space.ids_tensor(l, z.device)], dim=0) for l in space.others(label)]
    return gold - torch.stack(others).max()


def find_answer_rows(labels, space):
    """-> (rows [(batch_idx, position, label)], skipped [(gold_id, reason)], n_supervised).

    position is in shifted coordinates: logits[b, position] is the distribution that produced the first supervised
    token. A row counts only if its supervised span is exactly [answer token, <|im_end|>] and the answer token is in a
    class. reason is "not_single_token_answer" or "not_in_class"."""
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


def penalty_term(student_logits, teacher_logits, labels, space):
    """-> (penalty tensor or None, info). Penalty = sum of row penalties / supervised tokens in the micro-batch.
    info: n_sup, labels (one per answer row), skipped, pen_sum, gap_sum (raw, before weight and normalisation)."""
    rows, skipped, n_sup = find_answer_rows(labels, space)
    pens, gaps = [], []
    for b, t, label in rows:
        ms = class_margin(student_logits[b, t].float(), space, label)
        mt = class_margin(teacher_logits[b, t].float(), space, label)
        pens.append(margin_penalty(ms, mt))
        gaps.append((ms - mt).detach())
    info = {"n_sup": n_sup, "labels": [r[2] for r in rows], "skipped": skipped, "pen_sum": 0.0, "gap_sum": 0.0}
    if not pens:
        return None, info
    total = torch.stack(pens).sum()
    info.update(pen_sum=float(total.detach()), gap_sum=float(torch.stack(gaps).sum()))
    return total / n_sup, info
