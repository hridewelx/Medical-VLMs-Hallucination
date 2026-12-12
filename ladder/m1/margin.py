"""Margin maths and answer-row detection. Pure tensor functions: no model, no tokenizer, no I/O.

Imports:     torch, numpy.  An AnswerSpace (classes.py) is passed in by the caller.
Imported by: hook.py (training loss), t3.py (exact cap statistics).

    m    = logsumexp(z[gold class]) - max over competing classes of logsumexp(z[class])      (raw logits z)
    loss = CE + weight * sum_over_answer_rows max(0, m_student - m_base)^2 / n_supervised_tokens

n_supervised_tokens is the denominator of the HF cross-entropy and of the anchor's KL (batchmean), so `weight` is the
same per-token weight as in train_distill.py. The log-softmax normaliser cancels in m, so raw logits are enough.

For a binary row the evaluation's confidence is conf_norm = mass[pred] / (mass[yes] + mass[no]) with mass[label] the summed
probability of every id in the label's class (e0_medvlm/e0/model.py, greedy_item). So class_margin IS logit(conf_norm) on a
correctly predicted binary row. That is the scale cw@0.8 is measured on.

Two options, both off by default (the default is the arm that has been run so far, class level / per supervised token):

    norm="row"     loss = CE + weight * mean_over_answer_rows max(0, m_student - m_base)^2
    level="token"  m = z[gold token] - max over the ids of the competing classes of z[id]          (token_margin)

level="token" is casing-SENSITIVE, and that is a property, not a detail. A class bundles every casing of the answer, so the
only casing-insensitive token margin is class_margin. A casing-sensitive one scores one id, and it measures the model's
preference for that casing as much as its confidence. The training labels here write lower-case `yes`/`no` while the base
model writes `Yes`/`No` (the `text` column of the committed predictions), so a student trained on the labels raises
z[`yes`] by a casing shift the base never made. penalty_term therefore refuses a token-level row when the base puts less
than MIN_BASE_SHARE of its class mass on the id being scored. It also refuses MC letters, which it was never validated for.
"""
from __future__ import annotations

import numpy as np
import torch

IGNORE = -100
LEVELS = ("class", "token")
NORMS = ("token", "row")
TOKEN_LEVEL_LABELS = ("yes", "no")      # the only families level="token" is defined for
MIN_BASE_SHARE = 0.10                    # base mass on the scored id / base mass on its whole class, per answer row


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


def token_margin(z, space, label, gold_id, merge_ids=None):
    """log p(gold token) - max over the other valid answer tokens of log p(token), from one row of raw logits.

    The competing tokens are the ids of the classes that compete with `label` (yes vs no; one MC letter vs the other
    letters). The gold class's own other casings are never competitors. `merge_ids` are further ids whose PROBABILITY MASS
    is added to the gold id's: log(p_gold + p_merge) = logsumexp of the logits. Adding the logits instead of taking
    logsumexp would not be a probability and would depend on the log-softmax normaliser."""
    ids = [int(gold_id)] + [int(i) for i in (merge_ids or ())]
    gold = torch.logsumexp(z[torch.as_tensor(ids, dtype=torch.long, device=z.device)], dim=0)
    others = torch.cat([z[space.ids_tensor(l, z.device)] for l in space.others(label)])
    return gold - others.max()


def base_share(z, space, label, token_id):
    """Share of the class's probability mass that sits on one id: p(id) / sum of p over the class. Raw logits in."""
    return float(torch.exp(z[int(token_id)] - torch.logsumexp(z[space.ids_tensor(label, z.device)], dim=0)))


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


def penalty_term(student_logits, teacher_logits, labels, space, level="class", norm="token"):
    """-> (penalty tensor or None, info). Penalty = sum of row penalties / supervised tokens in the micro-batch
    (norm="token", the default) or / answer rows in the micro-batch (norm="row").
    info: n_sup, labels (one per answer row), skipped, pen_sum, gap_sum (raw, before weight and normalisation),
    base_gold_share (level="token" only: the base's class-mass share on each scored id)."""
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
            gold = int(labels[b, t + 1])        # the id the training label wrote; logits[b, t] produced labels[b, t + 1]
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
