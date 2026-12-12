"""Margin maths and answer-row detection. Pure tensor functions: no model, no tokenizer, no I/O.

Imports:     torch, numpy.  An AnswerSpace (classes.py) is passed in by the caller.
Imported by: hook.py (training loss), t3.py (exact cap statistics).

    m    = logsumexp(z[gold class]) - max over competing classes of logsumexp(z[class])      (raw logits z)
    loss = CE + weight * sum_over_answer_rows max(0, m_student - m_base)^2 / n_supervised_tokens

n_supervised_tokens is the denominator of the HF cross-entropy and of the anchor's KL (batchmean), so `weight` is the
same per-token weight as in train_distill.py. The log-softmax normaliser cancels in m, so raw logits are enough.

Two options, both off by default (the default is the arm that has been run so far, class level / per supervised token):

    level="token"  m = z[gold token] - max over the ids of the competing classes of z[id]          (token_margin)
    norm="row"     loss = CE + weight * mean_over_answer_rows max(0, m_student - m_base)^2

level="token", norm="row" is the reading of the registered T4 arm in PREREG_ADDENDUM_2026-12.md
("m = log p(gold) - max_{other valid answer} log p(other)", "mean_over_answers"). The addendum does not define "valid answer"
or "answer row"; this code takes both from the evaluation's own definitions (classes.py, find_answer_rows).
"""
from __future__ import annotations

import sys

import numpy as np
import torch

IGNORE = -100
LEVELS = ("class", "token")
NORMS = ("token", "row")
stats_warned: dict = {}          # one warning per process for a guess this code cannot settle (see penalty_term)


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


def token_margin(z, space, label, gold_id):
    """log p(gold token) - max over the other valid answer tokens of log p(token), from one row of raw logits.

    The other valid answer tokens are the ids of the classes that compete with `label` (yes vs no; one MC letter vs the
    other letters), taken from the AnswerSpace. The gold class's own other casing variants are not in the set. Unlike
    class_margin, nothing is summed over variants: a student that moves mass from the gold token to a casing variant of
    it loses margin here and not in class_margin."""
    others = torch.cat([z[space.ids_tensor(l, z.device)] for l in space.others(label)])
    return z[int(gold_id)] - others.max()


KNOWN_CASE_VARIANTS = {"yes", "no"}     # one-case-per-class families: a casing slip is not a different answer


def canonical_labels(label, space):
    """Ids of `label` that carry its one written form, in preference order.

    Every class in classes.py bundles the casings together (yes: 'Yes','Yes','yes',' yes','YES',' YES'), so the id the
    training labels carry is whichever form the draw used. Scoring p(gold id) is therefore not scoring the answer. This
    returns the ids whose text is the family's canonical form, and for yes/no that canonical form MUST be lower-case:
    the battery never predicts 'Yes' (269,861 constrained predictions, all 'yes'/'no'/'A'-'D'). The first id is the one to
    score; the rest are its leading-space twins and are measured, not assumed, to be negligible before they are merged in.

    For an MC letter there is no such evidence, so this returns every casing of the letter and the caller reports that
    the choice is open rather than silently picking one."""
    decode = getattr(space, "decode", None)
    ids = list(space.classes.get(label, []))
    if decode is None:
        return ids
    def text(i):
        try:
            return decode(int(i)).strip()
        except Exception:                                    # noqa: BLE001
            return ""
    if label in KNOWN_CASE_VARIANTS:
        want = label.lower()
        exact = [i for i in ids if text(i) == want]
        return exact or [i for i in ids if text(i).lower() == want]
    return ids


def token_margin(z, space, label, gold_id, merge_ids=None):
    """log p(gold token) - max over the other valid answer tokens of log p(token), from one row of raw logits.

    `gold_id` is the canonical id (see canonical_labels); `merge_ids` are further ids of the same written answer whose
    mass is added to it before the comparison. The competing tokens are the ids of the classes that compete with `label`
    (yes vs no; one MC letter vs the other letters). The gold class's own casing variants are never competitors."""
    gold = z[int(gold_id)]
    for i in list(merge_ids or ()):
        gold = gold + z[int(i)]
    others = torch.cat([z[space.ids_tensor(l, z.device)] for l in space.others(label)])
    return gold - others.max()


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
    info: n_sup, labels (one per answer row), skipped, pen_sum, gap_sum (raw, before weight and normalisation)."""
    assert level in LEVELS, f"level must be one of {LEVELS}, got {level!r}"
    assert norm in NORMS, f"norm must be one of {NORMS}, got {norm!r}"
    rows, skipped, n_sup = find_answer_rows(labels, space)
    pens, gaps = [], []
    merged_labels = set()
    for b, t, label in rows:
        if level == "class":
            ms = class_margin(student_logits[b, t].float(), space, label)
            mt = class_margin(teacher_logits[b, t].float(), space, label)
        else:
            used = int(labels[b, t + 1])        # logits[b, t] produced labels[b, t + 1] (the shift in find_answer_rows)
            canon = canonical_labels(label, space)
            gold, merge = canon[0], [i for i in canon if i != canon[0]]
            if gold != used:
                merged_labels.add(label)        # the draw wrote a casing other than the canonical one; its mass is added
            ms = token_margin(student_logits[b, t].float(), space, label, gold, merge)
            mt = token_margin(teacher_logits[b, t].float(), space, label, gold, merge)
        pens.append(margin_penalty(ms, mt))
        gaps.append((ms - mt).detach())
    if level == "token":
        # Recorded, not guessed: which answer families have more than one written form, so a reader knows the gold token
        # was chosen by rule (canonical_gold_ids) and how much else could have been scored. MC letters stay open.
        multi = sorted({label for b, t, label in rows if len(space.classes.get(label, ())) > 1})
        if multi and not stats_warned.setdefault("multi", False):
            stats_warned["multi"] = True
            open_ = [l for l in multi if l not in KNOWN_CASE_VARIANTS]
            print(f"note: token-level margin scores the canonical id of {multi}"
                  + (f"; for {open_} every casing is still a candidate, so the choice is reported, not hidden" if open_ else ""),
                  file=sys.stderr)
    info = {"n_sup": n_sup, "labels": [r[2] for r in rows], "skipped": skipped, "pen_sum": 0.0, "gap_sum": 0.0,
            "merged_labels": sorted(merged_labels)}
    if not pens:
        return None, info
    total = torch.stack(pens).sum()
    info.update(pen_sum=float(total.detach()), gap_sum=float(torch.stack(gaps).sum()))
    return total / (n_sup if norm == "token" else len(pens)), info
