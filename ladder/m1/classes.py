"""Label classes for the answer position.

Imports:     torch only.
Imported by: margin.py and t3.py (they receive an AnswerSpace), hook.py (builds it), legacy tests.

A class is the set of token ids the evaluation sums into mass[label]. The rule is the one in
Runner._label_ids (e0_medvlm/e0/model.py). AnswerSpace bundles the classes with what an answer row looks like.
"""
from __future__ import annotations

import torch

END_TOKEN = "<|im_end|>"


def label_ids(tok, labels):
    """Ids whose first token, for a casing variant of the label with or without a leading space, decodes
    (stripped, lower-cased) to the label. Line-for-line the logic of Runner._label_ids."""
    out = {}
    for lab in labels:
        ids = set()
        for v in {lab, lab.capitalize(), lab.upper(), lab.lower()}:
            for s in (v, " " + v):
                e = tok.encode(s, add_special_tokens=False)
                if e and tok.decode([e[0]]).strip().lower() == lab.lower():
                    ids.add(e[0])
        out[lab] = sorted(ids)
    return out


class AnswerSpace:
    """classes {label: [token ids]}; groups of labels that compete; end-of-turn id; supervised length of an answer row."""

    def __init__(self, classes, groups, end_id=None, answer_len=2, decode=None):
        self.classes = {k: [int(i) for i in v] for k, v in classes.items()}
        self.groups = [list(g) for g in groups]
        self.end_id = None if end_id is None else int(end_id)
        self.answer_len = int(answer_len)
        self.decode = decode
        self._by_id, self._tensors = {}, {}
        for lab, ids in self.classes.items():
            for i in ids:
                if self._by_id.setdefault(i, lab) != lab:
                    raise ValueError(f"token id {i} belongs to both {self._by_id[i]!r} and {lab!r}")

    def label_of(self, token_id):
        return self._by_id.get(int(token_id))

    def others(self, label):
        """Labels that compete with `label` (yes vs no; one MC letter vs the other letters)."""
        for g in self.groups:
            if label in g:
                return [l for l in g if l != label]
        return []

    def ids_tensor(self, label, device):
        key = (label, str(device))
        if key not in self._tensors:
            self._tensors[key] = torch.as_tensor(self.classes[label], dtype=torch.long, device=device)
        return self._tensors[key]

    def text(self, token_id):
        return self.decode(int(token_id)) if self.decode is not None else str(int(token_id))


def build_answer_space(tok, mc_letters="ABCD", end_token=END_TOKEN):
    """Classes for yes/no (+ MC letters) from a tokenizer. Fails loudly on an empty class or an unknown end token."""
    classes = label_ids(tok, ["yes", "no", *list(mc_letters)])
    empty = [l for l, ids in classes.items() if not ids]
    if empty:
        raise ValueError(f"labels with no token id: {empty}; the tokenizer behaves unexpectedly")
    end_id = tok.convert_tokens_to_ids(end_token)
    if not (isinstance(end_id, int) and end_id >= 0 and tok.convert_ids_to_tokens(end_id) == end_token):
        raise ValueError(f"cannot resolve {end_token!r} to a token id (got {end_id!r})")
    groups = [["yes", "no"]] + ([list(mc_letters)] if mc_letters else [])
    return AnswerSpace(classes, groups, end_id=end_id, answer_len=2, decode=lambda i: tok.decode([i]))
