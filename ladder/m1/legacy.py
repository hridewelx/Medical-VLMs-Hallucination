"""Names from the old train_margin.py. NOT used by the new code.

Kept only so old imports and old tests of these names keep working (train_margin.py re-exports them). The id-level,
five-string, single-token sets below do not match the evaluation's classes; classes.py replaces them.
"""
from __future__ import annotations


def other_answers(gold_id, yes_ids, no_ids, letter_ids):
    """Return the valid answer tokens that are not the gold answer, or None if gold is not a valid answer."""
    gold_id = int(gold_id)
    if gold_id in yes_ids:
        return sorted(int(i) for i in no_ids if i not in yes_ids)
    if gold_id in no_ids:
        return sorted(int(i) for i in yes_ids if i not in no_ids)
    if gold_id in letter_ids:
        return sorted(int(i) for i in letter_ids if i != gold_id)
    return None


def build_valid_sets(tokenizer, mc_letters):
    def single(strings):
        ids = set()
        for s in strings:
            t = tokenizer.encode(s, add_special_tokens=False)
            if len(t) == 1:
                ids.add(int(t[0]))
        return ids

    yes = single(["Yes", "yes", " Yes", " yes", "YES"])
    no = single(["No", "no", " No", " no", "NO"])
    letters = single(list(mc_letters))
    return yes, no, letters
