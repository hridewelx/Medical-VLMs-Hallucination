"""Old names from the first train_margin.py, kept only for old imports."""
from __future__ import annotations


def other_answers(gold_id, yes_ids, no_ids, letter_ids):
    """Valid answer tokens that are not gold, or None if gold is not a valid answer."""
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
