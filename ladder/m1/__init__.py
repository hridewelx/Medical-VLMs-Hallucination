"""M1 (T4) margin-penalty package. See README.md in this folder for the map and the contracts.

    classes.py  label classes + AnswerSpace          (tokenizer in, ids out)
    margin.py   margin maths, answer rows, penalty    (tensors in, tensors out)
    hook.py     forward hook, stats, install_margin   (training wiring)
    report.py   train.json block, sanity checks       (no torch)
    t3.py       exact cap statistics at the answer position (analysis)
    weight.py   matched lambda                        (analysis, numpy)
    legacy.py   old names, unused
"""
from .classes import AnswerSpace, build_answer_space, label_ids
from .hook import active_base_dropout, install_margin, make_forward, new_stats
from .margin import class_margin, find_answer_rows, margin_penalty, penalty_term
from .report import margin_block, suspect_skips
