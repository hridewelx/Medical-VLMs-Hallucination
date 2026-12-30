"""M1 margin penalty; see README.md."""
from .classes import AnswerSpace, build_answer_space, label_ids
from .hook import active_base_dropout, install_margin, make_forward, new_stats
from .margin import class_margin, find_answer_rows, margin_penalty, penalty_term
from .report import margin_block, suspect_skips
