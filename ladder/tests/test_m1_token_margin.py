"""CPU tests for the token-level margin and the per-row normaliser (ladder/m1/margin.py). Tensors only, no model.

The default call of penalty_term must stay what it was: class-level margin, penalty divided by supervised tokens."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m1.classes import AnswerSpace                                              # noqa: E402
from m1.margin import IGNORE, class_margin, penalty_term, token_margin          # noqa: E402

V, END = 40, 39
YES, NO = [10, 11], [20, 21]          # two casing variants per class; the gold tokens below are 10 (yes) and 20 (no)


def space():
    return AnswerSpace({"yes": YES, "no": NO}, [["yes", "no"]], end_id=END, answer_len=2)


def batch():
    """3 sequences, 4 positions. Rows 0 and 1 are answer rows (gold yes id 10, gold no id 20); row 2 is not (id 5 is in no class).
    The distribution that produced the first supervised token sits at position 1 (labels are shifted by one)."""
    labels = torch.tensor([[IGNORE, IGNORE, 10, END], [IGNORE, IGNORE, 20, END], [IGNORE, IGNORE, 5, END]])
    student, teacher = torch.zeros(3, 4, V), torch.zeros(3, 4, V)
    student[0, 1, 10], teacher[0, 1, 10] = 3.0, 1.0         # row 0: the student is 2 sharper than the teacher
    student[1, 1, 20], teacher[1, 1, 20] = 2.0, 2.0         # row 1: equal, no penalty
    return student, teacher, labels


def test_token_margin_is_gold_logit_minus_best_competing_token_and_ignores_gold_siblings():
    z = torch.zeros(V)
    z[10], z[11], z[20], z[21] = 3.0, 5.0, 1.0, 2.0
    assert float(token_margin(z, space(), "yes", 10)) == pytest.approx(3.0 - 2.0)
    z[11] = 100.0                                            # a casing variant of the gold class: not a competitor
    assert float(token_margin(z, space(), "yes", 10)) == pytest.approx(1.0)
    assert float(class_margin(z, space(), "yes")) > 90.0     # whereas the class margin does see it


def test_default_call_is_class_level_per_supervised_token():
    s, t, labels = batch()
    default, info = penalty_term(s, t, labels, space())
    explicit, _ = penalty_term(s, t, labels, space(), level="class", norm="token")
    assert float(default) == float(explicit)
    pens = [max(0.0, float(class_margin(s[b, 1], space(), l)) - float(class_margin(t[b, 1], space(), l))) ** 2
            for b, l in ((0, "yes"), (1, "no"))]
    assert float(default) == pytest.approx(sum(pens) / info["n_sup"])
    assert info["n_sup"] == 6 and info["labels"] == ["yes", "no"] and len(info["skipped"]) == 1


def test_token_level_matches_the_hand_computation():
    s, t, labels = batch()
    pen_token, info = penalty_term(s, t, labels, space(), level="token", norm="token")
    # row 0: (3 - 0) - (1 - 0) = 2 -> 4.0; row 1: no gap -> 0; 6 supervised tokens
    assert float(pen_token) == pytest.approx(4.0 / 6)
    assert info["pen_sum"] == pytest.approx(4.0) and info["gap_sum"] == pytest.approx(2.0)


def test_row_norm_divides_by_answer_rows_not_supervised_tokens():
    s, t, labels = batch()
    pen_row, _ = penalty_term(s, t, labels, space(), level="token", norm="row")
    assert float(pen_row) == pytest.approx(4.0 / 2)


def test_no_answer_rows_gives_no_penalty_for_either_option():
    s, t, labels = batch()
    labels[:2, 2] = 5                                        # no row has a gold answer token any more
    for level in ("class", "token"):
        for norm in ("token", "row"):
            pen, info = penalty_term(s, t, labels, space(), level=level, norm=norm)
            assert pen is None and info["labels"] == []


def test_bad_options_are_refused():
    s, t, labels = batch()
    with pytest.raises(AssertionError):
        penalty_term(s, t, labels, space(), level="sequence")
    with pytest.raises(AssertionError):
        penalty_term(s, t, labels, space(), norm="batch")
