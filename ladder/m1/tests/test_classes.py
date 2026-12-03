import pytest

from m1 import classes as C
from m1.tests.fakes import LETTER_A, NO, YES, FakeTok, space


def repo_label_ids(tok, labels):
    """Verbatim copy of e0_medvlm/e0/model.py Runner._label_ids (self.tok -> tok)."""
    out = {}
    for lab in labels:
        ids = set()
        for v in {lab, lab.capitalize(), lab.upper(), lab.lower()}:
            for s in (v, " " + v):
                e = tok.encode(s, add_special_tokens=False)
                if e and tok.decode([e[0]]).strip().lower() == lab.lower(): ids.add(e[0])
        out[lab] = sorted(ids)
    return out


def test_classes_follow_the_evaluations_rule():
    labels = ["yes", "no", "A", "B", "C", "D"]
    ids = C.label_ids(FakeTok(), labels)
    assert ids == repo_label_ids(FakeTok(), labels)
    assert ids["yes"] == YES and ids["no"] == NO and ids["A"] == LETTER_A and 5 not in ids["yes"]


def test_build_answer_space_fails_loudly():
    class NoEnd(FakeTok):
        def convert_tokens_to_ids(self, t):
            return -1

    class NoYes(FakeTok):
        ENC = {k: v for k, v in FakeTok.ENC.items() if k.lower().strip() != "yes"}

    with pytest.raises(ValueError, match="cannot resolve"):
        C.build_answer_space(NoEnd())
    with pytest.raises(ValueError, match="no token id"):
        C.build_answer_space(NoYes())
    with pytest.raises(ValueError, match="belongs to both"):
        C.build_answer_space(FakeTok(), "Aa")          # labels "A" and "a" would share their token ids


def test_space_lookups():
    s = space()
    assert s.others("yes") == ["no"] and s.others("no") == ["yes"] and s.others("B") == ["A", "C", "D"]
    assert s.others("zzz") == []
    assert (s.label_of(7), s.label_of(16), s.label_of(50)) == ("yes", "no", None)
    assert s.end_id == 99 and s.answer_len == 2 and s.text(50) == "Lung"
    assert C.build_answer_space(FakeTok(), "").groups == [["yes", "no"]]
