"""Synthetic checks of the OE scoring review: tags are removed from the errors as described, and coverage of the tags is enforced."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oe_scoring_review as V  # noqa: E402


def data():
    rows, marks = [], []
    for r in V.RUNS:
        for i in range(10):
            wrong = i < (1 if r == "R0" else 4 if r in V.C else 2)
            rows.append({"uid": f"s|{i}", "set": "s", "image_key": f"im{i}", "run": r, "conf_norm": 0.9, "correct_c": int(not wrong)})
            if wrong:
                marks.append({"uid": f"s|{i}", "run": r, "tag": ["wrong", "right", "debatable", "wrong"][i]})
    return pd.DataFrame(rows), pd.DataFrame(marks)


def test_readings():
    t = V.review(*data(), n_boot=50).set_index("reading")
    assert t.cw_R0.tolist() == pytest.approx([10, 10, 10]) and t.cw_CRT.tolist() == pytest.approx([40, 30, 20])
    assert t.mean_rise.tolist() == pytest.approx([30, 20, 10]) and (t.lo <= t.mean_rise).all() and (t.mean_rise <= t.hi).all()


def test_every_confident_error_needs_a_tag():
    d, m = data()
    with pytest.raises(AssertionError):
        V.review(d, m.iloc[1:], n_boot=10)
