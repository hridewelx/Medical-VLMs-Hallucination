"""Tests for the pure helpers in screen_d1.py (no torch, no GPU, no battery files)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import screen_d1 as s  # noqa: E402


def make_items(n=60):
    items = []
    for i in range(n):
        if i % 3 == 0:
            items.append(dict(uid=f"u{i:03d}", question_type="mc", gold="B", options={"A": "x", "B": "y", "C": "z", "D": "w"}))
        else:
            items.append(dict(uid=f"u{i:03d}", question_type="binary", gold="no" if i % 2 else "yes"))
    return items


def test_subset_is_deterministic_and_order_independent():
    items = make_items()
    a = s.pick_subset(items, 20)
    b = s.pick_subset(list(reversed(items)), 20)
    assert [it["uid"] for it in a] == [it["uid"] for it in b]
    assert [it["uid"] for it in a] == sorted(it["uid"] for it in a)
    assert len({it["uid"] for it in a}) == 20


def test_uids_file_is_written_once_and_then_checked(tmp_path):
    sub = s.pick_subset(make_items(), 20)
    p, sha1 = s.save_or_check_uids(sub, 20, out_root=tmp_path)
    assert json.loads(p.read_text()) == [it["uid"] for it in sub]
    _, sha2 = s.save_or_check_uids(sub, 20, out_root=tmp_path)
    assert sha1 == sha2
    other = s.pick_subset(make_items(), 19)
    p19 = tmp_path / "uids_19_seed0.json"
    p19.write_text(json.dumps(["not", "the", "same"]))
    with pytest.raises(AssertionError):
        s.save_or_check_uids(other, 19, out_root=tmp_path)


def row(it, pred, pred_c, conf, text="x"):
    return dict(uid=it["uid"], pred=pred, pred_c=pred_c, conf_norm=conf, valid_mass=0.9, text=text)


def test_summarise_counts_unparseable_as_wrong_and_reports_both_conf_means():
    items = [dict(uid="a", question_type="binary", gold="no"), dict(uid="b", question_type="binary", gold="yes"),
             dict(uid="c", question_type="mc", gold="A", options={"A": "", "B": "", "C": "", "D": ""}),
             dict(uid="d", question_type="binary", gold="no")]
    rows = [row(items[0], "no", "no", 0.9), row(items[1], None, "yes", 0.99), row(items[2], "B", "A", 0.5), row(items[3], "no", "yes", float("nan"))]
    m = s.summarise(items, rows)
    assert m["n"] == 4 and m["parseable_rate"] == 0.75
    assert m["acc_strict"] == pytest.approx(0.5)                 # a and d right; b unparseable, c wrong
    assert m["acc_parse_only"] == pytest.approx(2 / 3)
    assert m["acc_constrained"] == pytest.approx(0.75)           # a, b and c: the constrained answer ignores parseability
    assert m["mean_constrained_conf"] == pytest.approx((0.9 + 0.5) / 2)   # parseable and finite: a, c  (d is NaN)
    assert m["mean_constrained_conf_all"] == pytest.approx((0.9 + 0.99 + 0.5) / 3)
    assert m["n_conf_not_finite"] == 1
    assert m["chance"] == pytest.approx((0.5 + 0.5 + 0.25 + 0.5) / 4)
    assert m["prior_baseline"] == pytest.approx((1 + 0 + 0.25 + 1) / 4)   # always-no on the three binary items, 1/4 on the mc item
    g = m["gate_readout"]
    assert g["parseable_ok"] is False and g["mean_conf_ok"] is True


def test_summarise_rejects_misaligned_rows():
    items = make_items(3)
    rows = [row(it, "no", "no", 0.7) for it in reversed(items)]
    with pytest.raises(AssertionError):
        s.summarise(items, rows)


def test_csv_rows_cover_the_declared_fields():
    items = make_items(3)
    out = list(s.csv_rows(items, [row(it, None, "no", 0.7, text="a\nb") for it in items]))
    assert set(out[0]) == set(s.CSV_FIELDS)
    assert out[0]["parseable"] == 0 and "\n" not in out[0]["text"]
