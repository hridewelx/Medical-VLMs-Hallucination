"""Tests for memorization_to_t3.py (standalone: no dependency on the m1 package). Run: py -m pytest analysis_code -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memorization_to_t3 as m2t


def mem_df():
    rows = []
    for split in ("train", "heldout"):
        for i in range(6):
            rows.append(dict(uid=f"{split}{i}", split=split, source="slake", qid=i, image_key=f"img{i % 3}",
                             image_path="x", question="q", gold="yes" if i % 2 else "no", yes=bool(i % 2),
                             answer_raw="Yes", text="Yes", pred="yes", pred_mhe="yes", pred_c="yes",
                             conf_first=.9, conf_norm=.8, valid_mass=.95, n_tokens=2,
                             correct_c=bool(i % 2), format_fail=False, model="R2RT"))
    rows.append(dict(rows[0], uid="train_open", gold="liver", correct_c=False))
    return pd.DataFrame(rows)


def test_convert_filters_split_binary_and_adds_columns():
    out = m2t.convert(mem_df(), "train")
    assert len(out) == 6 and set(out["split"]) == {"train"}
    assert (out["question_type"] == "binary").all() and (out["subtype"] == "closed_binary").all()
    assert set(m2t.REQUIRED) <= set(out.columns) and "valid_mass" in out.columns
    assert out["correct_c"].dtype.kind == "i"


def test_convert_keeps_existing_columns_and_errors_loudly():
    df = mem_df()
    df["question_type"], df["subtype"] = "binary", "keep_me"
    assert (m2t.convert(df, "train")["subtype"] == "keep_me").all()
    with pytest.raises(ValueError):
        m2t.convert(mem_df(), "nope")
    with pytest.raises(ValueError):
        m2t.convert(mem_df().drop(columns="split"), "train")
    bad = mem_df()
    bad["correct_c"] = bad["correct_c"].astype(object)
    bad.loc[0, "correct_c"] = "maybe"
    with pytest.raises(ValueError):
        m2t.convert(bad, "train")


def test_cli_roundtrip_and_screen(tmp_path, capsys):
    base, adp = mem_df(), mem_df()
    base["conf_norm"], adp["conf_norm"] = .6, .95
    base.to_csv(tmp_path / "b.csv", index=False)
    adp.to_csv(tmp_path / "a.csv", index=False)
    assert m2t.main([str(tmp_path / "a.csv"), str(tmp_path / "out.csv")]) == 0
    assert len(pd.read_csv(tmp_path / "out.csv")) == 6
    assert m2t.main(["--screen", str(tmp_path / "b.csv"), str(tmp_path / "a.csv"), "--boot", "50"]) == 0
    text = capsys.readouterr().out
    assert "adapter - cap" in text and "items scored: 6" in text


def test_gold_class_mass_two_class_rule():
    df = pd.DataFrame(dict(conf_norm=[.8, .8], valid_mass=[.9, .9], correct_c=[1, 0]))
    assert m2t.gold_class_mass(df).tolist() == pytest.approx([.72, .18])
