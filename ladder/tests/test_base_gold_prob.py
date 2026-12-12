"""Offline CPU tests for ladder/base_gold_prob.py and the --base-only mode of analysis_code/t3_cap_check.py. No GPU, no network.

The gate that matters: the base pass must measure the SAME items the arm trained on. rung_rows() rebuilds the draw with
pool_lib.select_rung (n, seed, ratio only), and the tests check it against the committed R2 train.json and the D2 LSA config.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

import base_gold_prob as bgp
from config import LadderConfig, LPaths

LADDER = Path(__file__).resolve().parents[1]
COMMITTED = LADDER / "outputs" / "ladder" / "qwen25vl_3b"


def _cfg(name):
    return LadderConfig(**json.load(open(LADDER / "configs" / name))).validate()


def test_rung_rows_reproduce_the_committed_r2_draw():
    cfg = _cfg("ladder_all.json")
    rows, rep = bgp.rung_rows(cfg, LPaths(cfg), "R2")
    committed = json.load(open(COMMITTED / "R2" / "train.json"))
    assert len(rows) == 500
    assert bgp.PL.composition(rows) == committed["composition"]
    assert [r["pool_id"] for r in rows[:3]] == committed["first_ids"]
    assert rep["pool_sha256"] == committed["pool_sha256"]


def test_d2_lsa_draw_is_the_same_500_items_as_r2():
    """Selection depends on n, seed and ratio, not on the model or the rung name, so InternVL's LSA arm trains on R2's draw."""
    cfg = _cfg("d2_internvl35_lsa.json")
    rows, _ = bgp.rung_rows(cfg, LPaths(cfg), "LSA")
    committed = json.load(open(COMMITTED / "R2" / "train.json"))
    assert len(rows) == 500 and bgp.PL.composition(rows).get("SLAKE") == 50
    assert [r["pool_id"] for r in rows[:3]] == committed["first_ids"]
    kept, dropped = bgp.binary_rows(rows)
    assert kept and all(r["gold"] in ("yes", "no") for r in kept) and len(kept) + len(dropped) == 500


def test_binary_rows_keeps_only_yes_no_and_normalises_gold():
    rows = [{"pool_id": "A|1", "answer": "Yes"}, {"pool_id": "B|2", "answer": " no "}, {"pool_id": "C|3", "answer": "liver"}]
    kept, dropped = bgp.binary_rows(rows)
    assert [r["pool_id"] for r in kept] == ["A|1", "B|2"] and [r["gold"] for r in kept] == ["yes", "no"]
    assert [r["pool_id"] for r in dropped] == ["C|3"]


def _pred_row(uid, gold, pred_c, conf_norm, valid_mass, split="train", qtype="binary"):
    return {"uid": uid, "source": "SLAKE", "qid": uid.split("|")[-1], "split": split, "gold": gold, "question_type": qtype,
            "subtype": "closed_binary", "text": pred_c, "pred": pred_c, "pred_mhe": pred_c, "pred_c": pred_c,
            "conf_first": conf_norm, "conf_norm": conf_norm, "valid_mass": valid_mass, "n_tokens": 1,
            "correct_c": int(pred_c == gold), "format_fail": 0, "model": "base"}


def test_written_schema_loads_through_t3_cap_check(tmp_path):
    csv = tmp_path / "predictions_base_train.csv"
    pd.DataFrame([_pred_row("A|1", "yes", "yes", 0.8, 0.9),
                  _pred_row("B|2", "no", "yes", 0.6, 1.0),
                  _pred_row("C|3", "liver", "liver", 0.7, 0.8)]).to_csv(csv, index=False)
    d = bgp.t3.load_train_predictions(csv, "train")
    assert list(d["uid"]) == ["A|1", "B|2"], "non-binary rows must be dropped by the loader"


def test_base_only_prints_p_bar_and_cap(monkeypatch, capsys, tmp_path):
    csv = tmp_path / "base.csv"
    pd.DataFrame([_pred_row("A|1", "yes", "yes", 0.8, 0.9),          # correct: 0.8 * 0.9 = 0.72
                  _pred_row("B|2", "no", "yes", 0.6, 1.0)]).to_csv(csv, index=False)   # wrong: (1 - 0.6) * 1.0 = 0.40
    monkeypatch.setattr(sys, "argv", ["t3_cap_check.py", "--base-only", "--base", str(csv), "--lam", "1.0"])
    bgp.t3.main()
    out = capsys.readouterr().out
    assert "P_BAR=0.560000" in out, out                      # mean of 0.72 and 0.40
    assert "0.7800" in out, out                              # (1 + 0.56) / 2


def test_three_file_path_is_unchanged(monkeypatch, capsys, tmp_path):
    paths = {}
    for tag, conf in (("base", 0.8), ("plain", 0.9), ("anchored", 0.78)):
        p = tmp_path / f"{tag}.csv"
        pd.DataFrame([_pred_row("A|1", "yes", "yes", conf, 0.9), _pred_row("B|2", "no", "no", conf, 0.9)]).to_csv(p, index=False)
        paths[tag] = str(p)
    monkeypatch.setattr(sys, "argv", ["t3_cap_check.py", "--base", paths["base"], "--plain", paths["plain"],
                                      "--anchored", paths["anchored"], "--lam", "1.0"])
    bgp.t3.main()
    out = capsys.readouterr().out
    assert "binary training items in common: 2" in out and "cap binds" in out and "P_BAR=" in out


def test_missing_arguments_still_error(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["t3_cap_check.py", "--base", "does_not_matter.csv"])
    with pytest.raises(SystemExit) as e:
        bgp.t3.main()
    assert e.value.code == 2, "the three-file path must still refuse a missing --plain/--anchored"


REAL = COMMITTED / "memorization_R2" / "predictions_DIST500off_base.csv"


@pytest.mark.skipif(not REAL.exists(), reason="committed memorization predictions not present")
def test_base_only_on_a_committed_predictions_file(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["t3_cap_check.py", "--base-only", "--base", str(REAL), "--split", "train"])
    bgp.t3.main()
    p_bar = float(capsys.readouterr().out.strip().splitlines()[-1].split("=")[1])
    assert 0 < p_bar < 1
