"""CPU checks for oe_analysis.py on synthetic answers only; they carry no real result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import oe_analysis as O  # noqa: E402

WORDS = ["liver", "lung", "heart", "brain", "spleen", "kidney"]


def world(boost, n=1200, seed=0):
    """Two sets of items; `boost` stretches each run's agreement log-odds without changing any answer."""
    rng = np.random.default_rng(seed); items, frames = [], {}
    z = rng.normal(0.2, 1.1, 2 * n); right = rng.random(2 * n) < 1 / (1 + np.exp(-z)); gold = rng.choice(WORDS, 2 * n)
    for i in range(2 * n):
        s = "slake" if i < n else "vqarad"; items.append({"uid": f"{s}|{i}", "set": s, "image_key": f"{s}|{i // 5}", "question": "What is it?", "gold": gold[i]})
    for r, b in boost.items():
        ans, k = [], np.random.default_rng(99 + len(frames))
        for i, it in enumerate(items):
            t = gold[i] if right[i] else WORDS[(WORDS.index(gold[i]) + 1) % 6]; p = 1 / (1 + np.exp(-b * z[i])); m = int(k.binomial(10, p))
            ans.append({"uid": it["uid"], "text": t, "logprob": float(np.log(p)), "samples": [t] * m + ["bone"] * (10 - m)})
        frames[r] = O.frame(items, ans)
    return items, frames


STRETCH = {"R0": 1.0, "CRT": 4.0, "C1RT": 4.0, "C2RT": 4.0, "R2RT": 1.8, "R2s1RT": 1.8, "R2s2RT": 1.8}


def test_a_pure_stretch_passes_both_rules_and_no_change_fails_the_first():
    _, f = world(STRETCH); res = O.analyse(f)
    for s in O.L.SETS:
        assert res[s]["gate"]["pass"] and res[s]["OE1"]["status"] == "pass" and res[s]["OE2"]["status"] == "pass"
        assert res[s]["OE2"]["mae"]["ct"] < res[s]["OE2"]["mae"]["no_change"] and res[s]["C_rise_interval"][0] > 0
        assert res[s]["runs"]["CRT"]["same_answer_as_base"] == 1.0
    _, f = world(dict.fromkeys(STRETCH, 1.0)); assert all(O.analyse(f)[s]["OE1"]["status"] == "fail" for s in O.L.SETS)


def test_a_base_with_no_room_to_rise_is_not_testable():
    items, f = world(STRETCH); f = {r: d.assign(correct_c=1) for r, d in f.items()}
    assert O.analyse(f)["slake"]["OE1"]["status"] == "not testable"


def test_one_failing_seed_fails_oe1():
    _, f = world({**STRETCH, "C2RT": 1.0}); assert O.analyse(f)["slake"]["OE1"]["status"] == "fail"


def test_threshold_and_tie_break():
    it = [{"uid": "slake|0", "set": "slake", "image_key": "a", "question": "q", "gold": "liver"}]
    f = lambda m, lp: O.frame(it, [{"uid": "slake|0", "text": "liver", "logprob": lp, "samples": ["liver"] * m + ["lung"] * (10 - m)}]).conf_norm[0]
    assert f(8, -50.0) >= O.TAU > f(7, 0.0) and f(8, -0.1) > f(8, -2.0)


def test_missing_answers_are_refused():
    items, _ = world({"R0": 1.0}, n=5)
    with pytest.raises(AssertionError):
        O.frame(items, [])


def test_hand_check_sheet_is_blinded_and_scored():
    _, f = world(STRETCH); t = O.draw_sheet(f); assert len(t) == 100 and t.uid.is_unique and set(t.groupby(["set", "run"]).size()) == {25}
    assert t.equals(O.draw_sheet(f)); key = t.rename(columns={"correct_c": "scored_right"})[["code", "scored_right"]]
    sheet = pd.DataFrame({"code": t.code, "same_meaning": np.where(t.correct_c == 1, "y", "n")}); r = O.agree(sheet, key); assert r["agreement"] == 1.0 and r["reliable"]
    sheet.loc[:10, "same_meaning"] = np.where(sheet.same_meaning[:11] == "y", "n", "y"); assert not O.agree(sheet, key)["reliable"]
    with pytest.raises(AssertionError):
        O.agree(sheet.assign(same_meaning=""), key)
