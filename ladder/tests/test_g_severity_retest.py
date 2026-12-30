"""Repeat set of section 11 and the analysis of every rated card, on synthetic ratings."""
import pandas as pd
import pytest

import g_severity_analysis as A
import g_severity_packet as G
import g_severity_retest as R

pytestmark = pytest.mark.skipif(not (G.BASE_PRED.exists() and G.C_PRED.exists() and (G.OUT / R.LIST).exists()),
                                reason="battery predictions or repeat set not on disk")

RATED = [f"A-{i:03d}" for i in [*range(1, 54), *range(150, 201)]]


def rating(code):
    return str(int(code[2:]) % 3 + 1)


@pytest.fixture(scope="module")
def key():
    return pd.read_csv(G.OUT / "key.csv", dtype={"retest_of": str}, keep_default_na=False)


def first_file(key, cannot=()):
    codes = key.code[key.packet == "A"]
    return pd.DataFrame({"packet": "A", "rater": "", "code": codes,
                         "rating": ["X" if c in cannot else rating(c) if c in RATED else "" for c in codes],
                         "cannot_rate_reason": "", "comment": ""})


def test_draw_takes_ten_per_stratum_from_usable_cards(key):
    cannot = {"A-002", "A-009"}
    rows = R.draw(first_file(key, cannot), key)
    assert list(rows.columns) == list(key.columns) and list(rows.code) == [f"B-{i}" for i in range(21, 41)]
    assert rows.stratum.value_counts().to_dict() == {"S": 10, "N": 10} and rows.retest_of.is_unique
    assert set(rows.retest_of) <= set(RATED) - cannot - {"A-001"}
    registered = set(key.retest_of[key.packet == "B"]) & (set(RATED) - cannot)
    assert registered <= set(rows.retest_of)
    a = key.set_index("code")
    assert all(a.uid[r.retest_of] == r.uid for r in rows.itertuples())
    assert rows.equals(R.draw(first_file(key, cannot), key))


def test_all_rated_run_pairs_twenty_repeats(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    first_file(key).to_csv(ret / "ratings_A_DR.csv", index=False)
    repeat = pd.read_csv(G.OUT / R.LIST, dtype={"retest_of": str}, keep_default_na=False)
    assert set(repeat.retest_of) <= set(RATED)
    pd.DataFrame({"packet": "B", "rater": "DR", "code": repeat.code, "rating": [rating(c) for c in repeat.retest_of],
                  "cannot_rate_reason": "", "comment": ""}).to_csv(ret / "ratings_B_DR.csv", index=False)

    assert A.main(["--returned", str(ret), "--out", str(tmp_path / "out"), "--all-rated", "--allow-missing"]) == 0
    assert len(pd.read_csv(tmp_path / "out" / "severity_items.csv")) == len(RATED)
    rel = pd.read_csv(tmp_path / "out" / "reliability.csv")
    assert rel.n_pairs.tolist() == [20] and rel.kappa_qw.tolist() == [1.0]
