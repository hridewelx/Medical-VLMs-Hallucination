"""CPU checks for the G severity packet builder: counts, blinding, disjoint strata and a reproducible draw."""
import pandas as pd
import pytest

import g_severity_packet as G

pytestmark = pytest.mark.skipif(not (G.BASE_PRED.exists() and G.C_PRED.exists()), reason="battery predictions not on disk")


@pytest.fixture(scope="module")
def built():
    return G.build(pd.read_csv(G.BASE_PRED), pd.read_csv(G.C_PRED))


def test_counts_and_strata(built):
    items, retest, key, alloc = built
    assert len(items) == 200 and items.uid.is_unique
    assert (items.stratum == "S").sum() == 100 and (items.stratum == "N").sum() == 100
    assert sum(alloc["S"].values()) == 100 and sum(alloc["N"].values()) == 100
    assert len(retest) == 20 and set(retest.retest_of) <= set(items.code)
    assert (retest.stratum == "S").sum() == 10


def test_every_card_is_a_confident_error_of_its_stratum(built):
    items = built[0]
    base, c = pd.read_csv(G.BASE_PRED), pd.read_csv(G.C_PRED)
    wb, wc = set(G.confident_wrong(base).uid), set(G.confident_wrong(c).uid)
    s, n = items[items.stratum == "S"], items[items.stratum == "N"]
    assert s.uid.isin(wb).all()
    assert n.uid.isin(wc).all() and not n.uid.isin(wb).any()
    assert (items.correct_c == 0).all() and (items.conf_norm >= G.TAU).all()


def test_sheets_carry_no_model_or_stratum(built):
    items, retest = built[0], built[1]
    for sh in (G.sheet(items), G.sheet(retest)):
        assert not {"stratum", "uid", "pred_c", "conf_norm", "source"} & set(sh.columns)
        assert (sh.ai_answer != sh.reference_answer).all()


def test_draw_is_reproducible(built):
    again = G.build(pd.read_csv(G.BASE_PRED), pd.read_csv(G.C_PRED))
    assert built[2].reset_index(drop=True).equals(again[2].reset_index(drop=True))


def test_committed_key_matches(built):
    path = G.OUT / "key.csv"
    if not path.exists():
        pytest.skip("key not built")
    committed = pd.read_csv(path, keep_default_na=False).astype(str)
    assert committed.equals(built[2].astype(str).reset_index(drop=True))
