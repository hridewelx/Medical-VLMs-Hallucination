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


def test_the_hundred_cards(built):
    items, retest = built[0], built[1]
    s, alloc = G.pick_100(items, retest)
    m = s.merge(items, on="code", validate="one_to_one")
    assert len(m) == 100 and list(s.position) == list(range(1, 101))
    assert (m.groupby(["part", "stratum"]).size() == 25).all()
    assert set(retest.retest_of) <= set(s.code) and not set(G.SET_EXCLUDED) & set(s.code)
    assert sum(alloc["S"].values()) == sum(alloc["N"].values()) == 50
    for st in ("S", "N"):
        half = items[items.stratum == st].groupby(["subtype", "question_type"]).size() / 2
        got = m[m.stratum == st].groupby(["subtype", "question_type"]).size()
        assert (got.reindex(half.index, fill_value=0) - half).abs().max() <= 1
    assert G.pick_100(items, retest)[0].equals(s)
    if (G.OUT / "set_100.csv").exists():
        assert pd.read_csv(G.OUT / "set_100.csv").equals(s)


def test_packet_shows_the_hundred_and_stays_blind(built, monkeypatch):
    items, retest = built[0], built[1]
    monkeypatch.setattr(G, "image_b64", lambda path: "IMG")
    s = G.pick_100(items, retest)[0]
    page = G.packet_html(s.merge(items, on="code"), "A", parts=2)
    assert page.count('"code": "A-') == 100 and page.count(">Download my ratings</button>") == 1
    assert "100 cards" in page and "2 parts of 50" in page and "%" + "DATA%" not in page
    low = page.lower()
    assert not any(w in low for w in ("stratum", "conf_norm", "qwen", "fine-tun", "slake|", "vqa-rad|"))


def test_committed_key_matches(built):
    path = G.OUT / "key.csv"
    if not path.exists():
        pytest.skip("key not built")
    committed = pd.read_csv(path, keep_default_na=False).astype(str)
    assert committed.equals(built[2].astype(str).reset_index(drop=True))
