"""CPU checks for the G severity analysis, on synthetic ratings only (no clinician data is used or needed)."""
import json

import numpy as np
import pandas as pd
import pytest

import g_severity_analysis as A
import g_severity_packet as G

pytestmark = pytest.mark.skipif(not (G.BASE_PRED.exists() and G.C_PRED.exists() and (G.OUT / "key.csv").exists()),
                                reason="battery predictions or key not on disk")


@pytest.fixture(scope="module")
def key():
    return A.shown_cards(pd.read_csv(G.OUT / "key.csv", dtype={"retest_of": str}, keep_default_na=False))


def write_html_export(folder, key, packet, rater, rating_of):
    """The HTML packet's download format; rating_of(row) -> '1' | '2' | '3' | 'X' | ''."""
    k = key[key.packet == packet]
    df = pd.DataFrame({"packet": packet, "rater": rater, "code": k.code,
                       "rating": [rating_of(r) for r in k.itertuples()],
                       "cannot_rate_reason": "", "comment": ""})
    df.loc[df.rating == "X", "cannot_rate_reason"] = "reference answer looks wrong"
    df.to_csv(folder / f"ratings_{packet}_{rater}.csv", index=False)


def write_sheet(folder, key, packet, rater, rating_of):
    """The spreadsheet format (sheet_A.csv / sheet_B.csv filled in)."""
    sheet = pd.read_csv(G.OUT / f"sheet_{packet}.csv", dtype=str, keep_default_na=False)
    by_code = key.set_index("code")
    sheet = sheet[sheet.code.isin(by_code.index)].copy()
    sheet["rating_1_2_3"] = [rating_of(by_code.loc[c]) for c in sheet.code]
    sheet.to_csv(folder / f"ratings_{packet}_{rater}.csv", index=False)


def run(folder, out):
    assert A.main(["--returned", str(folder), "--out", str(out)]) == 0
    return json.loads((out / "severity_summary.json").read_text(encoding="utf-8"))


def by_stratum(s_val, n_val):
    return lambda r: s_val if r.stratum == "S" else n_val


def test_extreme_split_gives_exact_numbers(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    write_html_export(ret, key, "A", "AA", by_stratum("1", "3"))
    sev = run(ret, tmp_path / "out")["severity"]
    assert sev["harmful_diff_N_minus_S"]["point"] == 1.0
    assert sev["harmful_diff_N_minus_S"]["ci95"] == [1.0, 1.0]
    assert sev["rating3_diff_N_minus_S"]["point"] == 1.0
    assert sev["harmful_per_1000_base"]["point"] == 0.0
    # C: (135 x 0 + 607 x 1) / 3,471 x 1,000
    assert sev["harmful_per_1000_C"]["point"] == pytest.approx(607 / 3471 * 1000)
    assert sev["n_rated_S"] == sev["n_rated_N"] == 50 and 45 <= sev["n_S_shared_with_C"] <= 50


def test_sheet_format_and_html_format_agree(tmp_path, key):
    rng = np.random.default_rng(5)
    fixed = {c: str(v) for c, v in zip(key.code, rng.integers(1, 4, len(key)))}
    rate = lambda r: fixed[r.code if hasattr(r, "code") else r.name]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    write_html_export(a, key, "A", "AA", rate)
    write_sheet(b, key, "A", "AA", rate)
    assert run(a, tmp_path / "oa")["severity"] == run(b, tmp_path / "ob")["severity"]


def test_cannot_rate_is_excluded_and_counted(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    x_codes = set(key[(key.packet == "A") & (key.stratum == "N")].code[:7])
    write_html_export(ret, key, "A", "AA", lambda r: "X" if r.code in x_codes else "2")
    summ = run(ret, tmp_path / "out")
    assert summ["severity"]["n_rated_N"] == 43 and summ["severity"]["n_rated_S"] == 50
    assert summ["reference_answer_looks_wrong_by_stratum"] == {"N": 7}


def test_two_raters_are_averaged(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    write_html_export(ret, key, "A", "AA", lambda r: "1")
    write_html_export(ret, key, "A", "BB", lambda r: "3")
    summ = run(ret, tmp_path / "out")
    items = pd.read_csv(tmp_path / "out" / "severity_items.csv")
    assert (items.rating == 2.0).all() and (items.n_rated == 2).all()
    assert summ["severity"]["rating3_diff_N_minus_S"]["point"] == 0.0
    rel = pd.read_csv(tmp_path / "out" / "reliability.csv")
    assert list(rel.kind) == ["inter (packet A)"] and rel.exact_agreement.iloc[0] == 0.0


def test_retest_kappa_is_one_when_ratings_repeat(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    rng = np.random.default_rng(1)
    a_codes = key[key.packet == "A"].code
    fixed = {c: str(v) for c, v in zip(a_codes, rng.integers(1, 4, len(a_codes)))}
    write_html_export(ret, key, "A", "AA", lambda r: fixed[r.code])
    write_html_export(ret, key, "B", "AA", lambda r: fixed[r.retest_of])
    run(ret, tmp_path / "out")
    rel = pd.read_csv(tmp_path / "out" / "reliability.csv")
    intra = rel[rel.kind.str.startswith("intra")].iloc[0]
    assert intra.n_pairs == 20 and intra.kappa_qw == pytest.approx(1.0) and not intra.weak
    assert intra.kappa_lo == pytest.approx(1.0) and intra.kappa_hi == pytest.approx(1.0)


def test_kappa_interval_covers_the_estimate_and_handles_no_pairs():
    rng = np.random.default_rng(4)
    x = rng.integers(1, 4, 20)
    y = np.where(rng.random(20) < 0.6, x, rng.integers(1, 4, 20))
    lo, hi = A.kappa_ci(x, y, n_boot=1000)
    assert lo < A.quadratic_kappa(x, y) < hi
    assert np.isnan(A.kappa_ci([], [])).all()


def test_cards_outside_the_hundred_are_rejected(tmp_path, key):
    full = pd.read_csv(G.OUT / "key.csv", dtype={"retest_of": str}, keep_default_na=False)
    ret = tmp_path / "returned"
    ret.mkdir()
    write_html_export(ret, full, "A", "AA", lambda r: "2")
    with pytest.raises(SystemExit, match="not in the key"):
        A.main(["--returned", str(ret), "--out", str(tmp_path / "out")])


def test_quadratic_kappa_matches_hand_value():
    # pairs (1,1) x2, (1,3), (3,3): observed weighted disagreement 0.25; marginals (0.75, 0.25) and (0.5, 0.5) give an
    # expected weighted disagreement of 0.375 + 0.125 = 0.5, so kappa = 1 - 0.25 / 0.5
    assert A.quadratic_kappa([1, 1, 1, 3], [1, 1, 3, 3]) == pytest.approx(0.5)


def test_quadratic_kappa_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    x, y = rng.integers(1, 4, 50), rng.integers(1, 4, 50)
    ref = metrics.cohen_kappa_score(x, y, weights="quadratic", labels=[1, 2, 3])
    assert A.quadratic_kappa(x, y) == pytest.approx(ref)


def test_missing_ratings_stop_the_run(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    write_html_export(ret, key, "A", "AA", lambda r: "" if r.code == key.code[0] else "2")
    with pytest.raises(SystemExit, match="unrated"):
        A.main(["--returned", str(ret), "--out", str(tmp_path / "out")])
    assert A.main(["--returned", str(ret), "--out", str(tmp_path / "out"), "--allow-missing"]) == 0


def test_bad_rating_value_is_rejected(tmp_path, key):
    ret = tmp_path / "returned"
    ret.mkdir()
    write_html_export(ret, key, "A", "AA", lambda r: "4" if r.code == key.code[1] else "2")
    with pytest.raises(SystemExit, match="1, 2, 3 or X"):
        A.main(["--returned", str(ret), "--out", str(tmp_path / "out")])


def test_fallback_covers_every_confident_error():
    fb = A.fallback_tiers()
    assert list(fb.confident_errors) == [G.EXPECT["S"], G.EXPECT["shared"] + G.EXPECT["N"]]
    per_tier = fb[["tier1_per_1000", "tier2_per_1000", "tier3_per_1000"]].sum(axis=1)
    assert np.allclose(per_tier, fb.confident_errors / 3471 * 1000)
