"""CPU checks for sw_swap_decomposition.py on synthetic predictions only (tests/synth.py); they carry no real result."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import ct_coverage_transfer as CT  # noqa: E402
import sw_swap_decomposition as SW  # noqa: E402
from a12_recalibration_floor import split as a12_split  # noqa: E402
from synth import make_battery, run_from_latent  # noqa: E402


@pytest.fixture(scope="module")
def bat():
    return make_battery()


def stretch(df, k):
    out = df.copy()
    out["conf_norm"] = expit(k * logit(np.clip(out.conf_norm.to_numpy(float), 1e-6, 1 - 1e-6)))
    return out


def random_run(rng, n=600):
    conf_b, conf_f = rng.uniform(0.3, 1, n), rng.uniform(0.3, 1, n)
    wrong_b = (rng.random(n) < 0.3).astype(int)
    changed = rng.random(n) < 0.2
    wrong_f = np.where(changed, rng.integers(0, 2, n), wrong_b)
    fold = rng.integers(0, 2, n)
    return conf_b, wrong_b, conf_f, wrong_f, changed, fold


# ----------------------------------------------------------------------------- building blocks
def test_pava():
    assert np.allclose(SW.pava([0, 1, 1, 2]), [0, 1, 1, 2])
    assert np.allclose(SW.pava([3, 1, 2]), [2, 2, 2])
    assert np.allclose(SW.pava([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
    y = np.random.default_rng(0).random(200)
    f = SW.pava(y)
    assert np.all(np.diff(f) >= -1e-15) and abs(f.mean() - y.mean()) < 1e-12


def test_positions_follow_the_stable_sort():
    conf = np.array([0.5, 0.9, 0.5, 0.7])
    assert np.allclose(SW.positions(conf), [3 / 4, 1 / 4, 4 / 4, 2 / 4])
    assert SW.top_mask(conf, 2).tolist() == [False, True, False, True]


def test_both_identities_hold_on_random_runs():
    rng = np.random.default_rng(1)
    for _ in range(30):
        cb, wb, cf, wf, ch, fold = random_run(rng)
        rp, rs = SW.crossfit_rho(cb, wb, fold, rng.integers(0, 3, len(cb)))
        for q in (0.2, 0.5, 0.8):
            d = SW.decompose(cb, wb, cf, wf, ch, q, rp, rs)
            assert d["id_err"] < 1e-12 and d["id_err2"] < 1e-12
            assert abs(d["r"] - (d["S_strat"] - d["I"] + d["d_ans"])) < 1e-12
            m = int(np.floor(q * len(cb) + 0.5))
            assert abs(d["r"] - (CT.errors_top(cf, wf, q) - CT.errors_top(cb, wb, q))) < 1e-12 or m == 0


def test_swap_cost_is_never_negative_for_a_non_decreasing_curve():
    rng = np.random.default_rng(2)
    for _ in range(50):
        cb, wb, cf, wf, ch, fold = random_run(rng)
        rho = np.sort(rng.random(len(cb)))[np.argsort(np.argsort(SW.positions(cb)))]   # non-decreasing in position
        for q in (0.1, 0.35, 0.7):
            assert SW.decompose(cb, wb, cf, wf, ch, q, rho, rho)["S_pool"] >= -1e-15


def test_the_curve_never_sees_an_items_own_label():
    rng = np.random.default_rng(3)
    cb, wb, _, _, _, fold = random_run(rng)
    strata = rng.integers(0, 3, len(cb))
    p1, s1 = SW.crossfit_rho(cb, wb, fold, strata)
    wb2 = wb.copy()
    wb2[fold == 1] = 1 - wb2[fold == 1]                       # flip every base label in fold 1
    p2, s2 = SW.crossfit_rho(cb, wb2, fold, strata)
    assert np.allclose(p1[fold == 1], p2[fold == 1]) and np.allclose(s1[fold == 1], s2[fold == 1])
    assert not np.allclose(p1[fold == 0], p2[fold == 0])      # fold 0 is fitted on fold 1, so it does move


def test_a_small_stratum_falls_back_to_the_pooled_curve():
    rng = np.random.default_rng(4)
    cb, wb, _, _, _, fold = random_run(rng)
    strata = np.zeros(len(cb), int)
    strata[:10] = 1                                           # fewer than 20 fold-A items in stratum 1
    p, s = SW.crossfit_rho(cb, wb, fold, strata)
    assert np.allclose(p[:10], s[:10])


def test_a_monotone_stretch_gives_zero_everywhere(bat):
    base = run_from_latent(bat, 1.0)
    d = SW.sw_run(base, stretch(base, 1.8))
    for k in ("r", "d_ans", "d_rank", "S_strat", "S_pool", "C", "I", "mu", "phi_cap", "phi_in"):
        assert abs(d[k]) < 1e-12, k
    assert d["obs"] == pytest.approx(d["ct_in_sample"])


def test_r_matches_the_ct_definition(bat):
    base = run_from_latent(bat, 1.0)
    ft = run_from_latent(bat, 1.6, 0.3, noise=0.6, seed=5)
    d = SW.sw_run(base, ft)
    ct = CT.ct_run(base, ft)
    assert abs(d["r"] - (ct["obs"] - ct["ct_in_sample"])) < 1e-12
    assert d["flips"] == pytest.approx(ct["flips"])


def garbled(n, noise, info=0.0, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.normal(0, 1.5, n)
    wrong = (rng.random(n) > expit(0.6 + 1.2 * u)).astype(int)
    v = u + noise * rng.standard_normal(n) + info * (1 - 2 * wrong)
    fold = rng.integers(0, 2, n)
    return expit(u), wrong, expit(v), wrong.copy(), np.zeros(n, bool), fold


def test_garbling_carries_no_information_and_costs_a_positive_swap():
    cb, wb, cf, wf, ch, fold = garbled(60_000, 0.4)
    rp, rs = SW.crossfit_rho(cb, wb, fold)
    d = SW.decompose(cb, wb, cf, wf, ch, 0.35, rp, rs)
    assert d["S_pool"] > 0.002 and abs(d["I"]) < 0.25 * d["S_pool"]
    assert d["S2"] == pytest.approx(d["S_pool"], rel=0.35)
    assert d["D_over_mu"] == pytest.approx(np.pi, rel=0.15)


def test_information_makes_I_positive():
    cb, wb, cf, wf, ch, fold = garbled(60_000, 0.4, info=0.5)
    rp, rs = SW.crossfit_rho(cb, wb, fold)
    d = SW.decompose(cb, wb, cf, wf, ch, 0.35, rp, rs)
    assert d["I"] > 0.005 and d["r"] < d["S_pool"]


# ----------------------------------------------------------------------------- Part MC
def test_aurc_with_and_without_ties():
    assert SW.aurc([0.9, 0.8, 0.7], [0, 0, 1]) == pytest.approx(1 / 9)
    assert SW.aurc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
    assert SW.aurc([0.9, 0.5, 0.5], [0, 1, 0]) == pytest.approx((0 + 0.25 + 1 / 3) / 3)


def test_mc_run_floor_is_the_a12_floor(bat):
    base = run_from_latent(bat, 1.0)
    ft = run_from_latent(bat, 2.0, 0.4, noise=0.5, seed=7)
    d = SW.mc_run(base, ft)
    sp = a12_split(base.conf_norm, base.correct_c, ft.conf_norm, ft.correct_c, 0.8)
    assert d["floor_0.8"] == pytest.approx(sp["H_floor"]) and d["not_removable"] == pytest.approx(sp["not_removable"])
    assert 0 <= d["cm_xfit"] <= 1 and 0 <= d["aurc"] <= 1


def mc_frame(values: dict, acc=None):
    rows = []
    for arm, v in values.items():
        for s, x in enumerate(v):
            rows.append({"arm": arm, "seed": s, "not_removable": x, "floor_0.8": 0.04 + x,
                         "acc": (acc or {}).get(arm, 0.68)})
    return pd.DataFrame(rows)


def test_mc_readings():
    runs = mc_frame({"ES1": [0.0, 0.001, -0.001], "LSA": [-0.010, -0.011, -0.009], "M1REG": [0.01, 0.012, 0.011],
                     "EP1": [0.002, -0.003, 0.001]}, acc={"ES1": 0.682, "LSA": 0.670})
    mc1 = SW.mc1_reading(runs)
    assert (mc1["LSA"]["reading"], mc1["M1REG"]["reading"], mc1["EP1"]["reading"]) == ("below", "above", "matches")
    assert SW.mc2_reading(mc1)["below"] == ["LSA"]
    assert "no fix beats" in SW.mc2_reading({"x": {"reading": "matches"}})["sentence"]
    mc3 = SW.mc3_reading(runs, rows=["LSA", "M1REG", "EP1"])
    assert mc3["beating"] == []                                 # LSA is below but loses 1.2 points of accuracy
    runs.loc[runs.arm == "LSA", "acc"] = 0.680
    assert SW.mc3_reading(runs, rows=["LSA"])["beating"] == ["LSA"]


# ----------------------------------------------------------------------------- Part SW readings
def arms(**cols):
    return pd.DataFrame(cols)


def test_sw1_reading_rows_in_order():
    pt = SW.PT
    f = SW.sw1_reading
    assert f(arms(d_ans=[0.8 * pt] * 3, S_strat=[0.5 * pt] * 3, I=[0.0] * 3))["reading"] == "answer-driven"
    assert f(arms(d_ans=[0.1 * pt] * 3, S_strat=[0.6 * pt] * 3, I=[0.1 * pt] * 3))["reading"] == "local reshuffle"
    assert f(arms(d_ans=[0.1 * pt] * 3, S_strat=[2.0 * pt] * 3, I=[1.5 * pt] * 3))["reading"] == "offsetting reshuffle"
    assert f(arms(d_ans=[0.1 * pt] * 3, S_strat=[2.0 * pt] * 3, I=[0.1 * pt] * 3))["reading"] == "mixed"


def test_sw2_and_sw3_readings():
    two = arms(arm=["LSG@10", "LSG@5"], r=[0.025, 0.015], d_ans=[0.02, 0.01], C=[0.001, 0.0], S_strat=[0.01, 0.01],
               I=[0.0, 0.0])
    assert SW.sw2_reading(two)["reading"] == "answer rewrites"
    assert SW.sw2_reading(two.assign(d_ans=0.0, C=[0.02, 0.01]))["reading"] == "composition"
    assert SW.sw2_reading(two.assign(C=[0.02, 0.01]))["reading"] == "both"
    assert SW.sw2_reading(two.assign(d_ans=[0.02, 0.0]))["reading"] == "mixed"
    q = arms(arm=list("abcde"), obs=[0.10, 0.12, 0.2, 0.05, 0.3], mu=[0.03, 0.025, 0.04, 0.0, 0.01])
    r3 = SW.sw3_reading(q, 0.04)                                # four arms rose by >= 3 points; three of them mu >= 2
    assert r3["n_arms"] == 4 and r3["share_mu_ge_2pts"] == pytest.approx(0.75) and r3["reading"] == "barely changes"


# ----------------------------------------------------------------------------- end to end
def write(d: Path, df: pd.DataFrame, train=None):
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "predictions.csv", index=False)
    if train is not None:
        (d.parent / "train.json").write_text(json.dumps(train))


def make_tree(tmp: Path, bat):
    P = SW.Paths(ladder=tmp / "ladder", e0=tmp / "e0", e1=tmp / "e1", out=tmp / "out", ct_dir=tmp / "ct",
                 cm_dir=tmp / "cm")
    base = run_from_latent(bat, 1.0)
    write(P.e0 / "qwen25vl_3b", base)
    q = P.ladder / "qwen25vl_3b"
    rng = np.random.default_rng(0)
    runs = {}
    for spec in (CT.SET_Q, SW.MC_ROWS, SW.MC_SECONDARY, SW.A12_ARMS, SW.CM_A_ARMS):
        for lst in spec.values():
            for run, e in lst:
                runs.setdefault(run, set()).add(e)
    for run, epochs in runs.items():
        for e in epochs:
            df = run_from_latent(bat, float(rng.uniform(0.8, 2.5)), float(rng.uniform(-0.3, 0.3)),
                                 noise=float(rng.uniform(0, 0.8)), seed=int(rng.integers(1e6)))
            if e is None:
                write(q / run / "eval", df)
            elif e == 10:
                write(q / run / "eval", df, {"epochs": 10})
            else:
                write(q / run / "checkpoints" / f"ep{e}" / "eval", df)
                (q / run).mkdir(parents=True, exist_ok=True)
                if not (q / run / "train.json").exists():
                    (q / run / "train.json").write_text(json.dumps({"epochs": 10}))
    e1 = make_battery(n_images=200, per_image=1, seed=3).assign(question_type="multi-choice")
    e1b = run_from_latent(e1, 1.0)
    write(P.e1 / "R0", e1b)
    for lst in CT.SET_O.values():
        for run in lst:
            write(P.e1 / run, stretch(e1b, float(rng.uniform(0.6, 2.5))))
    # synthetic stand-ins for the committed CT and CM outputs
    CT.run(CT.Paths(ladder=P.ladder, e0=P.e0, e1=P.e1, out=P.ct_dir))
    rows = []
    for arm, lst in SW.CM_A_ARMS.items():
        fl = [a12_split(base.conf_norm, base.correct_c, (d := SW.K.run_preds(P, "qwen25vl_3b", r)).conf_norm,
                        d.correct_c, 0.8)["H_floor"] for r, _ in lst]
        rows.append({"set": "A", "arm": arm, "floor": float(np.mean(fl))})
    P.cm_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(P.cm_dir / "cm_arms.csv", index=False)
    return P


def test_end_to_end_on_a_synthetic_tree(tmp_path, bat):
    P = make_tree(tmp_path, bat)
    out = SW.run(P)
    assert out["SW0"]["pass"], out["SW0"]
    assert out["MC0"]["pass"], out["MC0"]
    assert list(out["_arms_Q"].arm) == list(CT.SET_Q)
    assert set(out["MC1"]) == set(SW.MC_ROWS)
    assert out["SW1"]["reading"] in ("answer-driven", "local reshuffle", "offsetting reshuffle", "mixed")
    assert any("internvl35_2b" in m for m in out["missing"])   # the synthetic tree has no set D
    for f in ("sw_runs.csv", "sw_arms.csv", "sw_runs_kb.csv", "sw_arms_kb.csv", "sw_runs_secondary.csv", "mc_runs.csv",
              "mc_arms.csv", "sw_summary.json"):
        assert (P.out / f).exists(), f
