"""CPU checks for cm_coverage_match.py on synthetic predictions only (tests/synth.py); they carry no real result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cm_coverage_match as CM  # noqa: E402
import k_sharpening as K  # noqa: E402
from a12_recalibration_floor import split as a12_split  # noqa: E402
from common import paired, run_name  # noqa: E402
from synth import make_battery, run_from_latent  # noqa: E402


@pytest.fixture(scope="module")
def bat():
    return make_battery()


def sharpen_all(df, k):
    """Stretch every item's confidence by k on the logit scale (run_from_latent leaves multiple-choice items alone)."""
    out = df.copy()
    out["conf_norm"] = expit(k * logit(np.clip(out.conf_norm.to_numpy(float), 1e-6, 1 - 1e-6)))
    return out


def write(d: Path, df: pd.DataFrame):
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "predictions.csv", index=False)


def make_tree(tmp: Path, bat, extra_rise_arm=None):
    P = CM.Paths(ladder=tmp / "ladder", e0=tmp / "e0", e1=tmp / "e1", out=tmp / "out")
    write(P.e0 / "qwen25vl_3b", run_from_latent(bat, 1.0))
    q = P.ladder / "qwen25vl_3b"
    for i, (arm, n) in enumerate({**CM.SET_A, **CM.SET_A_NOT}.items()):
        rising = arm in CM.SET_A or arm == extra_rise_arm
        for s in range(n):
            df = run_from_latent(bat, 2.2, noise=0.4, seed=10 + 7 * i + s) if rising else run_from_latent(bat, 1.0)
            write(q / run_name(arm, s) / "eval", df)
    e1 = make_battery(n_images=150, per_image=1, seed=3).assign(question_type="multi-choice")
    write(P.e1 / "R0", run_from_latent(e1, 1.0))
    for arm, runs in CM.SET_B.items():
        for s, run in enumerate(runs):
            write(P.e1 / run, sharpen_all(run_from_latent(e1, 1.0), 3.0 + 0.2 * s))
    for arm, runs in CM.SET_B_NOT.items():
        for run in runs:
            write(P.e1 / run, run_from_latent(e1, 1.0))
    return P


def test_matched_threshold_matches_the_base_coverage():
    rng = np.random.default_rng(0)
    cb, cf = rng.uniform(0.3, 1.0, 501), rng.uniform(0.3, 1.0, 501)
    for tau in (0.7, 0.8, 0.9):
        t = CM.matched_threshold(cb, cf, tau)
        assert np.sum(cf >= t) == int(np.floor(np.mean(cb >= tau) * 501 + 0.5))
    assert CM.matched_threshold(np.full(10, 0.5), cf[:10], 0.8) == float("inf")
    t = CM.matched_threshold(None, cf, 0.8, c_b=0.2)
    assert np.sum(cf >= t) == int(np.floor(0.2 * 501 + 0.5))


def test_in_sample_matching_lands_exactly_on_the_floor(bat):
    """The proposition: matching the base's coverage on the scored items gives the A12 floor H_f*, exactly (no ties)."""
    base = run_from_latent(bat, 1.0)
    for k, noise, seed in ((2.0, 0.6, 4), (1.4, 0.3, 5), (3.0, 1.0, 6)):
        m = paired(base, run_from_latent(bat, k, noise=noise, seed=seed))
        cb, cf = m.conf_norm_b.to_numpy(), m.conf_norm_f.to_numpy()
        assert len(np.unique(cf)) == len(cf)
        t = CM.matched_threshold(cb, cf, 0.8)
        cw = np.mean((cf >= t) & (m.correct_c_f.to_numpy() == 0))
        floor = a12_split(cb, m.correct_c_b.to_numpy(), cf, m.correct_c_f.to_numpy(), 0.8)["H_floor"]
        assert cw == pytest.approx(floor, abs=1e-12)


def test_logit_shift_is_monotone_and_keeps_the_decisions():
    rng = np.random.default_rng(1)
    c = np.sort(rng.uniform(0.05, 0.999, 400))
    t = float(c[300])
    s = CM.logit_shift(c, t, 0.8)
    assert np.all(np.diff(s) >= 0)
    assert CM.logit_shift(np.array([t]), t, 0.8)[0] == pytest.approx(0.8)
    off = np.abs(c - t) > 1e-9
    assert np.array_equal((s >= 0.8)[off], (c >= t)[off])
    assert np.all(CM.logit_shift(c, float("inf")) == 0)


def test_the_threshold_never_sees_labels(bat):
    base, ft = run_from_latent(bat, 1.0), run_from_latent(bat, 2.0, noise=0.5, seed=8)
    r1 = CM.cm_fix(base, ft)
    rng = np.random.default_rng(2)
    b2, f2 = base.copy(), ft.copy()
    b2["correct_c"] = rng.permutation(b2.correct_c.to_numpy())
    f2["correct_c"] = rng.permutation(f2.correct_c.to_numpy())
    r2 = CM.cm_fix(b2, f2)
    for key in ("t_f_fold0", "t_f_fold1", "coverage_cm", "T_daca_fold0", "T_daca_fold1", "k_hat_fold0", "k_hat_fold1"):
        assert r1[key] == r2[key], key
    assert r1["n_map_decision_mismatch"] == 0


def test_daca_style_temperature_recovers_a_pure_stretch():
    rng = np.random.default_rng(3)
    cb = rng.uniform(0.5, 0.98, 800)
    for k in (0.7, 1.6, 3.0):
        cf = expit(k * logit(cb))
        agree = rng.random(800) < 0.8
        assert CM.daca_style_temperature(cb, cf, agree) == pytest.approx(k, rel=1e-3)
    assert CM.daca_style_temperature(cb, cb, np.zeros(800, bool)) == 1.0


def test_verdicts():
    def arms(cm, daca):
        return pd.DataFrame({"share_cm": cm, "share_daca": daca})
    a7 = arms([0.9] * 7 + [0.5], [0.5] * 8)
    assert CM.cm1_verdict(a7, arms([0.8], [0.1]))["pass"]
    assert not CM.cm1_verdict(arms([0.9] * 6 + [0.5, 0.69], [0] * 8), arms([0.8], [0.1]))["pass"]
    assert not CM.cm1_verdict(a7, arms([0.69], [0.1]))["pass"]
    assert CM.cm2_verdict(arms([0.8] * 8, [0.7] * 6 + [0.9, 0.9]))["pass"]
    assert not CM.cm2_verdict(arms([0.8] * 8, [0.7] * 5 + [0.9, 0.9, 0.8]))["pass"]   # a tie does not count as better


def test_end_to_end_on_a_synthetic_tree(tmp_path, bat):
    P = make_tree(tmp_path, bat)
    out = CM.run(P)
    assert set(out) >= {"CM1", "CM2", "eligibility", "secondary_5"}
    a, b = out["arms_A"], out["arms_B"]
    assert list(a.arm) == list(CM.SET_A) and list(b.arm) == ["C"]
    assert (a.n_seeds.to_numpy() == np.array(list(CM.SET_A.values()))).all()
    # label-free matching cannot beat the floor by much: only out-of-fold estimation separates them
    assert (a.cm_minus_floor > -0.03).all()
    assert (a.coverage_cm - a.coverage_base).abs().max() < 0.06
    for f in ("cm_runs.csv", "cm_arms.csv", "cm_secondary_tau.csv", "cm_secondary_transfer.csv", "cm_summary.json"):
        assert (P.out / f).exists(), f
    assert len(out["secondary_4_missing"]) > 0          # the synthetic tree has no exploratory runs


def test_eligibility_guard_stops_on_a_mismatch(tmp_path, bat):
    P = make_tree(tmp_path, bat, extra_rise_arm="R1")
    with pytest.raises(SystemExit, match="eligibility differs"):
        CM.run(P)
