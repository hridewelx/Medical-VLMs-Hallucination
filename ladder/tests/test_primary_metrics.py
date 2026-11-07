"""Tests for the primary (constrained) calibration metrics. Pure numpy, no battery needed."""
import numpy as np

from metrics_primary import (apply_temperature, auroc, confident_wrong, ece,
                             fit_temperature, fit_temperature_fast, nll_curves_by_group,
                             risk_at_coverage, tie_fraction, transfer)


def test_auroc_perfect_ranking():
    conf = np.array([0.1, 0.2, 0.3, 0.4])
    correct = np.array([0, 0, 1, 1])
    assert auroc(conf, correct) == 1.0
    assert auroc(conf[::-1], correct) == 0.0


def test_auroc_ties_are_average_rank():
    # all ties: every pair is half a win
    assert auroc(np.full(6, 0.5), np.array([0, 1, 0, 1, 1, 0])) == 0.5
    # one tied pair across the boundary: ranks 1,2 average 1.5
    conf = np.array([0.1, 0.5, 0.5, 0.9])
    correct = np.array([0, 0, 1, 1])
    # positive ranks are 2.5 (tied) and 4.0 -> (6.5 - 3) / 4
    assert auroc(conf, correct) == 0.875


def test_constant_confidence():
    conf = np.full(10, 0.7)
    correct = np.array([1, 0, 1, 0, 1, 1, 0, 1, 1, 0])
    assert auroc(conf, correct) == 0.5
    assert abs(ece(conf, correct) - abs(0.7 - correct.mean())) < 1e-12
    assert abs(confident_wrong(conf, correct, tau=0.8) - 0.0) < 1e-12
    assert abs(confident_wrong(conf, correct, tau=0.7) - 0.4) < 1e-12


def test_ece_hand_computed():
    # one item per bin 0, 1, 8, 9 -> 0.25 * (0.05 + 0.15 + 0.15 + 0.05)
    conf = np.array([0.05, 0.15, 0.85, 0.95])
    correct = np.array([0, 0, 1, 1])
    assert abs(ece(conf, correct, bins=10) - 0.10) < 1e-12


def test_risk_at_coverage_is_monotone_invariant():
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    correct = np.array([1, 0, 0, 1, 0, 1])
    for cov in (0.1, 0.25, 0.5, 0.9, 1.0):
        before = risk_at_coverage(conf, correct, cov)
        for T in (0.5, 2.0, 7.0):
            after = risk_at_coverage(apply_temperature(conf, T), correct, cov)
            assert abs(before - after) < 1e-12, (cov, T, before, after)


def test_apply_temperature_is_monotone_and_identity_at_one():
    conf = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    assert np.allclose(apply_temperature(conf, 1.0), np.clip(conf, 1e-6, 1 - 1e-6))
    up = apply_temperature(conf, 0.5)
    assert np.all(np.diff(up) > 0)


def test_fit_temperature_reduces_ece_on_an_overconfident_set():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.95, 4000)
    correct = (rng.uniform(size=4000) < true_p).astype(int)
    conf = np.clip(true_p ** 0.35, 1e-6, 1 - 1e-6)   # pushed towards 1: overconfident
    T = fit_temperature(conf, correct, objective="nll")
    assert T > 1.0
    assert ece(apply_temperature(conf, T), correct) < ece(conf, correct)


def test_tie_fraction_counts_equal_pairs():
    assert tie_fraction(np.array([0.1, 0.2, 0.3])) == 0.0
    assert abs(tie_fraction(np.array([0.5, 0.5, 0.7])) - 1 / 3) < 1e-12
    assert tie_fraction(np.full(4, 0.5)) == 1.0
    assert np.isnan(tie_fraction(np.array([0.5])))


def test_fast_temperature_matches_reference_grid():
    rng = np.random.default_rng(0)
    for _ in range(10):
        n = int(rng.integers(40, 300))
        conf = rng.beta(5, 2, size=n)
        correct = (rng.random(n) < conf).astype(int)
        assert fit_temperature_fast(conf, correct) == fit_temperature(conf, correct)


def test_nll_curves_reweight_exactly():
    """Reweighting per-image NLL rows must reproduce a full refit on the resampled items."""
    rng = np.random.default_rng(3)
    n = 240
    conf = rng.beta(4, 2, size=n)
    correct = (rng.random(n) < conf).astype(int)
    groups = rng.integers(0, 12, size=n)
    temps, curves = nll_curves_by_group(conf, correct, groups)
    for _ in range(10):
        pick = rng.integers(0, 12, size=12)
        counts = np.bincount(pick, minlength=12)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        assert temps[int(np.argmin(counts @ curves))] == fit_temperature_fast(conf[idx], correct[idx])


def test_transfer_recovers_a_known_slope():
    rng = np.random.default_rng(1)
    r0 = rng.uniform(0.05, 0.95, 2000)
    from metrics_primary import _logit
    z = _logit(r0)
    run = 1.0 / (1.0 + np.exp(-(0.5 + 1.7 * z)))
    slope, r2 = transfer(run, r0)
    assert abs(slope - 1.7) < 1e-9
    assert abs(r2 - 1.0) < 1e-12
