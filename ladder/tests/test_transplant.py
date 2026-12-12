import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transplant_decomp import arm_of, decompose, image_stats  # noqa: E402

TAUS = [0.8]


def totals(correct, conf, n_img=10):
    idx = np.arange(len(correct)) % n_img
    return image_stats(idx, correct, conf, TAUS, n_img).sum(0)


def test_arm_names():
    assert [arm_of(x) for x in ("R1", "R1s1", "R2s2", "C", "C1", "C2", "S500s1", "S1000", "R3s2", "R4")] == \
           ["R1", "R1", "R2", "C", "C", "C", "S500", "S1000", "R3", "R4"]
    assert arm_of("R2RT") is None and arm_of("SMOKE") is None and arm_of("memorization") is None


def test_identity_and_counts():
    rng = np.random.default_rng(1)
    n = 400
    c0 = (rng.random(n) < 0.66).astype(int); f0 = rng.uniform(0.5, 1, n)
    c1 = (rng.random(n) < 0.64).astype(int); f1 = rng.uniform(0.6, 1, n)
    d = decompose(totals(c0, f0), totals(c1, f1), 0)
    assert np.isclose(d["infl"] + d["acc_loss"], d["total"])
    assert np.isclose(d["h0"], np.mean((c0 == 0) & (f0 >= 0.8)))
    assert np.isclose(d["h1"], np.mean((c1 == 0) & (f1 >= 0.8)))


def test_pure_confidence_inflation():
    # same 40 errors in both models; R0 is unsure on them, FT is sure on them
    n = 200
    correct = np.ones(n, int); correct[:40] = 0
    f0 = np.full(n, 0.9); f0[:40] = 0.6
    f1 = np.full(n, 0.9)
    d = decompose(totals(correct, f0), totals(correct, f1), 0)
    assert np.isclose(d["acc_loss"], 0.0)
    assert np.isclose(d["frac"], 1.0) and np.isclose(d["infl"], 40 / n)


def test_pure_accuracy_loss():
    # FT makes twice as many errors, with the same confidence behaviour on errors as R0 (half confident)
    n = 200
    c0 = np.ones(n, int); c0[:40] = 0
    f0 = np.full(n, 0.6); f0[:20] = 0.9                   # 20 of 40 errors confident
    c1 = np.ones(n, int); c1[:80] = 0
    f1 = np.full(n, 0.6); f1[:40] = 0.9                   # 40 of 80 errors confident
    d = decompose(totals(c0, f0), totals(c1, f1), 0)
    assert np.isclose(d["infl"], 0.0) and np.isclose(d["frac"], 0.0)
    assert np.isclose(d["acc_loss"], d["total"]) and d["total"] > 0


def test_orderings_agree_when_accuracy_flat():
    n = 300
    c = np.ones(n, int); c[:60] = 0
    f0 = np.full(n, 0.7); f1 = np.full(n, 0.7); f1[:30] = 0.95
    d = decompose(totals(c, f0), totals(c, f1), 0)
    assert np.isclose(d["frac"], d["frac_alt"]) and np.isclose(d["interaction"], 0.0)


def test_table_arms_exclude_seed_3_4_folders_and_the_step_t_arms():
    from transplant_decomp import TABLE_ARMS
    assert arm_of("C3") not in TABLE_ARMS and arm_of("C4") not in TABLE_ARMS
    assert all(arm_of(x) not in TABLE_ARMS for x in ("EP1", "EP10", "DISTL4", "M1", "M1REG", "LSA", "DISTC"))
    assert all(arm_of(x) in TABLE_ARMS for x in ("R1", "C1", "C2", "DIST2000s2", "PATH500s1", "S1000"))
