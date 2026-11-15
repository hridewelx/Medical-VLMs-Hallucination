import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medvh_table import canonical, holm, p_t_df2, rank_avg, seed_of, spearman  # noqa: E402


def test_rank_ties_and_spearman():
    assert list(rank_avg([10, 20, 20, 30])) == [0.0, 1.5, 1.5, 3.0]
    assert np.isclose(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert np.isclose(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_p_value_df2_matches_the_critical_value():
    assert abs(p_t_df2(4.303) - 0.05) < 1e-3          # the t critical value used for 3 seeds
    assert p_t_df2(0.0) == 1.0 and p_t_df2(100.0) < 1e-3


def test_holm_step_down():
    assert holm([0.01, 0.04]) == [0.02, 0.04]
    assert holm([0.04, 0.01]) == [0.04, 0.02]
    assert holm([0.03, 0.03]) == [0.06, 0.06]
    assert holm([0.6, 0.9]) == [1.0, 1.0]


def test_run_names():
    assert canonical("R2s1RT") == "R2s1" and canonical("C2RT") == "C2" and canonical("R3") == "R3"
    assert [seed_of(x) for x in ("R2", "R2s1", "R2s2", "C", "C1", "C2", "RADB500s2", "LRA500")] == [0, 1, 2, 0, 1, 2, 2, 0]
