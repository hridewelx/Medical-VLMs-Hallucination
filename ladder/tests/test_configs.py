"""Guards for the composition and scale configs. Pure CPU, synthetic pool rows."""
import pytest

from config import ROOT, LadderConfig, load_config, optimizer_steps, r2_reference_steps
from pool_lib import composition, select_rung


def _row(i, source):
    return {"pool_id": f"{source}-{i}", "source": source, "question": "q", "answer": "yes", "image_path": "x"}


def test_slake_only_config():
    cfg = load_config(ROOT / "configs" / "slake_only.json")
    assert cfg.rungs == {"S500": 500}
    assert cfg.epochs == 2
    assert cfg.effective_composition() == {"SLAKE": 1.0}
    assert cfg.seeds == [0, 1, 2]
    assert optimizer_steps(cfg.epochs, 500, cfg.accum) == r2_reference_steps() == 63


def test_scale_1000x1_config():
    cfg = load_config(ROOT / "configs" / "scale_1000x1.json")
    assert cfg.rungs == {"S1000": 1000}
    assert cfg.epochs == 1
    assert cfg.effective_composition() == {"SLAKE": 0.10}
    assert cfg.seeds == [0, 1, 2]
    assert optimizer_steps(cfg.epochs, 1000, cfg.accum) == r2_reference_steps() == 63


def test_slake_only_draw_is_all_slake():
    pool = [_row(i, "SLAKE") for i in range(600)]
    rows = select_rung(pool, 500, 0, {"SLAKE": 1.0})
    assert len(rows) == 500
    assert composition(rows) == {"SLAKE": 500}


def test_scale_draw_keeps_the_mix():
    pool = [_row(i, "SLAKE") for i in range(200)] + [_row(i, "PathVQA") for i in range(1800)]
    rows = select_rung(pool, 1000, 0, {"SLAKE": 0.10})
    assert len(rows) == 1000
    assert composition(rows)["SLAKE"] == 100


def test_composition_must_sum_to_at_most_one():
    with pytest.raises(AssertionError):
        LadderConfig(rungs={"S500": 500}, composition={"SLAKE": 0.7, "PathVQA": 0.4}).validate()


def test_composition_source_must_be_known():
    with pytest.raises(AssertionError):
        LadderConfig(rungs={"S500": 500}, composition={"MIMIC": 0.5}).validate()


def test_step_matched_arms_must_match_r2():
    with pytest.raises(AssertionError):
        LadderConfig(rungs={"S500": 500}, epochs=3).validate()


def test_seed_must_be_in_the_declared_list():
    with pytest.raises(AssertionError):
        LadderConfig(seed=1, seeds=[0, 2]).validate()


def test_seed_must_be_zero_one_or_two():
    with pytest.raises(AssertionError):
        LadderConfig(seed=3).validate()
