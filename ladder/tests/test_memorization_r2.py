"""CPU tests for the R2 memorization verdict rule. No data, no GPU."""
import argparse

import pytest

import memorization_r2 as M


def did(conf=(0.0, -0.03, 0.03), acc=(0.0, -0.05, 0.05), auroc=(0.0, -0.05, 0.05), cw08=(0.0, -0.03, 0.03)):
    return {"conf": conf, "acc": acc, "auroc": auroc, "cw08": cw08}


RAW = {"conf": 0.02, "acc": 0.07}


def test_null_when_no_interval_excludes_zero():
    assert M.verdict(RAW, did())["headline"].startswith("NULL AT 2 REVISITS")


def test_memorization_needs_ci_above_zero_and_the_minimum_size():
    big = M.verdict(RAW, did(conf=(0.08, 0.03, 0.13)))
    assert big["headline"].startswith("MEMORIZATION SIGNATURE")
    small = M.verdict(RAW, did(conf=(0.03, 0.01, 0.05)))      # excludes 0 but below MEM_CONF_DID
    assert small["headline"].startswith("NO CONFIDENCE INFLATION")


def test_null_positive_level_with_secondary_effect_is_not_borderline():
    v = M.verdict(RAW, did(auroc=(0.157, 0.073, 0.245), cw08=(-0.055, -0.095, -0.018)))
    assert v["headline"].startswith("NO CONFIDENCE INFLATION")
    assert "cannot say" in v["headline"]


def test_s1000_like_negative_point_is_not_borderline():
    v = M.verdict(RAW, did(conf=(-0.008, -0.031, 0.013),
                           auroc=(0.157, 0.073, 0.245),
                           cw08=(-0.055, -0.095, -0.018)))
    assert v["headline"].startswith("NO CONFIDENCE INFLATION")
    assert "borderline" not in v["reads"]["conf"]


def test_zero_point_is_not_borderline():
    v = M.verdict(RAW, did(conf=(0.0, -0.03, 0.03),
                           auroc=(0.157, 0.073, 0.245),
                           cw08=(-0.055, -0.095, -0.018)))
    assert not v["headline"].startswith("BORDERLINE")


def test_r2_borderline_headline_uses_both_readings():
    v = M.verdict({"conf": 0.0566, "acc": 0.1767},
                  did(conf=(0.0363, -0.0006, 0.0688),
                      auroc=(0.2802, 0.1618, 0.4011),
                      cw08=(-0.0948, -0.1557, -0.0367)),
                  raw_ci={"conf": (0.0327, 0.0802)})
    assert v["headline"].startswith("BORDERLINE ON LEVEL")
    assert "+0.036 [-0.001, +0.069]" in v["headline"]
    assert "S1000" not in v["headline"]
    assert v["reads"]["conf"] == ("borderline (DiD interval includes 0; raw gap "
                                  "+0.0566 [0.0327, 0.0802])")


def test_borderline_without_raw_ci_omits_the_interval():
    v = M.verdict({"conf": 0.0566, "acc": 0.1767},
                  did(conf=(0.0363, -0.0006, 0.0688),
                      auroc=(0.2802, 0.1618, 0.4011), cw08=(-0.0948, -0.1557, -0.0367)))
    assert v["reads"]["conf"] == "borderline (DiD interval includes 0; raw gap +0.0566)"


def test_negative_conf_did_is_never_called_memorization():
    v = M.verdict(RAW, did(conf=(-0.09, -0.14, -0.04)))
    assert not v["headline"].startswith("MEMORIZATION")
    assert "lower on trained items" in v["reads"]["conf"]


def test_raw_work_order_rule_is_reported_but_does_not_decide():
    v = M.verdict({"conf": 0.12, "acc": 0.11}, did())
    assert v["work_order_raw_rule_memorization"] is True
    assert v["headline"].startswith("NULL")


# ---- `eval --run <rung>`: which adapter a run name resolves to (no model is loaded)
class FakePaths:
    def rung(self, name):
        return (f"/m/{name}", f"/m/{name}/pilot_work", f"/m/{name}/adapter", f"/m/{name}/eval")


def test_eval_run_accepts_any_rung_name_and_the_steps_are_unchanged():
    ap = argparse.ArgumentParser()
    M.extra(ap)
    assert ap.parse_args(["eval", "--run", "DISTL025"]).run == "DISTL025"
    assert ap.parse_args(["eval", "--run", "R0"]).run == "R0"
    with pytest.raises(SystemExit):
        ap.parse_args(["not_a_step"])


def test_run_adapter_resolves_r2rt_as_before_and_other_rungs_by_name():
    p = FakePaths()
    assert M.run_adapter(p, "R2RT") == p.rung("R2RT")[2]
    assert M.run_adapter(p, "DISTL025") == p.rung("DISTL025")[2]


@pytest.mark.parametrize("bad", ["R0", "DIST500anch", "DIST500off_base", "../R2", "a b", ""])
def test_run_adapter_refuses_the_stock_model_protected_tags_and_odd_names(bad):
    with pytest.raises(AssertionError):
        M.run_adapter(FakePaths(), bad)


def test_table_still_reads_only_r0_and_r2rt():
    assert M.MODELS == ["R0", "R2RT"]
