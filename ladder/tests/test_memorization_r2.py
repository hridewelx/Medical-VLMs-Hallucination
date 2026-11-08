"""CPU tests for the R2 memorization verdict rule. No data, no GPU."""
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


def test_secondary_endpoint_alone_blocks_the_not_a_memory_effect_claim():
    v = M.verdict(RAW, did(auroc=(0.157, 0.073, 0.245), cw08=(-0.055, -0.095, -0.018)))
    assert "auroc/cw08" in v["headline"] and "cannot say" in v["headline"]


def test_negative_conf_did_is_never_called_memorization():
    v = M.verdict(RAW, did(conf=(-0.09, -0.14, -0.04)))
    assert not v["headline"].startswith("MEMORIZATION")
    assert "lower on trained items" in v["reads"]["conf"]


def test_raw_work_order_rule_is_reported_but_does_not_decide():
    v = M.verdict({"conf": 0.12, "acc": 0.11}, did())
    assert v["work_order_raw_rule_memorization"] is True
    assert v["headline"].startswith("NULL")
