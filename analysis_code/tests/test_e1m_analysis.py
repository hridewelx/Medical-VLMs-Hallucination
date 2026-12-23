"""E1M: the queue, the refusal to read partial results, the gate, and the published 3B numbers reproduced by the same code."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_code")); sys.path.insert(0, str(ROOT / "ladder"))
import e1m_analysis as A  # noqa: E402
import run_e1m as R  # noqa: E402

B3 = ROOT / "ladder" / "outputs" / "e1" / "qwen25vl_3b"


def test_queue_is_the_registered_27_with_the_effect_first():
    q = R.queue(); assert len(q) == len(set(q)) == 27
    assert {r for _, r in q[:12]} == {"R0", "C", "C1", "C2"} and len(R.queue(["qwen25vl_7b_nf4"])) == 7


def test_commands_point_to_existing_configs_of_the_right_model():
    import json
    for m, s in R.MODELS.items():
        assert json.load(open(ROOT / "ladder" / "configs" / s["config"]))["model"] == m and s["config"] in " ".join(R.command(m, "R0"))


def test_no_partial_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(A.E, "OUT_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="27 of 27"):
        A.main()


def test_gate():
    ok = pd.DataFrame({"correct_c": [0, 1, 1, 1], "conf_norm": [0.5, 0.9, 0.9, 0.9], "format_fail": 0})
    assert A.gate(ok)["pass"] and not A.gate(ok.assign(conf_norm=0.95))["pass"] and not A.gate(ok.assign(format_fail=1))["pass"]


@pytest.mark.skipif(not (B3 / "R0" / "predictions.csv").exists(), reason="committed 3B runs not present")
def test_reproduces_published_3b_numbers():
    out, t = A.analyse_model(B3, {"C": ["CRT", "C1RT", "C2RT"], "R2": ["R2RT", "R2s1RT", "R2s2RT"]})
    c = out["effect"]["C"]; assert (round(c["points"], 2), round(c["lo"], 2), round(c["hi"], 2)) == (12.84, 11.27, 14.48)
    assert out["M1"] == "pass" and c["positive_modalities"] == 7 and round(100 * t[t.arm == "C"].cw_cm.mean(), 2) == 4.22
    assert round(out["M3"]["per_arm"]["C"]["share_removed"], 2) == 0.94 and out["M2"]["status"] == "pass"


def test_missing_run_is_not_completed():
    if (B3 / "R0" / "predictions.csv").exists():
        out, _ = A.analyse_model(B3, {"C": ["CRT", "C1RT", "nope"]}, n_boot=10); assert out["M1"] == "not completed" and out["missing"] == ["nope"]
