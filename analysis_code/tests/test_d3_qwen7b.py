"""CPU checks for d3_qwen7b.py on synthetic predictions only (tests/synth.py); they carry no real result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import d3_qwen7b as D3  # noqa: E402
from synth import make_battery, run_from_latent  # noqa: E402


def base_frame(ff=0.0, conf=0.75, acc=0.66, n=1000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"format_fail": (rng.random(n) < ff).astype(int), "conf_norm": np.full(n, conf),
                         "correct": (rng.random(n) < acc).astype(int)})


def test_gates():
    assert D3.gates(base_frame())["pass"]
    assert not D3.gates(base_frame(ff=0.10))["format_ok"]
    assert not D3.gates(base_frame(conf=0.93))["headroom_ok"]
    assert not D3.gates(base_frame(acc=0.40))["accuracy_ok"]


def test_d31():
    assert D3.d31(0.04, [0.10, 0.12, 0.095])["status"] == "pass"
    assert D3.d31(0.04, [0.10, 0.085, 0.12])["status"] == "fail"           # one seed at 4.5 points
    assert D3.d31(0.04, [0.10, 0.12])["status"] == "not completed"


def ct_frame(err_ct=0.005, err_base=0.03, n=6):
    obs = np.linspace(0.05, 0.2, n)
    return pd.DataFrame({"obs": obs, "ct": obs + err_ct, "self_conf": obs + err_base, "eq3": obs - err_base,
                         "no_change": np.full(n, 0.04)})


def test_d32():
    assert D3.d32(ct_frame())["status"] == "pass"
    assert D3.d32(ct_frame(err_ct=0.025))["status"] == "fail"               # above the 2-point limit
    assert D3.d32(ct_frame(err_ct=0.015, err_base=0.01))["status"] == "fail"  # a baseline does better
    assert D3.d32(ct_frame(n=5), n_expected=6)["status"] == "not completed"


def test_d33():
    both = pd.DataFrame([{"arm": a, "cw_ft": f, "cw_cm": c} for a, f, c in
                         [("R2", 0.10, 0.045)] * 3 + [("C", 0.20, 0.05)] * 3])
    r = D3.d33(both, 0.04)
    assert r["status"] == "pass"
    assert r["per_arm"]["R2"]["share_removed"] == pytest.approx(0.055 / 0.06)
    assert r["per_arm"]["C"]["share_removed"] == pytest.approx(0.15 / 0.16)
    weak = both.assign(cw_cm=np.where(both.arm == "C", 0.12, both.cw_cm))   # removes 50% of C's rise
    assert D3.d33(weak, 0.04)["status"] == "fail"
    flat = pd.DataFrame([{"arm": a, "cw_ft": 0.05, "cw_cm": 0.045} for a in ["R2"] * 3 + ["C"] * 3])
    assert D3.d33(flat, 0.04)["status"] == "not testable"                   # neither arm rose 2 points
    assert D3.d33(both.iloc[:5], 0.04)["status"] == "not completed"


def stretch(df, k):
    out = df.copy()
    out["conf_norm"] = expit(k * logit(np.clip(out.conf_norm.to_numpy(float), 1e-6, 1 - 1e-6)))
    return out


def make_tree(tmp: Path, drop=()):
    P = D3.Paths(ladder=tmp / "ladder", e0=tmp / "e0", e1=tmp / "e1", out=tmp / "out")
    bat = make_battery()
    base = run_from_latent(bat, 1.0).assign(format_fail=0)
    base["correct"] = base.correct_c
    d = P.e0 / D3.MODEL
    d.mkdir(parents=True)
    base.to_csv(d / "predictions.csv", index=False)
    rng = np.random.default_rng(0)
    for arm, runs in D3.RUNS.items():
        for run in runs:
            if run in drop:
                continue
            k = 1.6 if arm == "R2" else 3.0
            df = stretch(base, k + float(rng.uniform(-0.1, 0.1)))
            e = P.ladder / D3.MODEL / run / "eval"
            e.mkdir(parents=True)
            df.to_csv(e / "predictions.csv", index=False)
    return P


def test_end_to_end_on_a_synthetic_tree(tmp_path):
    P = make_tree(tmp_path)
    out = D3.run(P)
    assert out["gates"]["n"] == 800 and out["missing"] == []
    assert out["D3-2"]["n_runs"] == 6 and out["D3-2"]["status"] in ("pass", "fail")
    assert out["D3-1"]["status"] in ("pass", "fail") and len(out["D3-1"]["diffs"]) == 3
    assert out["SW1_reading_7b"]["reading"] == "local reshuffle"           # pure stretches: no swap, no information
    assert set(out["per_arm"]) == {"R2", "C"}
    assert (P.out / "d3_runs.csv").exists() and (P.out / "d3_summary.json").exists()


def test_a_missing_run_is_not_completed(tmp_path):
    P = make_tree(tmp_path, drop=("C2",))
    out = D3.run(P)
    assert out["missing"] == ["C2"]
    assert out["D3-1"]["status"] == "not completed" and out["D3-2"]["status"] == "not completed"
    assert out["D3-3"]["status"] in ("not completed", "not testable")
