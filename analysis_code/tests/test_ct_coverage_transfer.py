"""CPU checks for ct_coverage_transfer.py on synthetic predictions only (tests/synth.py); they carry no real result."""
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
import k_sharpening as K  # noqa: E402
from synth import make_battery, run_from_latent  # noqa: E402


@pytest.fixture(scope="module")
def bat():
    return make_battery()


def stretch(df, k):
    """Same answers and correctness, confidences stretched monotonically on the logit scale (every item type)."""
    out = df.copy()
    out["conf_norm"] = expit(k * logit(np.clip(out.conf_norm.to_numpy(float), 1e-6, 1 - 1e-6)))
    return out


def write(d: Path, df: pd.DataFrame, train=None):
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "predictions.csv", index=False)
    if train is not None:
        (d.parent / "train.json").write_text(json.dumps(train))


def make_tree(tmp: Path, bat):
    P = CT.Paths(ladder=tmp / "ladder", e0=tmp / "e0", e1=tmp / "e1", out=tmp / "out")
    base = run_from_latent(bat, 1.0)
    write(P.e0 / "qwen25vl_3b", base)
    q = P.ladder / "qwen25vl_3b"
    rng = np.random.default_rng(0)
    for arm, runs in CT.SET_Q.items():
        for run, e in runs:
            df = stretch(base, float(rng.uniform(0.6, 2.5)))
            if e is None:
                write(q / run / "eval", df)
            elif e == 10:
                write(q / run / "eval", df, {"epochs": 10})
            else:
                write(q / run / "checkpoints" / f"ep{e}" / "eval", df)
                if not (q / run / "train.json").exists():
                    (q / run).mkdir(parents=True, exist_ok=True)
                    (q / run / "train.json").write_text(json.dumps({"epochs": 10}))
    e1 = make_battery(n_images=200, per_image=1, seed=3).assign(question_type="multi-choice")
    e1b = run_from_latent(e1, 1.0)
    write(P.e1 / "R0", e1b)
    for arm, runs in CT.SET_O.items():
        for run in runs:
            write(P.e1 / run, stretch(e1b, float(rng.uniform(0.6, 2.5))))
    return P


def test_errors_top():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    wrong = np.array([1, 0, 1, 0])
    assert CT.errors_top(conf, wrong, 0.0) == 0
    assert CT.errors_top(conf, wrong, 0.25) == pytest.approx(1 / 4)
    assert CT.errors_top(conf, wrong, 0.5) == pytest.approx(1 / 4)
    assert CT.errors_top(conf, wrong, 0.75) == pytest.approx(2 / 4)
    assert CT.errors_top(conf, wrong, 1.0) == pytest.approx(2 / 4)


def test_the_equation_is_exact_when_fine_tuning_only_stretches(bat):
    """Same answers, monotone change of confidence: the fine-tuned errors at its coverage ARE the base's (in sample)."""
    base = run_from_latent(bat, 1.0)
    for k in (0.7, 1.5, 3.0):
        r = CT.ct_run(base, stretch(base, k))
        assert r["ct_in_sample"] == pytest.approx(r["obs"], abs=1e-12)
        assert r["flips"] == 0
        assert abs(r["ct"] - r["obs"]) < 0.03          # cross-fitting adds only fold noise


def test_the_prediction_never_sees_fine_tuned_or_fold_b_labels(bat):
    base, ft = run_from_latent(bat, 1.0), run_from_latent(bat, 2.0, noise=0.6, seed=9)
    r1 = CT.ct_run(base, ft)
    rng = np.random.default_rng(4)
    f2 = ft.copy()
    f2["correct_c"] = rng.permutation(f2.correct_c.to_numpy())
    r2 = CT.ct_run(base, f2)
    for key in ("ct", "eq3", "self_conf", "k_hat_fold0", "k_hat_fold1"):
        assert r1[key] == r2[key], key
    # a fold's own base labels never enter its prediction: shuffling them leaves that fold's prediction unchanged
    folds = K.fold_of(base.image_key)
    for f in (0, 1):
        b2 = base.copy()
        idx = np.where(folds == f)[0]
        b2.loc[idx, "correct_c"] = rng.permutation(b2.loc[idx, "correct_c"].to_numpy())
        r3 = CT.ct_run(b2, ft)
        assert r3[f"ct_fold{f}"] == r1[f"ct_fold{f}"]
        assert r3[f"ct_fold{1 - f}"] != r1[f"ct_fold{1 - f}"]      # ...while the other fold's prediction does use them


def test_eq3_baseline_matches_block_k_in_sample(bat):
    """Base errors at the k-implied coverage equal K's cw_hat (Eq. 3), because sigmoid(k u_b) >= tau is a top set of u_b."""
    base = run_from_latent(bat, 1.0)
    for k in (0.8, 1.3, 2.7):
        u_b = logit(np.clip(base.conf_norm.to_numpy(float), 1e-6, 1 - 1e-6))
        kap = float(np.mean(expit(k * u_b) >= 0.8))
        e = CT.errors_top(base.conf_norm.to_numpy(float), 1 - base.correct_c.to_numpy(int), kap)
        assert e == pytest.approx(K.cw_hat(base, k, binary_only=False), abs=1e-12)


def test_verdicts():
    def sc(mae, rho, base_mae):
        v = {"ct": {"mae": mae, "spearman": rho}}
        v.update({b: {"mae": base_mae, "spearman": 0.5} for b in ("self_conf", "eq3", "no_change")})
        return v
    assert CT.ct1_verdict({"Q": sc(0.015, 0.9, 0.03), "O": sc(0.019, 0.81, 0.03)})["pass"]
    assert not CT.ct1_verdict({"Q": sc(0.021, 0.9, 0.03), "O": sc(0.01, 0.9, 0.03)})["pass"]
    assert not CT.ct1_verdict({"Q": sc(0.01, 0.79, 0.03), "O": sc(0.01, 0.9, 0.03)})["pass"]
    assert CT.ct2_verdict({"Q": sc(0.01, 0.9, 0.02), "O": sc(0.01, 0.9, 0.02)})["pass"]
    o = sc(0.01, 0.9, 0.02)
    o["eq3"]["mae"] = float("nan")                           # not applicable on OmniMedVQA
    assert CT.ct2_verdict({"Q": sc(0.01, 0.9, 0.02), "O": o})["per_set"]["O"]["baselines"] == ["self_conf", "no_change"]
    assert not CT.ct2_verdict({"Q": sc(0.02, 0.9, 0.02), "O": sc(0.01, 0.9, 0.02)})["pass"]   # a tie is not lower


def test_end_to_end_on_a_synthetic_tree(tmp_path, bat):
    P = make_tree(tmp_path, bat)
    out = CT.run(P)
    assert list(out["arms_Q"].arm) == list(CT.SET_Q) and list(out["arms_O"].arm) == list(CT.SET_O)
    assert out["arms_Q"].n_seeds.tolist() == [len(v) for v in CT.SET_Q.values()]
    # pure stretches: the equation holds up to fold noise, so both sets pass CT1
    assert out["CT1"]["pass"], out["scores"]
    assert len(out["secondary"]["D_missing"]) > 0              # the synthetic tree has no set D
    for f in ("ct_runs.csv", "ct_arms.csv", "ct_arms_binary_Q.csv", "ct_arms_tau.csv", "ct_summary.json"):
        assert (P.out / f).exists(), f
