import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT.parent / "ladder")) # canonical train_margin.py and m1/ live here

import common as C  # noqa: E402
from a2_update_norm import lora_update_norm  # noqa: E402
from a6_decomposition import decompose  # noqa: E402
from cap import cap, lam_for_cap  # noqa: E402
from make_interpolated_adapters import interp_train_json, job_order, scale_lora_B, tag_of  # noqa: E402
from synth import make_root  # noqa: E402
from train_labelsmooth import target_masses  # noqa: E402
from train_margin import margin_penalty, other_answers  # noqa: E402


def test_signed_logit_recovers_p_yes():
    pred = ["yes", "no", "yes", "no"]
    conf = [0.9, 0.8, 0.6, 0.55]
    assert np.allclose(C.p_yes(pred, conf), [0.9, 0.2, 0.6, 0.45])
    z = C.signed_logit_yes(pred, conf)
    assert np.allclose(expit(z), [0.9, 0.2, 0.6, 0.45], atol=1e-5)


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    conf = np.round(rng.random(500), 1)  # many ties
    corr = (rng.random(500) < conf).astype(int)
    assert abs(C.auroc(conf, corr) - roc_auc_score(corr, conf)) < 1e-12


def test_temperature_recovers_known_factor():
    rng = np.random.default_rng(1)
    p_true = expit(rng.normal(0.8, 1.5, 30000))
    conf = expit(2.0 * logit(p_true))        # over-confident by a factor 2
    corr = (rng.random(30000) < p_true).astype(int)
    assert abs(C.fit_temperature(conf, corr) - 2.0) < 0.1


def test_decomposition_identity_and_orders():
    rng = np.random.default_rng(2)
    c0, c1 = rng.random(2000), np.clip(rng.random(2000) + 0.15, 0, 1)
    y0, y1 = (rng.random(2000) < 0.66).astype(int), (rng.random(2000) < 0.64).astype(int)
    d = decompose(c0, y0, c1, y1, 0.8)
    assert abs(d["sym_acc"] + d["sym_conf"] - d["total"]) < 1e-12
    assert abs(d["acc_first_acc"] + d["acc_first_conf"] - d["total"]) < 1e-12
    assert abs(d["conf_first_acc"] + d["conf_first_conf"] - d["total"]) < 1e-12
    assert abs(d["H0"] - C.cw_rate(c0, y0, 0.8)) < 1e-12


def test_worked_example_from_the_plan():
    # R2 seed 0: e0 .338, e1 .344, H0 .040, H1 .109 -> q0 .1183, q1 .3169 ; accuracy .0013, confidence .0677
    e0, e1, h0, h1 = 0.338, 0.344, 0.040, 0.109
    q0, q1 = h0 / e0, h1 / e1
    assert abs(0.5 * (q0 + q1) * (e1 - e0) - 0.0013) < 1e-4
    assert abs(0.5 * (e0 + e1) * (q1 - q0) - 0.0677) < 1e-4


def test_cap_formula_and_inverse():
    assert abs(float(cap(1, 0.7)) - 0.85) < 1e-12 and abs(float(cap(2, 0.5)) - 2 / 3) < 1e-12
    assert abs(float(lam_for_cap(0.8, 0.7)) - 2.0) < 1e-12
    for lam in (0.25, 0.5, 1, 2, 4):
        assert abs(float(lam_for_cap(cap(lam, 0.55), 0.55)) - lam) < 1e-9


def test_cap_is_the_minimiser():
    # numeric check of p* = (onehot + lam p_base) / (1 + lam) on a 4-way distribution
    from scipy.optimize import minimize
    p_base = np.array([0.5, 0.3, 0.15, 0.05]); lam = 1.5; gold = 0
    def loss(z):
        p = np.exp(z) / np.exp(z).sum()
        t = np.eye(4)[gold] + lam * p_base
        return -(t * np.log(p)).sum()
    z = minimize(loss, np.zeros(4)).x
    p = np.exp(z) / np.exp(z).sum()
    expect = (np.eye(4)[gold] + lam * p_base) / (1 + lam)
    assert np.allclose(p, expect, atol=1e-4)


def test_target_masses():
    m = target_masses(5, {5, 6}, {7, 8}, {10, 11, 12, 13}, 0.8)
    assert abs(sum(m.values()) - 1) < 1e-12 and m[5] == 0.8 and set(m) == {5, 7, 8}
    m = target_masses(11, {5}, {7}, {10, 11, 12, 13}, 0.7)
    assert abs(sum(m.values()) - 1) < 1e-12 and m[11] == 0.7 and len(m) == 4
    assert target_masses(99, {5}, {7}, {10}, 0.8) is None


def test_margin_penalty_is_one_sided_and_other_answers():
    assert margin_penalty(2.0, 1.0) == 1.0
    assert margin_penalty(1.0, 2.0) == 0.0
    assert margin_penalty(1.0, 1.0) == 0.0
    assert other_answers(5, {5, 6}, {7, 8}, {10, 11}) == [7, 8]
    assert other_answers(7, {5, 6}, {7, 8}, {10, 11}) == [5, 6]
    assert other_answers(11, {5}, {7}, {10, 11, 12}) == [10, 12]
    assert other_answers(99, {5}, {7}, {10}) is None


def test_lora_norm_matches_direct_product():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(8, 40)), rng.normal(size=(30, 8))
    t = {"x.lora_A.weight": A, "x.lora_B.weight": B}
    assert abs(lora_update_norm(t, 2.0) - 2.0 * np.linalg.norm(B @ A)) < 1e-9


def test_scale_lora_B_scales_product_exactly():
    rng = np.random.default_rng(4)
    t = {"x.lora_A.weight": rng.normal(size=(4, 9)), "x.lora_B.weight": rng.normal(size=(7, 4))}
    s = scale_lora_B(t, 0.5)
    assert np.allclose(s["x.lora_B.weight"] @ s["x.lora_A.weight"], 0.5 * (t["x.lora_B.weight"] @ t["x.lora_A.weight"]))
    assert np.array_equal(s["x.lora_A.weight"], t["x.lora_A.weight"])


def test_interpolation_queue_is_alpha_major_with_half_first():
    jobs = job_order(["R2RT", "CRT", "DIST500"], [0.5, 0.25, 0.75])
    assert [t for _, _, t in jobs[:3]] == ["R2RT_a050", "CRT_a050", "DIST500_a050"]
    assert [al for _, al, _ in jobs] == [0.5] * 3 + [0.25] * 3 + [0.75] * 3
    assert tag_of("DIST500s1", 0.75) == "DIST500s1_a075" and tag_of("C1RT", 0.25) == "C1RT_a025"


def test_interp_train_json_marks_scaled_not_trained():
    src = {"rung": "R2RT", "n_train": 500, "first_ids": ["a", "b"]}
    out = interp_train_json(src, "R2RT", 0.25, "abc")
    assert out["interpolation"] == {"source_run": "R2RT", "alpha": 0.25, "method": "lora_B scaled by alpha (W + alpha * B A)",
                                    "source_weights_sha256": "abc"}
    assert {k: out[k] for k in src} == src and "interpolation" not in src


def test_cluster_bootstrap_contains_point():
    root_dir = None
    df = pd.DataFrame({"image_key": np.repeat(np.arange(50), 4), "v": np.random.default_rng(5).random(200)})
    p, lo, hi = C.cluster_bootstrap(df, lambda d: d["v"].mean(), n_boot=300)
    assert lo <= p <= hi


def test_risk_coverage_aurc_no_ties():
    conf = np.array([0.9, 0.8, 0.7, 0.6]); corr = np.array([1, 1, 0, 1])
    cov, risk, aurc = C.risk_coverage(conf, corr, [0.25, 0.5, 0.75, 1.0], n_shuffles=3)
    assert np.allclose(risk, [0, 0, 1 / 3, 0.25]) and abs(aurc - np.mean([0, 0, 1 / 3, 0.25])) < 1e-12


def test_run_name_mapping():
    assert C.run_name("R2", 1) == "R2s1" and C.run_name("C", 2) == "C2" and C.run_name("B500", 0) == "RADB500"


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fake")
    root, bat = make_root(tmp, with_adapters=True)
    return tmp, root


def run(script, tmp, root, *extra):
    out = tmp / ("out_" + script.replace(".py", ""))
    cmd = [sys.executable, str(ROOT / script), "--root", str(root), "--out", str(out), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return out, r.stdout


def test_a1(fake):
    tmp, root = fake
    out, so = run("a1_scale_vs_prior.py", tmp, root, "--n-boot", "50")
    df = pd.read_csv(out / "a1_scale_vs_prior.csv")
    r2 = df[df.arm == "R2"].k.mean(); c = df[df.arm == "C"].k.mean()
    assert 1.4 < r2 < 2.2 and c > r2          # planted k are 1.8 and 3.0 (noise attenuates a little)
    assert (out / "a1_scale_vs_prior.png").exists()


def test_a4_a5_a6_a8_a9(fake):
    tmp, root = fake
    out, _ = run("a4_transitions.py", tmp, root, "--n-boot", "30"); assert len(pd.read_csv(out / "a4_transitions.csv")) > 0
    out, _ = run("a5_a7_curves.py", tmp, root, "--n-shuffles", "5"); assert (out / "a5_a7_curves.png").exists()
    out, so = run("a6_decomposition.py", tmp, root); assert (out / "a6_decomposition_summary.csv").exists()
    out, _ = run("a8_calibration_size.py", tmp, root, "--reps", "5", "--sizes", "25", "100"); assert (out / "a8_summary.csv").exists()
    out, _ = run("a9_direction_by_tag.py", tmp, root, "--n-boot", "30", "--seeds", "0"); assert (out / "a9_direction_by_tag.csv").exists()


def test_a11(fake):
    tmp, root = fake
    pool = tmp / "pool.jsonl"
    rng = np.random.default_rng(6)
    pool.write_text("\n".join(json.dumps({"question": f"is there a finding {rng.integers(0, 50)} ?", "answer": rng.choice(["yes", "no"])}) for _ in range(400)))
    out, so = run("a11_priors.py", tmp, root, "--pool", str(pool), "--screen", "100")
    j = json.loads((out / "a11_priors.json").read_text())
    assert 0 < j["full_battery"]["always_no_acc"] < 1 and "question_only" in j


def test_step0_and_a2(fake):
    tmp, root = fake
    out, so = run("step0_audit.py", tmp, root); assert "adapter_weights" in so
    out, so = run("a2_update_norm.py", tmp, root)
    d = pd.read_csv(out / "a2_update_norms.csv")
    assert set(d.arm) == {"R2", "C", "DIST500"} and d.groupby("arm").update_norm.mean()["C"] > d.groupby("arm").update_norm.mean()["DIST500"]


def test_t3_cap_check_and_configs(fake, tmp_path):
    tmp, root = fake
    base, plain, anch = (root / n / "eval" / "predictions.csv" for n in ("R0", "R2", "DIST500"))
    r = subprocess.run([sys.executable, str(ROOT / "t3_cap_check.py"), "--base", str(base), "--plain", str(plain),
                        "--anchored", str(anch), "--lam", "1"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "cap at lam" in r.stdout, r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "make_t_configs.py"), "--ladder-dir", str(tmp_path / "ladder"), "--p-bar", "0.58", "--best-lam", "2"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    q1 = json.loads((tmp_path / "ladder" / "queue_T1.json").read_text())
    q2 = json.loads((tmp_path / "ladder" / "queue_T2.json").read_text())
    q3 = json.loads((tmp_path / "ladder" / "queue_T3.json").read_text())
    q4 = json.loads((tmp_path / "ladder" / "queue_T4.json").read_text())
    assert any(j["rung"] == "DISTCs2" for j in q1)
    assert any(j["rung"] == "EP1s2" for j in q2)
    assert any(j.get("extra") == ["--kl-weight", "0.25"] for j in q3)
    assert any(j.get("kind") == "labelsmooth" and j.get("extra") == ["--cap", "0.7900"] for j in q3)
    assert any(j.get("kind") == "margin" and j.get("extra") == ["--margin-weight", "0.1"] for j in q4)
    assert [j["rung"] for j in q4] == ["M1", "M1s1", "M1s2"]
    assert all(j["rung"] not in ("C1", "C2") for j in q1 + q2 + q3 + q4)
    cfg = json.loads((tmp_path / "ladder" / "configs" / "T1_distc.json").read_text())
    assert cfg["epochs"] == 10 and cfg["rungs"]["DISTC"] == 100


def test_recalibration_floor_identity_and_pure_rescaling():
    from a12_recalibration_floor import split, expected_errors_top_k
    rng = np.random.default_rng(7)
    n = 3000
    cb = np.round(rng.random(n), 3); yb = (rng.random(n) < cb).astype(int)
    # pure rescaling: same answers, strictly monotone map of the confidences
    cf = expit(3.0 * logit(np.clip(cb, 1e-4, 1 - 1e-4)))
    r = split(cb, yb, cf, yb, 0.8)
    assert abs(r["not_removable"]) < 1e-12 and abs(r["removable"] - r["total"]) < 1e-12
    # general case: identity holds exactly even with ties and different answers
    cf2 = np.round(np.clip(cb + rng.normal(0.1, 0.1, n), 0, 1), 1); yf = (rng.random(n) < 0.62).astype(int)
    r2 = split(cb, yb, cf2, yf, 0.8)
    assert abs(r2["removable"] + r2["not_removable"] - r2["total"]) < 1e-12
    # expected errors with ties: three items tied, one wrong, take 2 -> 2/3 error expected
    assert abs(expected_errors_top_k([0.9, 0.9, 0.9, 0.5], [1, 0, 0, 1], 2) - 2 / 3) < 1e-12


def test_a12_runs(fake):
    tmp, root = fake
    out, _ = run("a12_recalibration_floor.py", tmp, root)
    d = pd.read_csv(out / "a12_summary.csv")
    assert (d.removable_share.dropna() >= -0.5).all() and len(d) == 3
