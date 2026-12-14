"""CPU checks for k_sharpening.py on synthetic predictions only (tests/synth.py); they carry no real result."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import k_sharpening as K  # noqa: E402
from common import run_name  # noqa: E402
from synth import make_battery, run_from_latent  # noqa: E402

BETA_TRUE, L1 = 0.6, 1.5


@pytest.fixture(scope="module")
def bat():
    return make_battery()


def k_of_loss(le):
    return 1 + BETA_TRUE * np.log(L1 / le)


def write_run(d: Path, df: pd.DataFrame, train: dict | None = None):
    (d / "eval").mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "eval" / "predictions.csv", index=False)
    if train is not None:
        (d / "train.json").write_text(json.dumps(train))


def make_tree(tmp: Path, bat, held_k_from_loss=True):
    """A synthetic repository: base, EPG/LSG grids, held-out arms, D2 runs and an all-multiple-choice E1 set."""
    P = K.Paths(ladder=tmp / "ladder", e0=tmp / "e0", e1=tmp / "e1", out=tmp / "out")
    for model in ["qwen25vl_3b", *K.D2_MODELS, "internvl35_2b"]:
        (P.e0 / model).mkdir(parents=True, exist_ok=True)
        run_from_latent(bat, 1.0).to_csv(P.e0 / model / "predictions.csv", index=False)
    q = P.ladder / "qwen25vl_3b"
    # EPG: losses fall with epochs, k follows Eq. 2 exactly; LSG: losses floor out and k stays flat
    # kept above 0.1 so that k stays below about 2.7 and no synthetic confidence reaches the logit clip
    epg_losses = [L1, 0.9, 0.5, 0.3, 0.2, 0.16, 0.13, 0.12, 0.11, 0.1]
    for s, run in enumerate(K.EPG_RUNS):
        tr = {"rung": run, "epochs": 10, "first_epoch_loss": L1, "last_epoch_loss": epg_losses[-1], "epoch_losses": epg_losses}
        for e in K.EPG_EPOCHS:
            df = run_from_latent(bat, k_of_loss(epg_losses[e - 1]))
            d = q / run if e == 10 else q / run / "checkpoints" / f"ep{e}"
            write_run(d, df, tr if e == 10 else None)
    for s, run in enumerate(K.LSG_RUNS):
        tr = {"rung": run, "epochs": 10, "first_epoch_loss": L1, "last_epoch_loss": 0.6, "epoch_losses": [L1] + [0.6] * 9}
        for e in K.LSG_EPOCHS:
            d = q / run if e == 10 else q / run / "checkpoints" / f"ep{e}"
            write_run(d, run_from_latent(bat, 1.1), tr if e == 10 else None)
    rng = np.random.default_rng(0)
    for i, (arm, n) in enumerate(K.HELD_OUT.items()):
        for s in range(n):
            epochs = 1 if arm == "S1000" else 2
            le = L1 if epochs == 1 else float(rng.uniform(0.1, 1.4))
            k = k_of_loss(le) if held_k_from_loss else float(rng.uniform(1.0, 2.6))
            write_run(q / run_name(arm, s), run_from_latent(bat, k),
                      {"rung": run_name(arm, s), "epochs": epochs, "first_epoch_loss": L1,
                       "last_epoch_loss": L1 if epochs == 1 else le})
    for arm, n in K.P4_ARMS.items():
        for s in range(n):
            if not (q / run_name(arm, s) / "eval").exists():
                write_run(q / run_name(arm, s), run_from_latent(bat, 1.8 if arm == "R2" else 2.6),
                          {"rung": run_name(arm, s), "epochs": 2, "first_epoch_loss": L1, "last_epoch_loss": 0.9})
    for model in K.D2_MODELS:
        for arm in ("R2", "C"):
            for s in range(3):
                write_run(P.ladder / model / run_name(arm, s), run_from_latent(bat, 1.5 if arm == "R2" else 2.4),
                          {"rung": run_name(arm, s), "epochs": 2 if arm == "R2" else 10, "first_epoch_loss": L1,
                           "last_epoch_loss": 0.9 if arm == "R2" else 0.05})
    e1 = make_battery(n_images=30, seed=3).assign(question_type="multi-choice")
    (P.e1 / "R0").mkdir(parents=True)
    run_from_latent(e1, 1.0).to_csv(P.e1 / "R0" / "predictions.csv", index=False)
    for rt in K.E1_RETRAIN.values():
        (P.e1 / rt).mkdir(parents=True)
        run_from_latent(e1, 2.0).to_csv(P.e1 / rt / "predictions.csv", index=False)
    return P


def test_eq1_recovers_k_and_b(bat):
    base, ft = run_from_latent(bat, 1.0), run_from_latent(bat, 2.0, 0.3)
    fit = K.eq1_fit(base, ft)
    assert fit["k"] == pytest.approx(2.0, abs=1e-6) and fit["b"] == pytest.approx(0.3, abs=1e-6)
    assert fit["r2"] == pytest.approx(1.0) and fit["n_binary"] == int((bat.question_type == "binary").sum())


def test_eq3_is_exact_on_binary_items_when_eq1_holds_with_b0(bat):
    base = run_from_latent(bat, 1.0)
    for k in (1.0, 1.4, 2.2):
        ft = run_from_latent(bat, k)
        assert K.cw_hat(base, k) == pytest.approx(K.cw_observed(ft))


def test_x_of_uses_the_right_epoch():
    tr = {"rung": "X", "epochs": 10, "first_epoch_loss": 1.5, "last_epoch_loss": 0.05, "epoch_losses": [1.5, 0.9] + [0.5] * 7 + [0.05]}
    assert K.x_of(tr) == pytest.approx(np.log(30))
    assert K.x_of(tr, 10) == pytest.approx(np.log(30))
    assert K.x_of(tr, 2) == pytest.approx(np.log(1.5 / 0.9))
    assert K.x_of(tr, 1) == 0.0
    with pytest.raises(KeyError, match="epoch_losses"):
        K.x_of({"epochs": 10, "first_epoch_loss": 1.5, "last_epoch_loss": 0.05}, 3)


def test_fit_through_origin():
    x = np.array([0.0, 0.5, 1.0, 3.0])
    assert K.fit_through_origin(x, 0.7 * x) == pytest.approx(0.7)


def test_labelfree_fix_restores_the_base_scale_on_binary_items(bat):
    base, ft = run_from_latent(bat, 1.0), run_from_latent(bat, 2.5)
    r = K.labelfree_fix(base, ft)
    assert r["k_hat_fold0"] == pytest.approx(2.5, abs=1e-6) and r["k_hat_fold1"] == pytest.approx(2.5, abs=1e-6)
    m = K.paired(base, ft)
    is_bin = K.binary_mask(m)
    assert np.allclose(r["conf_fixed"][is_bin], m.conf_norm_b.to_numpy()[is_bin], atol=1e-9)
    assert r["cw_ft"] > r["cw_base"]


def test_folds_are_stable_and_roughly_balanced(bat):
    f1, f2 = K.fold_of(bat.image_key), K.fold_of(bat.image_key)
    assert (f1 == f2).all() and 0.3 < f1.mean() < 0.7
    assert len(set(zip(bat.image_key, f1))) == bat.image_key.nunique()      # one fold per image


def test_verdicts():
    arms = pd.DataFrame({"arm": list(K.HELD_OUT), "k_obs": [2.0] * 12, "k_pred": [2.0] * 10 + [3.0, 3.0]})
    assert K.p1_verdict(arms)["pass"]
    arms.loc[arms.arm == "C", "k_pred"] = 3.0
    assert not K.p1_verdict(arms)["pass"]                                    # C must be within tolerance
    arms2 = pd.DataFrame({"arm": list(K.HELD_OUT), "k_obs": [2.0] * 12, "k_pred": [2.0] * 9 + [3.0] * 3})
    assert K.p1_verdict(arms2)["n_within"] == 9 and not K.p1_verdict(arms2)["pass"]      # 9 of 12 is not enough
    cw = pd.DataFrame({"cw_obs": np.linspace(0.03, 0.25, 12)})
    assert K.p2_verdict(cw.assign(cw_pred=cw.cw_obs + 0.019))["pass"]
    assert not K.p2_verdict(cw.assign(cw_pred=cw.cw_obs + 0.021))["pass"]
    assert K.p3_verdict(0.2, 1.0)["pass"] and not K.p3_verdict(0.6, 1.0)["pass"] and not K.p3_verdict(-0.1, 0.0)["pass"]


def test_fit_refuses_before_the_grid_is_evaluated(tmp_path):
    with pytest.raises(SystemExit, match="wait for every EPG and LSG run"):
        K.run_fit(K.Paths(ladder=tmp_path / "l", e0=tmp_path / "e0", e1=tmp_path / "e1", out=tmp_path / "o"))


def test_fit_end_to_end_recovers_the_synthetic_truth(tmp_path, bat):
    P = make_tree(tmp_path, bat)
    out = K.run_fit(P)
    assert out["beta"] == pytest.approx(BETA_TRUE, abs=1e-6)
    assert out["P1"]["pass"] and out["P1"]["n_within"] == 12
    assert out["P2"]["pass"] and out["P2"]["mae"] < 1e-9
    assert out["P3"]["pass"] and out["P3"]["dk_lsg"] == pytest.approx(0.0, abs=1e-6)
    assert out["loss_budget"]["x_star"] > 0
    assert out["secondary_4"]["internvl35_2b"] == "EPGI not evaluated yet"
    assert (P.out / "heldout_arms.csv").exists() and (P.out / "fit_summary.json").exists()


def test_fit_fails_when_k_does_not_follow_the_loss(tmp_path, bat):
    out = K.run_fit(make_tree(tmp_path, bat, held_k_from_loss=False))
    assert not out["P1"]["pass"]


def test_p4_end_to_end_and_the_om7_direction_that_cannot_run(tmp_path, bat):
    out = K.run_p4(make_tree(tmp_path, bat))
    assert out["P4"]["pass"] and out["P4"]["share_R2"] >= 0.70
    cd = out["cross_dataset"]
    assert cd["om7_binary_items"] == 0 and cd["om7_to_battery"].startswith("not run")
    assert {r["arm"] for r in cd["battery_to_om7_arms"]} == {"R2", "C"}
    assert {(r["model"], r["arm"]) for r in out["arms"]} >= {("internvl35_2b", "C"), ("qwen3vl_2b", "R2")}
