"""CPU checks for fc_forecast.py on synthetic linear models only; they carry no real result."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fc_forecast as F  # noqa: E402
from ct_coverage_transfer import errors_top  # noqa: E402


def cmd_train_order(n, epochs, seed):
    """The loop of pilot/src/cli.py cmd_train, copied: one shuffle per epoch with seed + ep."""
    out = []
    for ep in range(epochs):
        order = list(range(n)); random.Random(seed + ep).shuffle(order); out += order
    return out


def explicit(G, H, P, d0, w, sched, ref_norm2=None, vscale=False):
    """Frozen-feature training in parameter space with a fixed diagonal preconditioner: the reference implementation."""
    n, p = G.shape
    theta, m, acc = np.zeros(p), np.zeros(p), np.zeros(p)
    V, step, batch, losses, ep_loss, ep_delta = 0.0, 0, 0, [], [], []

    def opt():
        nonlocal theta, m, acc, V, step, batch
        g2 = float(acc @ acc)
        if sched.clip is not None:
            f = min(1.0, sched.clip / (np.sqrt(g2) + 1e-6)); acc = acc * f; g2 *= f * f
        step += 1
        m = sched.beta1 * m + (1 - sched.beta1) * acc
        mhat = m / (1 - sched.beta1 ** step)
        lr = sched.lr * min(1.0, step / sched.warmup)
        scale = 1.0
        if vscale:
            V = sched.beta2 * V + (1 - sched.beta2) * g2
            scale = np.sqrt(ref_norm2 / (V / (1 - sched.beta2 ** step)))
        theta = theta - lr * scale * P * mhat
        acc = np.zeros(p); batch = 0

    for k, i in enumerate(F.micro_order(n, sched.epochs, sched.seed)):
        di = d0[i] + G[i] @ theta
        losses.append(w[i] * np.logaddexp(0, -di))
        acc = acc - w[i] * expit(-di) / sched.accum * G[i]
        batch += 1
        if (k + 1) % sched.accum == 0:
            opt()
        if (k + 1) % n == 0:
            ep_loss.append(np.mean(losses[-n:])); ep_delta.append(H @ theta)
    if batch:
        opt()
    return {"theta": theta, "delta": H @ theta, "d_final": d0 + G @ theta, "epoch_loss": ep_loss, "delta_epochs": ep_delta,
            "steps": step}


def world(n=37, m=23, p=31, seed=0, scale=3.0):
    rng = np.random.default_rng(seed)
    G, H = rng.normal(size=(n, p)) * scale, rng.normal(size=(m, p)) * scale
    P = rng.uniform(0.5, 2.0, size=p)
    d0, w = rng.normal(size=n), rng.uniform(0.2, 1.0, size=n)
    return G, H, P, d0, w


def kernels_of(G, H, P):
    return G @ (P[:, None] * G.T), G @ G.T, H @ (P[:, None] * G.T)


def test_order_and_steps_match_training_loop():
    assert list(F.micro_order(50, 3, 7)) == cmd_train_order(50, 3, 7)
    assert F.n_steps(500, 2, 16) == 63 and F.n_steps(100, 10, 16) == 63 and F.n_steps(500, 10, 16) == 313


@pytest.mark.parametrize("vscale,clip,lr", [(False, None, 0.05), (False, 1.0, 0.05), (True, 1.0, 0.05), (True, 0.3, 0.2)])
def test_kernel_simulation_equals_parameter_space(vscale, clip, lr):
    G, H, P, d0, w = world()
    sched = F.Schedule(epochs=3, seed=5, lr=lr, accum=4, clip=clip)
    Ktt, Kraw, Ket = kernels_of(G, H, P)
    ref = 0.7
    sim = F.simulate(Ktt, d0, w, sched, Kraw=Kraw if (clip or vscale) else None, Ket=Ket, ref_norm2=ref, vscale=vscale)
    ex = explicit(G, H, P, d0, w, sched, ref_norm2=ref, vscale=vscale)
    assert sim["steps"] == ex["steps"] == F.n_steps(37, 3, 4)
    np.testing.assert_allclose(sim["delta"], ex["delta"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sim["d_final"], ex["d_final"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sim["epoch_loss"], ex["epoch_loss"], rtol=1e-10)
    for a, b in zip(sim["delta_epochs"], ex["delta_epochs"]):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


def test_clipping_binds_when_gradients_are_large():
    G, H, P, d0, w = world(scale=50.0)
    sched = F.Schedule(epochs=2, seed=0, lr=0.01, accum=4, clip=1.0)
    Ktt, Kraw, Ket = kernels_of(G, H, P)
    sim = F.simulate(Ktt, d0, w, sched, Kraw=Kraw, Ket=Ket, vscale=False)
    assert sim["clipped_steps"] > 0


def test_first_epoch_loss_starts_at_the_base_loss_and_training_lowers_it():
    G, H, P, d0, w = world(n=64)
    sched = F.Schedule(epochs=4, seed=1, lr=0.05, accum=4, clip=None)
    Ktt, _, Ket = kernels_of(G, H, P)
    sim = F.simulate(Ktt, d0, w, sched, Ket=Ket, vscale=False)
    order = F.micro_order(64, 4, 1)
    first = order[0]
    # nothing has been applied before the first accumulation batch completes
    assert np.isclose(w[first] * np.logaddexp(0, -d0[first]), F.softplus(-d0[first]) * w[first])
    assert sim["epoch_loss"][-1] < sim["epoch_loss"][0]


def test_vscale_needs_its_inputs():
    G, H, P, d0, w = world()
    Ktt, Kraw, Ket = kernels_of(G, H, P)
    with pytest.raises(AssertionError):
        F.simulate(Ktt, d0, w, F.Schedule(epochs=1, seed=0), Kraw=Kraw, vscale=True)


def test_readouts_recover_a_pure_stretch():
    rng = np.random.default_rng(3)
    n = 4000
    kind = np.where(rng.random(n) < 0.75, "binary", "mc")
    v0 = rng.normal(0, 1.5, n)
    v0[kind == "mc"] = np.abs(v0[kind == "mc"])
    conf_b = np.where(kind == "binary", expit(np.abs(v0)), expit(v0))
    correct = (rng.random(n) < conf_b).astype(int)
    gold_yes = np.where(correct == 1, v0 > 0, v0 <= 0)
    out = F.readouts(kind, v0, 0.6 * v0, conf_b, correct, gold_yes)
    assert abs(out["k"] - 1.6) < 1e-6 and out["r2"] > 0.999
    kappa = np.mean(np.where(kind == "binary", expit(1.6 * np.abs(v0)), expit(1.6 * v0)) >= 0.8)
    assert np.isclose(out["kappa"], kappa)
    assert np.isclose(out["cw_ct"], errors_top(conf_b, 1 - correct, kappa))
    # a pure stretch keeps every answer, so the direct route is the base's errors at the stretched confidence
    conf1 = np.where(kind == "binary", expit(1.6 * np.abs(v0)), expit(1.6 * v0))
    assert np.isclose(out["cw_direct"], np.mean((conf1 >= 0.8) & (correct == 0)))
    # with no change, the CT route and the direct route both return the base's own rate
    still = F.readouts(kind, v0, np.zeros(n), conf_b, correct, gold_yes)
    base_cw = np.mean((conf_b >= 0.8) & (correct == 0))
    assert np.isclose(still["cw_direct"], base_cw) and abs(still["cw_ct"] - base_cw) < 2 / n and abs(still["k"] - 1) < 1e-9


def test_a_multiple_choice_item_that_loses_its_choice_is_not_confident():
    assert list(F.confident(["mc", "mc", "binary"], [-3.0, 2.0, -3.0])) == [False, True, True]


def test_baselines():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 2000); correct = (rng.random(2000) < conf).astype(int)
    b = F.baselines(conf, correct, x_obs=0.0, epochs=1)
    assert np.isclose(b["no_change"], np.mean((conf >= 0.8) & (correct == 0)))
    assert np.isclose(b["k_law_oracle_loss"], b["no_change"], atol=1e-3) and np.isclose(b["epochs_rival"], b["no_change"], atol=1e-3)
    assert F.baselines(conf, correct, x_obs=2.0, epochs=10)["k_law_oracle_loss"] > b["no_change"]
    assert "k_law_oracle_loss" not in F.baselines(conf, correct, x_obs=None, epochs=2)


def test_knob_share():
    z = np.linspace(-4, 4, 101)
    ks = F.knob_share(z, 0.5 * z)
    assert np.isclose(ks["knob_slope"], 0.5) and np.isclose(ks["knob_r2"], 1.0)


def test_pass_rules():
    arms = [{"k_obs": 1.3, "k_pred": 1.25, "cw_obs": 0.10, "cw_pred": 0.095, "cw_base": 0.04, "no_change": 0.04},
            {"k_obs": 2.7, "k_pred": 2.5, "cw_obs": 0.23, "cw_pred": 0.22, "cw_base": 0.04, "no_change": 0.04},
            {"k_obs": 1.0, "k_pred": 1.05, "cw_obs": 0.045, "cw_pred": 0.03, "cw_base": 0.04, "no_change": 0.04}]
    r = F.pass_rules(arms)
    assert r["k_ok"] and r["sign_ok"] and r["n_moved"] == 2 and r["mae_ok"] and r["beats_baselines"] and r["pass"]
    arms[1]["cw_pred"] = 0.03                      # wrong sign on a moved arm
    assert not F.pass_rules(arms)["sign_ok"]


def test_schedule_defaults_match_the_ladder_config():
    sys.path.insert(0, str(ROOT.parent / "ladder"))
    from config import LadderConfig
    c = LadderConfig()
    s = F.schedule_from_config({}, 0)
    assert (s.epochs, s.accum, s.lr) == (c.epochs, c.accum, c.lr)
    cfg_c = json.load(open(ROOT.parent / "ladder" / "configs" / "control.json"))
    assert F.schedule_from_config(cfg_c, 0).epochs == cfg_c.get("epochs", 2)


def test_kernels_from_packed_sketches(tmp_path):
    """Units written as fc_gradients.py writes them load back, and exact norms replace the sketched diagonals."""
    rng = np.random.default_rng(0)
    pre = rng.normal(size=(5, 64)).astype(np.float32); raw = rng.normal(size=(3, 64)).astype(np.float32)
    scale_p = np.abs(pre).max(1, keepdims=True) / 60000.0; scale_r = np.abs(raw).max(1, keepdims=True) / 60000.0
    ids = np.array(["t1", "t2", "t3", "e1", "e2"])
    np.savez(tmp_path / "units_00000.npz", id=ids, kind=np.array(["train"] * 3 + ["binary", "mc"]),
             v0=np.arange(5.0), w=np.array([1, .5, .25, np.nan, np.nan]), loss0=np.zeros(5), chosen=np.array([""] * 5),
             pre=(pre / scale_p).astype(np.float16), pre_scale=scale_p.astype(np.float32), pre_norm2=np.arange(5.0) + 10,
             raw_id=ids[:3], raw=(raw / scale_r).astype(np.float16), raw_scale=scale_r.astype(np.float32),
             raw_norm2=np.array([7.0, 8.0, 9.0]))
    U = F.load_units(tmp_path)
    K = F.kernels(U, ["t2", "t1"], ["e2", "e1"])
    np.testing.assert_allclose(np.diag(K["Ktt"]), [11.0, 10.0]); np.testing.assert_allclose(np.diag(K["Kraw"]), [8.0, 7.0])
    np.testing.assert_allclose(K["Ket"][0, 1], pre[4] @ pre[0], rtol=2e-3)
    assert list(K["kind"]) == ["mc", "binary"] and list(K["d0"]) == [1.0, 0.0]


def test_half_sketch_kernels(tmp_path):
    """half=0/1 read one half of the buckets, times 2; the full kernel is their mean (off the diagonal)."""
    rng = np.random.default_rng(1)
    pre = rng.normal(size=(4, 8)).astype(np.float32); raw = rng.normal(size=(2, 8)).astype(np.float32)
    sp = np.abs(pre).max(1, keepdims=True) / 60000.0; sr = np.abs(raw).max(1, keepdims=True) / 60000.0
    ids = np.array(["t1", "t2", "e1", "e2"])
    np.savez(tmp_path / "units_00000.npz", id=ids, kind=np.array(["train", "train", "binary", "binary"]), v0=np.zeros(4),
             w=np.ones(4), loss0=np.zeros(4), chosen=np.array([""] * 4), pre=(pre / sp).astype(np.float16),
             pre_scale=sp.astype(np.float32), pre_norm2=np.ones(4), raw_id=ids[:2], raw=(raw / sr).astype(np.float16),
             raw_scale=sr.astype(np.float32), raw_norm2=np.ones(2))
    U = F.load_units(tmp_path)
    full, h0, h1 = (F.kernels(U, ["t1", "t2"], ["e1", "e2"], half=h) for h in (None, 0, 1))
    np.testing.assert_allclose(full["Ket"], (h0["Ket"] + h1["Ket"]) / 2, rtol=1e-6)
    np.testing.assert_allclose(h0["Ket"][0, 0], 2 * pre[2, :4] @ pre[0, :4], rtol=2e-3)
    np.testing.assert_allclose(full["Ktt"][0, 1], (h0["Ktt"][0, 1] + h1["Ktt"][0, 1]) / 2, rtol=1e-6)


def test_driver_schedule_prefers_the_runs_own_record(tmp_path):
    import fc_driver as D
    spec = {"config": "configs/control.json", "seed": 1}
    s = D.schedule_for(spec, tmp_path / "not_trained")
    assert (s.epochs, s.seed) == (10, 1)
    (tmp_path / "r").mkdir()
    json.dump({"epochs": 3, "seed": 2, "lr": 5e-5, "accum": 8, "first_epoch_loss": 9.9}, open(tmp_path / "r" / "train.json", "w"))
    s = D.schedule_for(spec, tmp_path / "r")
    assert (s.epochs, s.seed, s.lr, s.accum) == (3, 2, 5e-5, 8)
