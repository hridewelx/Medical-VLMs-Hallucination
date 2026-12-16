"""Offline CPU tests for fc_gradients.py on the tiny random Qwen2.5-VL (tiny_qwen.py). No GPU, no download, no real result.

The forecast is only as good as its units, so these check them against the code the runs actually use:
- a training unit's w * softplus(-d) equals the HF training loss, and its gradient equals the loss gradient at B = 0;
- d and a battery unit's value change, to first order, by <gradient, step> when B moves (the linearisation);
- a battery unit reads the same masses as E0's instrument (answer-token sets and first-step logits);
- the count sketch keeps inner products, the preconditioner is well formed, and packing is near lossless.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.common import build_inputs, seed_everything      # conftest.py puts pilot/ on sys.path
from src.cli import wrap_lora
import fc_gradients as FG
from tiny_qwen import make_tiny

IMG = Image.new("RGB", (64, 64), "gray")


@pytest.fixture(scope="module")
def tiny():
    model, proc = make_tiny(0)
    seed_everything(0)
    model = wrap_lora(model, 4)
    model.eval()
    params = FG.b_params(model)
    return model, proc, params


def set_b(params, vecs, eps):
    with torch.no_grad():
        for (_, p), v in zip(params, vecs):
            p.copy_(eps * v)


def test_only_b_trains_and_starts_at_zero(tiny):
    model, _, params = tiny
    assert all("lora_B" in n for n, _ in params)
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_B" not in n)
    assert [n for n, _ in params] == sorted(n for n, _ in params)


@pytest.mark.parametrize("answer", ["yes", "left lung"])
def test_training_unit_is_the_training_loss(tiny, answer):
    model, proc, params = tiny
    batch = build_inputs(proc, IMG, "is there a fracture", answer)
    d, w, loss = FG.train_value(model, batch)
    hf = model(**batch).loss
    assert abs(w * float(torch.nn.functional.softplus(-d)) - float(hf)) < 1e-5
    assert abs(loss - float(hf)) < 1e-5
    n_sup = int((batch["labels"][0, 1:] != -100).sum())
    assert np.isclose(w, 1.0 / n_sup)
    g_d = FG.grads(d, params)
    g_hf = FG.grads(model(**batch).loss, params)
    coef = -w * float(torch.sigmoid(-d))
    for a, b in zip(g_hf, g_d):
        torch.testing.assert_close(a, coef * b, rtol=1e-4, atol=1e-7)


def first_order_check(value_fn, params):
    """value(eps V) - value(0) against eps <grad, V>, at two step sizes: the error must shrink like eps^2."""
    v0, g = value_fn()
    gen = torch.Generator().manual_seed(1)
    vecs = [torch.randn(p.shape, generator=gen) for _, p in params]
    lin = sum(float((a * b).sum()) for a, b in zip(g, vecs))
    errs = []
    try:
        for eps in (4e-3, 2e-3, 1e-3):
            set_b(params, vecs, eps)
            with torch.no_grad():
                v1, _ = value_fn(grad=False)
            errs.append(abs((v1 - v0) - eps * lin))
    finally:
        set_b(params, vecs, 0.0)                          # never leave B perturbed for the next test
    assert errs[-1] <= 0.1 * abs(1e-3 * lin)              # first order holds at a small step
    assert errs[2] < 0.5 * errs[1] < 0.25 * errs[0]       # and the remainder shrinks like eps^2


def test_training_unit_linearises(tiny):
    model, proc, params = tiny
    batch = build_inputs(proc, IMG, "what organ is shown", "left lung")

    def value(grad=True):
        d, _, _ = FG.train_value(model, batch)
        return float(d), (FG.grads(d, params) if grad else None)
    first_order_check(value, params)


def binary_item():
    return {"uid": "b1", "question_type": "binary", "question": "is there a fracture"}


def mc_item():
    return {"uid": "m1", "question_type": "mc", "question": "what organ is shown", "options": {"A": "liver", "B": "lung", "C": "heart"}}


@pytest.mark.parametrize("it", [binary_item(), mc_item()])
def test_battery_unit_reads_the_instrument(tiny, it):
    model, proc, params = tiny
    lbl = FG.label_ids(proc.tokenizer)
    enc = FG.eval_inputs(proc, it, IMG)
    v, chosen = FG.eval_value(model, enc, it, lbl)
    with torch.no_grad():                                     # E0's path: the first generated step's logits
        out = model.generate(**enc, max_new_tokens=1, do_sample=False, output_logits=True, return_dict_in_generate=True)
    lp0 = torch.log_softmax(out.logits[0][0].float(), -1)
    labels = ["yes", "no"] if it["question_type"] == "binary" else sorted(it["options"])
    mass = {l: float(lp0[lbl[l]].exp().sum()) for l in labels}
    pc = max(mass, key=mass.get)
    conf_norm = mass[pc] / sum(mass.values())
    assert chosen == pc
    if it["question_type"] == "binary":
        assert np.isclose(float(v), np.log(mass["yes"]) - np.log(mass["no"]), atol=1e-4)
    else:
        assert np.isclose(float(v), np.log(conf_norm) - np.log(1 - conf_norm), atol=1e-4)


def test_battery_unit_linearises(tiny):
    model, proc, params = tiny
    lbl = FG.label_ids(proc.tokenizer)
    it = binary_item()
    enc = FG.eval_inputs(proc, it, IMG)

    def value(grad=True):
        v, _ = FG.eval_value(model, enc, it, lbl)
        return float(v), (FG.grads(v, params) if grad else None)
    first_order_check(value, params)


def test_label_ids_match_e0():
    from e0.model import Runner
    _, proc = make_tiny(0)
    assert FG.label_ids(proc.tokenizer) == Runner._label_ids(SimpleNamespace(tok=proc.tokenizer), FG.LABELS)


def test_count_sketch_keeps_inner_products_and_is_seeded():
    gen = torch.Generator().manual_seed(0)
    a = [torch.randn(300, generator=gen), torch.randn(40, 5, generator=gen)]
    b = [x + 0.5 * torch.randn(x.shape, generator=gen) for x in a]
    sk = FG.CountSketch([300, 200], dim=2 ** 14, seed=3)
    exact = sum(float((x * y).sum()) for x, y in zip(a, b))
    assert abs(float(sk(a) @ sk(b)) - exact) < 0.05 * abs(exact)
    sk2 = FG.CountSketch([300, 200], dim=2 ** 14, seed=3)
    assert torch.equal(sk(a), sk2(a))
    scales = [torch.full((300,), 2.0), torch.full((40, 5), 3.0)]
    torch.testing.assert_close(sk(a, scales), sk([2.0 * a[0], 3.0 * a[1]]))


def test_preconditioner_is_well_formed(tiny):
    model, proc, params = tiny
    qa = [("is there a fracture", "yes"), ("is the liver normal", "no"), ("what organ is shown", "lung"),
          ("is there a fracture", "no"), ("what organ is shown", "left lung")]
    batches = [build_inputs(proc, IMG, q, a) for q, a in qa]
    pre = FG.preconditioner(model, params, batches, accum=2)
    assert pre["n_batches"] == 2 and pre["ref_norm2"] > 0 and 0 <= pre["floored_share"] <= 1
    assert [s.shape for s in pre["sqrt_p"]] == [p.shape for _, p in params]
    assert all(bool(torch.isfinite(s).all()) and bool((s > 0).all()) for s in pre["sqrt_p"])


def test_pack_roundtrip():
    x = np.random.default_rng(0).normal(size=(4, 1000)).astype(np.float32) * np.array([[1e-6], [1.0], [1e3], [0.0]])
    v, s = FG.pack(x)
    back = FG.unpack(v, s)
    for i in range(3):
        assert np.max(np.abs(back[i] - x[i])) <= 1e-3 * np.max(np.abs(x[i]))
    assert not back[3].any()


def test_sketched_chain_matches_exact_frozen_feature_training(tiny, tmp_path):
    """Units sketched, packed, saved and reloaded as the driver does give the same forecast as frozen-feature training
    run with the exact gradient vectors (the tiny model has far fewer B-parameters than sketch buckets)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis_code"))
    import fc_forecast as F
    model, proc, params = tiny
    qa = [("is there a fracture", "yes"), ("is the liver normal", "no"), ("what organ is shown", "lung"),
          ("is there a fracture", "no"), ("what organ is shown", "left lung"), ("is the heart normal", "yes")]
    pre = FG.preconditioner(model, params, [build_inputs(proc, IMG, q, a) for q, a in qa], accum=2)
    sk = FG.CountSketch([p.numel() for _, p in params], dim=2 ** 20)
    recs, G, H, d0, w = [], [], [], [], []
    for k, (q, a) in enumerate(qa):
        d, wk, _ = FG.train_value(model, build_inputs(proc, IMG, q, a))
        g = FG.grads(d, params)
        r = FG.sketch_unit(sk, g, pre["sqrt_p"], raw=True); r.update(id=f"t{k}", kind="train", v0=float(d), w=wk)
        recs.append(r); G.append(torch.cat([x.reshape(-1) for x in g]).numpy()); d0.append(float(d)); w.append(wk)
    lbl = FG.label_ids(proc.tokenizer)
    for k, it in enumerate([binary_item(), mc_item()]):
        v, _ = FG.eval_value(model, FG.eval_inputs(proc, it, IMG), it, lbl)
        g = FG.grads(v, params)
        r = FG.sketch_unit(sk, g, pre["sqrt_p"], raw=False); r.update(id=f"e{k}", kind=["binary", "mc"][k], v0=float(v), w=np.nan)
        recs.append(r); H.append(torch.cat([x.reshape(-1) for x in g]).numpy())
    pv, ps_ = FG.pack(np.stack([r["pre"] for r in recs])); rv, rs = FG.pack(np.stack([r["raw"] for r in recs[:6]]))
    np.savez(tmp_path / "units_00000.npz", id=np.array([r["id"] for r in recs]), kind=np.array([r["kind"] for r in recs]),
             v0=np.array([r["v0"] for r in recs]), w=np.array([r["w"] for r in recs]), loss0=np.zeros(8),
             chosen=np.array([""] * 8), pre=pv, pre_scale=ps_, pre_norm2=np.array([r["pre_norm2"] for r in recs]),
             raw_id=np.array([r["id"] for r in recs[:6]]), raw=rv, raw_scale=rs, raw_norm2=np.array([r["raw_norm2"] for r in recs[:6]]))
    K = F.kernels(F.load_units(tmp_path), [f"t{k}" for k in range(6)], ["e0", "e1"])
    P = torch.cat([s.reshape(-1) for s in pre["sqrt_p"]]).numpy().astype(np.float64) ** 2
    G, H = np.stack(G).astype(np.float64), np.stack(H).astype(np.float64)
    np.testing.assert_allclose(K["Ktt"], G @ (P[:, None] * G.T), rtol=0.05, atol=1e-3 * np.abs(K["Ktt"]).max())
    sched = F.Schedule(epochs=3, seed=0, lr=1e-3, accum=2)
    sim = F.simulate(K["Ktt"], K["d0"], K["w"], sched, Kraw=K["Kraw"], Ket=K["Ket"], ref_norm2=pre["ref_norm2"])
    Kx = (G @ (P[:, None] * G.T), G @ G.T, H @ (P[:, None] * G.T))
    ex = F.simulate(Kx[0], np.array(d0), np.array(w), sched, Kraw=Kx[1], Ket=Kx[2], ref_norm2=pre["ref_norm2"])
    # plumbing errors (ids, scales, order, packing) would be gross; what remains is sketch noise, which cancellation
    # inside one eval unit's sum can magnify relative to that unit, so both checks are scaled to the whole quantity
    np.testing.assert_allclose(K["Ket"], Kx[2], atol=0.01 * np.abs(Kx[2]).max())
    np.testing.assert_allclose(sim["delta"], ex["delta"], atol=0.03 * np.abs(ex["delta"]).max())
    np.testing.assert_allclose(sim["epoch_loss"], ex["epoch_loss"], rtol=0.01)
