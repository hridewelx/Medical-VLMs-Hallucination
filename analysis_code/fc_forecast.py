"""FC: forecast, before training, how a LoRA fine-tune moves the battery's confidences.

Training is linearised in the LoRA B matrices at B = 0, with a fixed diagonal preconditioner P in place of Adam's, so it
runs on kernels of per-item gradients (ladder/fc_gradients.py): K_tt = g_i . P g_i', K_et = h_j . P g_i.
Units: d_i, the log-odds of a training item's supervised span; z_j = log mass(yes) - log mass(no) for a binary battery
item; u_j, the base's choice against the other options, for multiple choice.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLIP  # noqa: E402
from ct_coverage_transfer import errors_top  # noqa: E402

TAU = 0.8
BETA_K = 0.395  # PREREG_NOTE_K_SHARPENING.md section 11
BETA_E = 0.735  # passes-only rival, k = 1 + beta_E ln E


@dataclass(frozen=True)
class Schedule:
    epochs: int
    seed: int
    lr: float = 1e-4
    accum: int = 16
    warmup: int = 2
    beta1: float = 0.9
    beta2: float = 0.999
    clip: float | None = 1.0


def micro_order(n: int, epochs: int, seed: int) -> np.ndarray:
    """Item indices in micro-step order, shuffled as in pilot cmd_train."""
    out = []
    for ep in range(epochs):
        order = list(range(n))
        random.Random(seed + ep).shuffle(order)
        out.extend(order)
    return np.asarray(out, dtype=int)


def n_steps(n: int, epochs: int, accum: int) -> int:
    """Full optimizer steps plus the final partial one."""
    return -(-n * epochs // accum)


def softplus(x):
    return np.logaddexp(0.0, x)


def simulate(Ktt, d0, w, sched: Schedule, Kraw=None, Ket=None, ref_norm2: float | None = None,
             vscale: bool = True, order=None, epoch_eval: bool = True) -> dict:
    """Simulate the linearised schedule.

    Returns the coefficients C, each eval unit's change at the end (`delta`) and per epoch (`delta_epochs`), and epoch losses.
    Clipping and vscale need Kraw; vscale also needs ref_norm2, the mean squared norm of P's reference gradients."""
    Ktt = np.asarray(Ktt, float); d0 = np.asarray(d0, float); w = np.asarray(w, float)
    n = len(d0)
    assert Ktt.shape == (n, n) and w.shape == (n,)
    if vscale:
        assert Kraw is not None and ref_norm2 is not None and ref_norm2 > 0, "vscale needs Kraw and ref_norm2"
    order = micro_order(n, sched.epochs, sched.seed) if order is None else np.asarray(order, int)
    C = np.zeros(n); M = np.zeros(n); a = np.zeros(n)
    V, step, clipped, batch = 0.0, 0, 0, []
    losses, epoch_loss, delta_epochs = [], [], []

    def opt_step():
        nonlocal V, step, clipped, batch
        idx = np.array(sorted(set(batch)), dtype=int)
        g2 = None
        if Kraw is not None:
            g2 = float(a[idx] @ np.asarray(Kraw)[np.ix_(idx, idx)] @ a[idx])
            if sched.clip is not None:
                f = min(1.0, sched.clip / (np.sqrt(max(g2, 0.0)) + 1e-6))  # as torch clip_grad_norm_
                if f < 1.0:
                    clipped += 1
                a[idx] *= f; g2 *= f * f
        step += 1
        M[:] *= sched.beta1
        M[idx] += (1 - sched.beta1) * a[idx]
        mhat = M / (1 - sched.beta1 ** step)
        lr = sched.lr * min(1.0, step / sched.warmup)  # 2-step warmup
        scale = 1.0
        if vscale:
            V = sched.beta2 * V + (1 - sched.beta2) * g2
            vhat = V / (1 - sched.beta2 ** step)
            scale = float(np.sqrt(ref_norm2 / vhat)) if vhat > 0 else 1.0
        C[:] -= lr * scale * mhat
        a[idx] = 0.0
        batch = []

    for m, i in enumerate(order):
        di = d0[i] + Ktt[i] @ C
        losses.append(w[i] * softplus(-di))
        a[i] += -w[i] * expit(-di) / sched.accum  # gradient of loss / accum
        batch.append(i)
        if (m + 1) % sched.accum == 0:
            opt_step()
        if (m + 1) % n == 0:  # end of epoch
            epoch_loss.append(float(np.mean(losses[-n:])))
            if Ket is not None and epoch_eval:
                delta_epochs.append(np.asarray(Ket) @ C)
    if batch:  # final partial step
        opt_step()
    return {"C": C.copy(), "delta": None if Ket is None else np.asarray(Ket) @ C, "delta_epochs": delta_epochs,
            "epoch_loss": epoch_loss, "d_final": d0 + Ktt @ C, "steps": step, "clipped_steps": clipped}


# readouts
def clip_logit(v) -> np.ndarray:
    """A log-odds clipped as in common.signed_logit_yes."""
    return logit(np.clip(expit(np.asarray(v, float)), CLIP, 1 - CLIP))


def slope_k(z0, z1) -> dict:
    """OLS slope of the fine-tuned on the base log-odds over binary items."""
    zb, zf = clip_logit(z0), clip_logit(z1)
    k, b = np.polyfit(zb, zf, 1)
    resid = zf - (k * zb + b)
    r2 = 1 - resid.var() / zf.var() if zf.var() > 0 else float("nan")
    return {"k": float(k), "b": float(b), "r2": float(r2)}


def confident(kind, v, tau: float = TAU) -> np.ndarray:
    """Confidence >= tau after the change. A multiple-choice item that drops below one half counts as not confident."""
    kind, v = np.asarray(kind), np.asarray(v, float)
    conf = np.where(kind == "binary", expit(np.abs(v)), expit(v))
    return conf >= tau


def readouts(kind, v0, delta, conf_b, correct_b, gold_yes=None, tau: float = TAU) -> dict:
    """Forecast kappa, cw_ct (E_b at kappa), cw_direct (confident and wrong) and the slope fit k, b, r2.

    v0 and delta are the units' base values and changes; conf_b and correct_b are the base's committed columns."""
    kind = np.asarray(kind); v0 = np.asarray(v0, float); v1 = v0 + np.asarray(delta, float)
    conf_b = np.asarray(conf_b, float); wrong_b = 1 - np.asarray(correct_b, int)
    conf1 = confident(kind, v1, tau)
    kappa = float(conf1.mean())
    out = {"kappa": kappa, "kappa_base": float(np.mean(conf_b >= tau)), "cw_ct": errors_top(conf_b, wrong_b, kappa)}
    bin_ = kind == "binary"
    if gold_yes is not None:
        gy = np.asarray(gold_yes)
        wrong1 = wrong_b.copy()
        wrong1[bin_] = ((v1[bin_] > 0) != gy[bin_].astype(bool)).astype(int)
        out["cw_direct"] = float(np.mean(conf1 & (wrong1 == 1)))
    out.update(slope_k(v0[bin_], v1[bin_]))
    return out


# baselines (all items, tau = 0.8)
def eq3_all(conf_b, correct_b, k: float, tau: float = TAU) -> float:
    """Base wrong answers with confidence log-odds multiplied by k."""
    u = logit(np.clip(np.asarray(conf_b, float), CLIP, 1 - CLIP))
    return float(np.mean((np.asarray(correct_b, int) == 0) & (expit(k * u) >= tau)))


def baselines(conf_b, correct_b, x_obs: float | None, epochs: int, tau: float = TAU) -> dict:
    """Registered comparators: no change, K's law with the observed loss ratio, and the passes-only rival."""
    conf_b, correct_b = np.asarray(conf_b, float), np.asarray(correct_b, int)
    out = {"no_change": float(np.mean((conf_b >= tau) & (correct_b == 0))),
           "epochs_rival": eq3_all(conf_b, correct_b, 1 + BETA_E * np.log(epochs), tau)}
    if x_obs is not None:
        out["k_law_oracle_loss"] = eq3_all(conf_b, correct_b, 1 + BETA_K * x_obs, tau)
    return out


# mechanism (descriptive)
def knob_share(z0, delta) -> dict:
    """Slope and R^2 of delta on z0: how much of the change lies along the base's own log-odds."""
    z0, delta = np.asarray(z0, float), np.asarray(delta, float)
    s, c = np.polyfit(z0, delta, 1)
    resid = delta - (s * z0 + c)
    r2 = 1 - resid.var() / delta.var() if delta.var() > 0 else float("nan")
    return {"knob_slope": float(s), "knob_r2": float(r2)}


# sketches -> kernels -> one forecast
def schedule_from_config(config: dict, seed: int) -> Schedule:
    """A run's schedule from its config JSON, with LadderConfig's defaults."""
    return Schedule(epochs=int(config.get("epochs", 2)), seed=int(seed), lr=float(config.get("lr", 1e-4)),
                    accum=int(config.get("accum", 16)))


def load_units(folder) -> dict:
    """All chunks from ladder/fc_gradients.py, unpacked to float32."""
    files = sorted(Path(folder).glob("units_*.npz"))
    assert files, f"no units_*.npz in {folder}"
    parts = [np.load(f, allow_pickle=False) for f in files]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    U = {k: cat(k) for k in ("id", "kind", "v0", "w", "loss0", "chosen", "pre_norm2", "raw_id", "raw_norm2")}
    U["pre"] = np.concatenate([p["pre"].astype(np.float32) * p["pre_scale"] for p in parts])
    U["raw"] = np.concatenate([p["raw"].astype(np.float32) * p["raw_scale"] for p in parts])
    U["row"] = {u: i for i, u in enumerate(U["id"])}
    U["raw_row"] = {u: i for i, u in enumerate(U["raw_id"])}
    return U


def kernels(U: dict, train_ids, eval_ids, half: int | None = None) -> dict:
    """Sketched kernels with exact norms on the diagonals. half = 0 or 1 uses one half-sketch, None their mean."""
    ti = np.array([U["row"][i] for i in train_ids]); ri = np.array([U["raw_row"][i] for i in train_ids])
    ei = np.array([U["row"][i] for i in eval_ids])
    D = U["pre"].shape[1]
    cols = slice(None) if half is None else slice(half * D // 2, (half + 1) * D // 2)
    f = 1.0 if half is None else 2.0
    T, R, E = (U[k][rows][:, cols].astype(np.float64) for k, rows in (("pre", ti), ("raw", ri), ("pre", ei)))
    Ktt, Kraw = f * (T @ T.T), f * (R @ R.T)
    np.fill_diagonal(Ktt, U["pre_norm2"][ti]); np.fill_diagonal(Kraw, U["raw_norm2"][ri])
    return {"Ktt": Ktt, "Kraw": Kraw, "Ket": f * (E @ T.T),
            "d0": U["v0"][ti], "w": U["w"][ti], "v0": U["v0"][ei], "kind": U["kind"][ei]}


def forecast_run(U: dict, train_ids, sched: Schedule, ref_norm2: float, base, vscale: bool = True,
                 half: int | None = None, at_epochs=None) -> dict:
    """One run's forecast, on items in both `base` and the eval units."""
    base = base.set_index("uid")
    eval_ids = [u for u in U["id"][np.isin(U["kind"], ["binary", "mc"])] if u in base.index]
    K = kernels(U, list(train_ids), eval_ids, half=half)
    sim = simulate(K["Ktt"], K["d0"], K["w"], sched, Kraw=K["Kraw"], Ket=K["Ket"], ref_norm2=ref_norm2, vscale=vscale)
    b = base.loc[eval_ids]
    gold_yes = b["gold"].astype(str).str.lower().eq("yes").to_numpy()
    out = readouts(K["kind"], K["v0"], sim["delta"], b["conf_norm"], b["correct_c"], gold_yes)
    out.update(knob_share(K["v0"][K["kind"] == "binary"], sim["delta"][K["kind"] == "binary"]))
    out.update({"epoch_loss": sim["epoch_loss"], "steps": sim["steps"], "clipped_steps": sim["clipped_steps"],
                "n_train": len(train_ids), "n_eval": len(eval_ids), "half": half,
                "eval_ids": eval_ids, "delta": sim["delta"], "kind": K["kind"], "v0": K["v0"]})
    if at_epochs:  # checkpoints: state after each listed epoch
        out["by_epoch"] = {e: readouts(K["kind"], K["v0"], sim["delta_epochs"][e - 1], b["conf_norm"], b["correct_c"],
                                       gold_yes) for e in at_epochs}
    return out


def sketch_noise(U: dict, train_ids, sched: Schedule, ref_norm2: float, base, vscale: bool = True) -> dict:
    """Forecast from each half-sketch; half their difference estimates the sketch error."""
    a, b = (forecast_run(U, train_ids, sched, ref_norm2, base, vscale, half=h) for h in (0, 1))
    return {f"se_{k}": abs(a[k] - b[k]) / 2 for k in ("k", "kappa", "cw_ct", "cw_direct") if k in a}


# pass rules (per base, on arm means)
def pass_rules(arms) -> dict:
    """Pass rules, on one row per arm: k within 20% in 80% of arms, cw signs right where the rate moved by 1 point,
    cw MAE at most 2 points, and lower than every baseline's."""
    import pandas as pd
    a = pd.DataFrame(arms)
    k_ok = (np.abs(a["k_pred"] - a["k_obs"]) <= 0.2 * np.abs(a["k_obs"])).mean()
    moved = np.abs(a["cw_obs"] - a["cw_base"]) >= 0.01
    sign_ok = bool((np.sign(a.loc[moved, "cw_pred"] - a.loc[moved, "cw_base"])
                    == np.sign(a.loc[moved, "cw_obs"] - a.loc[moved, "cw_base"])).all())
    mae = float(np.mean(np.abs(a["cw_pred"] - a["cw_obs"])))
    base_cols = [c for c in ("no_change", "k_law_oracle_loss", "epochs_rival") if c in a]
    base_mae = {c: float(np.mean(np.abs(a[c] - a["cw_obs"]))) for c in base_cols}
    beats = all(mae < m for m in base_mae.values())
    return {"k_within_20_share": float(k_ok), "k_ok": bool(k_ok >= 0.8), "sign_ok": sign_ok, "n_moved": int(moved.sum()),
            "mae": mae, "mae_ok": bool(mae <= 0.02), "baseline_mae": base_mae, "beats_baselines": bool(beats),
            "pass": bool(k_ok >= 0.8 and sign_ok and mae <= 0.02 and beats)}
