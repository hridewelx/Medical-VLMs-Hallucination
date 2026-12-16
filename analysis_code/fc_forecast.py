"""FC: forecast, before training, how a LoRA fine-tune moves the battery's confidences (Track 2, Phase 0).

The forecast is linearised training around the untrained adapter ("frozen features"): every quantity is first order in
the LoRA B matrices at B = 0, with A at its seed-0 initialisation. Three kinds of unit (ladder/fc_gradients.py):
- a training item i: d_i = logit of the probability of its whole supervised span (answer tokens and the end-of-turn
  token), with weight w_i = 1 / (number of supervised tokens). Then w_i * softplus(-d_i) is exactly the item's training
  loss (the mean token cross-entropy), and its gradient at B = 0 is exactly the real one. Away from B = 0 the item
  saturates as one logistic unit.
- a binary battery item j: z_j = log mass(yes) - log mass(no) on the first answer token (the constrained instrument).
- a multiple-choice battery item j: u_j = log mass(c) - log of the other options' summed mass, c the base's choice.

The optimiser is the ladder's: AdamW, constant learning rate after a 2-step warmup, accumulation, clipping at norm 1.0,
betas (0.9, 0.999), no weight decay, the per-epoch shuffle of pilot/src/cli.py, and a final partial step. Adam's
per-parameter normalisation is replaced by a fixed diagonal P, taken from the base's gradients on a reference draw, and
optionally rescaled by one scalar per step that tracks how far the squared gradient norm has fallen (`vscale`). With P
fixed the dynamics are linear in the gradients, so they run on kernels:
    K_tt[i, i'] = g_i . P g_i'      K_et[j, i] = h_j . P g_i      K_raw[i, i'] = g_i . g_i'  (clipping and vscale only)
The parameter change is sum_i C_i P g_i; the simulation tracks the coefficients C. Pure numpy; no GPU.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLIP                                   # noqa: E402
from ct_coverage_transfer import errors_top               # noqa: E402

TAU = 0.8
BETA_K = 0.395      # K's fitted beta (PREREG_NOTE_K_SHARPENING.md section 11)
BETA_E = 0.735      # K's passes-only rival, k = 1 + beta_E ln E (same section)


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
    """Item indices in micro-step order, exactly as pilot/src/cli.py cmd_train shuffles them."""
    out = []
    for ep in range(epochs):
        order = list(range(n))
        random.Random(seed + ep).shuffle(order)
        out.extend(order)
    return np.asarray(out, dtype=int)


def n_steps(n: int, epochs: int, accum: int) -> int:
    """Optimizer steps of a run: full steps plus the final partial one (ladder/config.py optimizer_steps)."""
    return -(-n * epochs // accum)


def softplus(x):
    return np.logaddexp(0.0, x)


def simulate(Ktt, d0, w, sched: Schedule, Kraw=None, Ket=None, ref_norm2: float | None = None,
             vscale: bool = True, order=None, epoch_eval: bool = True) -> dict:
    """Run the linearised schedule. Returns the coefficients C, the change of every eval unit at the end (`delta`) and
    at each epoch end before any pending micro-batches (`delta_epochs`, as a checkpoint saved then would hold), the mean
    logged loss of each epoch, the training units' final values, and step counts.

    Clipping and vscale need Kraw; vscale also needs ref_norm2, the mean squared norm of the reference batch gradients
    that P was estimated from (after the same clipping)."""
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
                f = min(1.0, sched.clip / (np.sqrt(max(g2, 0.0)) + 1e-6))     # torch clip_grad_norm_
                if f < 1.0:
                    clipped += 1
                a[idx] *= f; g2 *= f * f
        step += 1
        M[:] *= sched.beta1
        M[idx] += (1 - sched.beta1) * a[idx]
        mhat = M / (1 - sched.beta1 ** step)
        lr = sched.lr * min(1.0, step / sched.warmup)                         # LambdaLR(min(1, (s + 1) / 2))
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
        a[i] += -w[i] * expit(-di) / sched.accum                              # gradient coefficient of loss / accum
        batch.append(i)
        if (m + 1) % sched.accum == 0:
            opt_step()
        if (m + 1) % n == 0:                                                  # epoch end, as cmd_train logs it
            epoch_loss.append(float(np.mean(losses[-n:])))
            if Ket is not None and epoch_eval:
                delta_epochs.append(np.asarray(Ket) @ C)
    if batch:                                                                 # the final partial step
        opt_step()
    return {"C": C.copy(), "delta": None if Ket is None else np.asarray(Ket) @ C, "delta_epochs": delta_epochs,
            "epoch_loss": epoch_loss, "d_final": d0 + Ktt @ C, "steps": step, "clipped_steps": clipped}


# ----------------------------------------------------------------------------- readouts
def clip_logit(v) -> np.ndarray:
    """A log-odds read the way the analysis reads it: through a probability clipped at CLIP (common.signed_logit_yes)."""
    return logit(np.clip(expit(np.asarray(v, float)), CLIP, 1 - CLIP))


def slope_k(z0, z1) -> dict:
    """Eq. 1 of K: OLS slope of the fine-tuned on the base log-odds over binary items, with the analysis' clipping."""
    zb, zf = clip_logit(z0), clip_logit(z1)
    k, b = np.polyfit(zb, zf, 1)
    resid = zf - (k * zb + b)
    r2 = 1 - resid.var() / zf.var() if zf.var() > 0 else float("nan")
    return {"k": float(k), "b": float(b), "r2": float(r2)}


def confident(kind, v, tau: float = TAU) -> np.ndarray:
    """Confidence >= tau after the change. Binary: sigma(|z|). Multiple choice: sigma(u) of the base's choice; an item whose
    choice falls below one half is counted as not confident (the forecast does not track which option takes over)."""
    kind, v = np.asarray(kind), np.asarray(v, float)
    conf = np.where(kind == "binary", expit(np.abs(v)), expit(v))
    return conf >= tau


def readouts(kind, v0, delta, conf_b, correct_b, gold_yes=None, tau: float = TAU) -> dict:
    """Forecast quantities on the battery from the eval units' base values v0 and their forecast change delta.

    kind: 'binary' or 'mc' per item; conf_b, correct_b: the base's committed conf_norm and correct_c (labels of the
    base only). gold_yes: for binary items, whether the gold answer is yes (for the direct route).
    - kappa: share of items confident at tau after the change;
    - cw_ct: the CT route, E_b(kappa): the base's wrong answers among its top-kappa most confident items, over n;
    - cw_direct: confident after the change and wrong, with binary answers read from the sign of z and multiple-choice
      answers held at the base's choice;
    - k, b, r2: Eq. 1 over binary items."""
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


# ----------------------------------------------------------------------------- baselines (all items, tau = 0.8)
def eq3_all(conf_b, correct_b, k: float, tau: float = TAU) -> float:
    """Eq. 3 on all items: the base's wrong answers with confidence log-odds multiplied by k."""
    u = logit(np.clip(np.asarray(conf_b, float), CLIP, 1 - CLIP))
    return float(np.mean((np.asarray(correct_b, int) == 0) & (expit(k * u) >= tau)))


def baselines(conf_b, correct_b, x_obs: float | None, epochs: int, tau: float = TAU) -> dict:
    """The registered comparators: no change; K's law with the run's observed loss ratio (an oracle input, so a harder
    baseline than any forecast before training); the passes-only rival k = 1 + beta_E ln E."""
    conf_b, correct_b = np.asarray(conf_b, float), np.asarray(correct_b, int)
    out = {"no_change": float(np.mean((conf_b >= tau) & (correct_b == 0))),
           "epochs_rival": eq3_all(conf_b, correct_b, 1 + BETA_E * np.log(epochs), tau)}
    if x_obs is not None:
        out["k_law_oracle_loss"] = eq3_all(conf_b, correct_b, 1 + BETA_K * x_obs, tau)
    return out


# ----------------------------------------------------------------------------- mechanism (descriptive)
def knob_share(z0, delta) -> dict:
    """How much of the forecast change on binary items lies along the base's own log-odds: the slope (k - 1) and R^2 of
    delta regressed on z0 with an intercept."""
    z0, delta = np.asarray(z0, float), np.asarray(delta, float)
    s, c = np.polyfit(z0, delta, 1)
    resid = delta - (s * z0 + c)
    r2 = 1 - resid.var() / delta.var() if delta.var() > 0 else float("nan")
    return {"knob_slope": float(s), "knob_r2": float(r2)}


# ----------------------------------------------------------------------------- sketches -> kernels -> one forecast
def schedule_from_config(config: dict, seed: int) -> Schedule:
    """A run's schedule from its ladder config JSON, with LadderConfig's defaults (epochs 2, accum 16, lr 1e-4)."""
    return Schedule(epochs=int(config.get("epochs", 2)), seed=int(seed), lr=float(config.get("lr", 1e-4)),
                    accum=int(config.get("accum", 16)))


def load_units(folder) -> dict:
    """All chunks written by ladder/fc_gradients.py, concatenated; sketches unpacked to float32."""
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
    """Sketched kernels for one run, with the exact squared norms on the diagonals. The stored sketch is two independent
    half-sketches (ladder/fc_gradients.py CountSketch): half=None uses both (their mean), half=0 or 1 one of them alone,
    so the two halves' forecasts differ only by sketch noise."""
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
    """One run's forecast. base: the committed base predictions (uid, question_type, gold, conf_norm, correct_c), in
    any order; the forecast is read on the items that are both in base and among the eval units."""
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
    if at_epochs:                                   # checkpoints: the state after each listed epoch's full steps
        out["by_epoch"] = {e: readouts(K["kind"], K["v0"], sim["delta_epochs"][e - 1], b["conf_norm"], b["correct_c"],
                                       gold_yes) for e in at_epochs}
    return out


def sketch_noise(U: dict, train_ids, sched: Schedule, ref_norm2: float, base, vscale: bool = True) -> dict:
    """The forecast from each half-sketch alone. Half their difference estimates the standard error of the full forecast."""
    a, b = (forecast_run(U, train_ids, sched, ref_norm2, base, vscale, half=h) for h in (0, 1))
    return {f"se_{k}": abs(a[k] - b[k]) / 2 for k in ("k", "kappa", "cw_ct", "cw_direct") if k in a}


# ----------------------------------------------------------------------------- pass rules (per base, on arm means)
def pass_rules(arms) -> dict:
    """arms: one row per arm with k_obs, k_pred, cw_obs, cw_pred, cw_base and the baseline columns (fractions).
    Rules: k within 20% in at least 80% of arms; the sign of the cw change right in every arm that moved by at least
    1 point; cw MAE at most 2 points; and an MAE below every baseline's."""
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
