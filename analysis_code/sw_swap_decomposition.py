"""SW and MC, as registered in ladder/PREREG_NOTE_SW_SWAP_DECOMPOSITION.md.

    py analysis_code/sw_swap_decomposition.py

Run from the repository root. Outputs go to ladder/outputs/sw/.

Part SW (note, section 2). At coverage q, with m = floor(q n + 0.5), T_b and T_f the top-m items by base and fine-tuned
confidence (stable sort, as ct_coverage_transfer.errors_top), IN = T_f \\ T_b and OUT = T_b \\ T_f:
    r      = E_f(q) - E_b(q)                                  the in-sample CT error at q = kappa_f(tau)
    d_ans  = (1/n) sum_{T_f} (e_f - e_b)                      answer changes inside the confident set
    d_rank = (1/n) [sum_{IN} e_b - sum_{OUT} e_b]
    r = d_ans + d_rank                                         (identity)
    S      = (1/n) [sum_{IN} rho(s) - sum_{OUT} rho(s)]       swap cost; rho is the base's isotonic error curve in base
                                                               coverage position s, fitted on the other image fold
    C = S_strat - S_pool;  I = S_strat - d_rank;  r = S_strat - I + d_ans   (identity)
Part MC (note, section 3). For each fix: the floor H_f*(tau) (errors among the k_b(tau) most confident fine-tuned items,
ties in expectation, as a12_recalibration_floor.split), the not-removable part H_f*(0.8) - H_b(0.8), AURC with ties in
expectation, and the cross-fitted CM rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import ct_coverage_transfer as CT
import k_sharpening as K
from a12_recalibration_floor import split as a12_split
from cm_coverage_match import SET_A as CM_SET_A
from cm_coverage_match import matched_threshold
from common import binary_mask, cw_rate, paired, run_name, t_interval

TAU = 0.8
SECONDARY_TAUS = (0.7, 0.9)
MIN_STRATUM = 20            # fold-A items a stratum needs for its own curve
WINDOW = 0.05               # +- window in coverage position for the local slope E'
PT = 0.01                   # one point of confident-wrong
SW3_RISE, SW3_MU, SW3_SHARE = 3 * PT, 2 * PT, 0.80
MC3_ACC = 0.005

TERMS = ["r", "d_ans", "d_rank", "S_strat", "S_pool", "C", "I", "mu", "D", "D_over_mu", "phi_cap", "phi_in",
         "E1", "S2", "S_strat_in", "I_in", "flips", "q"]

# ----------------------------------------------------------------------------- Part MC arms (note, section 3)
MC_ROWS = {
    "R2": [(r, None) for r in ("R2", "R2s1", "R2s2")],
    "EP1": [(r, None) for r in ("EP1", "EP1s1", "EP1s2")],
    "ES1": [(r, 1) for r in ("EPG", "EPGs1", "EPGs2")],
    "LRA500": [(r, None) for r in ("LRA500", "LRA500s1", "LRA500s2")],
    "DIST500": [(r, None) for r in ("DIST500", "DIST500s1", "DIST500s2")],
    "DISTL4": [(r, None) for r in ("DISTL4", "DISTL4s1", "DISTL4s2")],
    "M1REG": [(r, None) for r in ("M1REG", "M1REGs1", "M1REGs2")],
    "LSA": [(r, None) for r in ("LSA", "LSAs1", "LSAs2")],
    "LSB": [(r, None) for r in ("LSB", "LSBs1", "LSBs2")],
    "R2_a050": [(r, None) for r in ("R2RT_a050", "R2s1RT_a050", "R2s2RT_a050")],
}
# Training-time rows are the schedule, loss and target rows of the paper's fixes table; early stopping is the reference.
MC_TRAINING = ["EP1", "LRA500", "DIST500", "DISTL4", "M1REG", "LSA", "LSB"]
MC_REFERENCE = "ES1"
MC_SECONDARY = {
    "EP10": [(r, None) for r in ("EP10", "EP10s1", "EP10s2")],
    "LSG@10": [(r, 10) for r in ("LSG", "LSGs1", "LSGs2")],
    "C": [(r, None) for r in ("C", "C1", "C2")],
    "DISTC": [(r, None) for r in ("DISTC", "DISTCs1", "DISTCs2")],
    "C_a050": [(r, None) for r in ("CRT_a050", "C1RT_a050", "C2RT_a050")],
}
# Floor arms at kappa_b (note, section 4): the A12 arms over five seeds, and CM's set A.
A12_ARMS = {"R2": [("R2" if s == 0 else f"R2s{s}", None) for s in range(5)],
            "C": [(r, None) for r in ("C", "C1", "C2", "C3", "C4")],
            **{a: [(a if s == 0 else f"{a}s{s}", None) for s in range(5)] for a in ("DIST500", "DISTL4", "LSA")}}
CM_A_ARMS = {a: [(run_name(a, s), None) for s in range(n)] for a, n in CM_SET_A.items()}


@dataclass
class Paths(K.Paths):
    out: Path = Path("ladder/outputs/sw")
    ct_dir: Path = Path("ladder/outputs/ct")          # committed CT outputs, read for SW0
    cm_dir: Path = Path("ladder/outputs/cm")          # committed CM outputs, read for MC0


# ----------------------------------------------------------------------------- building blocks
def order_desc(conf) -> np.ndarray:
    return np.argsort(-np.asarray(conf, float), kind="stable")


def top_mask(conf, m: int) -> np.ndarray:
    t = np.zeros(len(conf), bool)
    if m > 0:
        t[order_desc(conf)[:m]] = True
    return t


def positions(conf) -> np.ndarray:
    """Base coverage position: rank in the stable descending sort (1 = most confident), divided by n."""
    n = len(conf)
    pos = np.empty(n)
    pos[order_desc(conf)] = np.arange(1, n + 1) / n
    return pos


def pava(y) -> np.ndarray:
    """Non-decreasing least-squares fit of y in the given order (pool adjacent violators, unit weights)."""
    vals, wts = [], []
    for v in np.asarray(y, float):
        vals.append(v)
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2 = vals.pop(), wts.pop()
            v1, w1 = vals.pop(), wts.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
    return np.repeat(vals, wts)


def isotonic_curve(pos, wrong):
    """rho(s): isotonic regression of wrong on position, evaluated by linear interpolation, clipped at the ends."""
    pos, wrong = np.asarray(pos, float), np.asarray(wrong, float)
    o = np.argsort(pos, kind="stable")
    xs, fit = pos[o], pava(wrong[o])
    return lambda s: np.interp(np.asarray(s, float), xs, fit)


def strata_of(m: pd.DataFrame):
    """0: binary, base answered yes; 1: binary, base answered no; 2: every other item. None if no binary item."""
    is_bin = binary_mask(m)
    if not is_bin.any():
        return None
    yes = m.pred_c_b.astype(str).str.lower().eq("yes").to_numpy()
    return np.where(is_bin & yes, 0, np.where(is_bin, 1, 2))


def crossfit_rho(conf_b, wrong_b, fold, strata=None, min_n: int = MIN_STRATUM):
    """Each item gets the curve fitted on the other fold, at its whole-run position. Own labels never enter."""
    conf_b, wrong_b = np.asarray(conf_b, float), np.asarray(wrong_b, int)
    s = positions(conf_b)
    pooled, strat = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for a in (0, 1):
        in_a, tgt = fold == a, fold != a
        if not in_a.any() or not tgt.any():
            continue
        pos_a, w_a = positions(conf_b[in_a]), wrong_b[in_a]
        f_pool = isotonic_curve(pos_a, w_a)
        pooled[tgt] = f_pool(s[tgt])
        strat[tgt] = pooled[tgt]
        if strata is not None:
            g_a = strata[in_a]
            for g in np.unique(strata):
                sel = g_a == g
                to = tgt & (strata == g)
                if sel.sum() >= min_n and to.any():
                    strat[to] = isotonic_curve(pos_a[sel], w_a[sel])(s[to])
    return pooled, strat


def insample_rho(conf_b, wrong_b, strata=None, min_n: int = MIN_STRATUM):
    """Secondary 6: the same curves fitted on every item of the run."""
    s = positions(conf_b)
    wrong_b = np.asarray(wrong_b, int)
    pooled = isotonic_curve(s, wrong_b)(s)
    strat = pooled.copy()
    if strata is not None:
        for g in np.unique(strata):
            sel = strata == g
            if sel.sum() >= min_n:
                strat[sel] = isotonic_curve(s[sel], wrong_b[sel])(s[sel])
    return pooled, strat


def decompose(conf_b, wrong_b, conf_f, wrong_f, changed, q, rho_pool, rho_strat, rho_strat_in=None) -> dict:
    conf_b, conf_f = np.asarray(conf_b, float), np.asarray(conf_f, float)
    wrong_b, wrong_f, changed = np.asarray(wrong_b, int), np.asarray(wrong_f, int), np.asarray(changed, bool)
    n = len(conf_b)
    m = int(np.floor(q * n + 0.5))
    tb, tf = top_mask(conf_b, m), top_mask(conf_f, m)
    inn, out = tf & ~tb, tb & ~tf
    s, cut = positions(conf_b), m / n
    r = (wrong_f[tf].sum() - wrong_b[tb].sum()) / n
    d_ans = (wrong_f[tf] - wrong_b[tf]).sum() / n
    d_rank = (wrong_b[inn].sum() - wrong_b[out].sum()) / n
    s_pool = (rho_pool[inn].sum() - rho_pool[out].sum()) / n
    s_strat = (rho_strat[inn].sum() - rho_strat[out].sum()) / n
    mu = inn.sum() / n
    dist = ((s[inn] - cut).sum() + (cut - s[out]).sum()) / inn.sum() if inn.any() else float("nan")
    w = np.abs(s - cut) <= WINDOW
    e1 = float(np.polyfit(s[w], wrong_b[w], 1)[0]) if w.sum() >= 3 and np.ptp(s[w]) > 0 else float("nan")
    out_d = {"q": q, "r": r, "d_ans": d_ans, "d_rank": d_rank, "S_strat": s_strat, "S_pool": s_pool,
             "C": s_strat - s_pool, "I": s_strat - d_rank, "mu": mu, "D": dist,
             "D_over_mu": dist / mu if mu > 0 else float("nan"),
             "phi_cap": (changed & tf & tb).sum() / n, "phi_in": (changed & inn).sum() / n,
             "E1": e1, "S2": np.pi * e1 * mu ** 2,
             "id_err": abs(r - (d_ans + d_rank)), "id_err2": abs(r - (s_strat - (s_strat - d_rank) + d_ans))}
    if rho_strat_in is not None:
        s_in = (rho_strat_in[inn].sum() - rho_strat_in[out].sum()) / n
        out_d.update({"S_strat_in": s_in, "I_in": s_in - d_rank})
    return out_d


def sw_run(base: pd.DataFrame, ft: pd.DataFrame, tau: float = TAU, kind: str = "kf", items: str = "all") -> dict:
    """All Part SW terms for one run. kind 'kf': q = kappa_f(tau), CT's coverage; 'kb': q = kappa_b(tau), the floor's."""
    m = paired(base, ft)
    if items == "binary":
        m = m[binary_mask(m)].reset_index(drop=True)
    cb, wb = m.conf_norm_b.to_numpy(float), 1 - m.correct_c_b.to_numpy(int)
    cf, wf = m.conf_norm_f.to_numpy(float), 1 - m.correct_c_f.to_numpy(int)
    changed = m.pred_c_b.astype(str).to_numpy() != m.pred_c_f.astype(str).to_numpy()
    strata = strata_of(m)
    rp, rs = crossfit_rho(cb, wb, K.fold_of(m.image_key), strata)
    _, rs_in = insample_rho(cb, wb, strata)
    q = float(np.mean(cf >= tau)) if kind == "kf" else float(np.mean(cb >= tau))
    d = decompose(cb, wb, cf, wf, changed, q, rp, rs, rs_in)
    d.update({"n": len(m), "obs": cw_rate(cf, 1 - wf, tau), "cw_base": cw_rate(cb, 1 - wb, tau),
              "ct_in_sample": CT.errors_top(cb, wb, float(np.mean(cf >= tau))), "flips": float(np.mean(changed))})
    return d


# ----------------------------------------------------------------------------- Part MC
def aurc(conf, wrong) -> float:
    """Mean over k = 1..n of the expected selective risk among the top k, ties broken at random in expectation."""
    conf, wrong = np.asarray(conf, float), np.asarray(wrong, float)
    n = len(conf)
    o = order_desc(conf)
    c, w = conf[o], wrong[o]
    cum = np.empty(n)
    _, start, counts = np.unique(-c, return_index=True, return_counts=True)
    prev = 0.0
    for s0, cnt in zip(start, counts):
        ge = w[s0:s0 + cnt].sum()
        cum[s0:s0 + cnt] = prev + ge * np.arange(1, cnt + 1) / cnt
        prev += ge
    return float(np.mean(cum / np.arange(1, n + 1)))


def cm_crossfit(conf_b, conf_f, wrong_f, fold, tau: float = TAU) -> float:
    conf_hi = np.zeros(len(conf_f), bool)
    for f in (0, 1):
        u, b = fold != f, fold == f
        if b.any():
            conf_hi[b] = conf_f[b] >= matched_threshold(conf_b[u], conf_f[u], tau)
    return float(np.mean(conf_hi & (np.asarray(wrong_f) == 1)))


def mc_run(base: pd.DataFrame, ft: pd.DataFrame) -> dict:
    m = paired(base, ft)
    cb, wb = m.conf_norm_b.to_numpy(float), 1 - m.correct_c_b.to_numpy(int)
    cf, wf = m.conf_norm_f.to_numpy(float), 1 - m.correct_c_f.to_numpy(int)
    out = {"acc": float(np.mean(1 - wf)), "aurc": aurc(cf, wf), "aurc_base": aurc(cb, wb),
           "cm_xfit": cm_crossfit(cb, cf, wf, K.fold_of(m.image_key))}
    for t in (TAU, *SECONDARY_TAUS):
        sp = a12_split(cb, 1 - wb, cf, 1 - wf, t)
        out[f"floor_{t}"], out[f"cw_ft_{t}"], out[f"cw_base_{t}"] = sp["H_floor"], sp["H_ft"], sp["H_base"]
    out["not_removable"] = out[f"floor_{TAU}"] - out[f"cw_base_{TAU}"]
    return out


def mc_side(v) -> str:
    _, lo, hi = t_interval(v)
    if np.isfinite(hi) and hi < 0:
        return "below"
    if np.isfinite(lo) and lo > 0:
        return "above"
    return "matches"


def mc1_reading(runs: pd.DataFrame) -> dict:
    out = {}
    for row, g in runs.groupby("arm", sort=False):
        mean, lo, hi = t_interval(g.not_removable)
        out[row] = {"N": mean, "lo": lo, "hi": hi, "reading": mc_side(g.not_removable)}
    return out


def mc2_reading(mc1: dict) -> dict:
    below = [r for r, v in mc1.items() if v["reading"] == "below"]
    if not below:
        text = ("At the base's coverage no fix beats the base model. The fixes differ in how much coverage they add, "
                "which a label-free threshold removes.")
    else:
        text = (f"At the base's coverage {', '.join(below)} make fewer confident errors than the base: they improve ranking, "
                "not only coverage.")
    return {"below": below, "sentence": text}


def mc3_reading(runs: pd.DataFrame, rows=MC_TRAINING, ref=MC_REFERENCE) -> dict:
    r_ = runs[runs.arm == ref].sort_values("seed")
    out = {}
    for row in rows:
        g = runs[runs.arm == row].sort_values("seed")
        k = min(len(g), len(r_))
        diff = g[f"floor_{TAU}"].to_numpy()[:k] - r_[f"floor_{TAU}"].to_numpy()[:k]
        mean, lo, hi = t_interval(diff)
        acc_diff = float(g.acc.mean() - r_.acc.mean())
        out[row] = {"diff": mean, "lo": lo, "hi": hi, "acc_diff": acc_diff,
                    "beats": bool(np.isfinite(hi) and hi < 0 and acc_diff >= -MC3_ACC)}
    return {"per_row": out, "beating": [r for r, v in out.items() if v["beats"]]}


# ----------------------------------------------------------------------------- readings of Part SW
def sw1_reading(arms_q: pd.DataFrame) -> dict:
    med = {"abs_d_ans": float(np.median(arms_q.d_ans.abs())), "S_strat": float(np.median(arms_q.S_strat)),
           "abs_I": float(np.median(arms_q.I.abs())), "I": float(np.median(arms_q.I))}
    if med["abs_d_ans"] >= 0.5 * PT and med["abs_d_ans"] > med["S_strat"]:
        reading = "answer-driven"
    elif med["S_strat"] <= 1.0 * PT and med["abs_I"] <= 0.5 * PT:
        reading = "local reshuffle"
    elif med["S_strat"] > 1.0 * PT and med["I"] >= 0.5 * PT:
        reading = "offsetting reshuffle"
    else:
        reading = "mixed"
    return {"medians": med, "reading": reading}


def sw2_reading(rows: pd.DataFrame) -> dict:
    ans = bool((rows.d_ans >= rows.r / 2).all())
    comp = bool((rows.C >= rows.r / 2).all())
    reading = "both" if ans and comp else "answer rewrites" if ans else "composition" if comp else "mixed"
    return {"arms": rows[["arm", "r", "d_ans", "C", "S_strat", "I"]].to_dict("records"), "reading": reading}


def sw3_reading(arms_q: pd.DataFrame, cw_base: float) -> dict:
    rose = arms_q[arms_q.obs - cw_base >= SW3_RISE]
    share = float(np.mean(rose.mu >= SW3_MU)) if len(rose) else float("nan")
    reading = "substantial" if len(rose) and share >= SW3_SHARE else "barely changes"
    return {"n_arms": int(len(rose)), "share_mu_ge_2pts": share, "reading": reading,
            "arms": rose[["arm", "obs", "mu"]].to_dict("records")}


# ----------------------------------------------------------------------------- the registered sets
def _battery(P, model="qwen25vl_3b"):
    return lambda: K.base_preds(P, model)


def collect(P: Paths, spec: dict, label: str, model: str, base, load, fn, **kw) -> pd.DataFrame:
    rows, missing = [], []
    try:
        b = base()
    except FileNotFoundError:
        df = pd.DataFrame()
        df.attrs["missing"] = [f"{model}/base"]
        return df
    for arm, runs in spec.items():
        for s, run in enumerate(runs):
            run_id, e = run if isinstance(run, tuple) else (run, None)
            try:
                ft = load(run_id, e)
            except FileNotFoundError:
                missing.append(f"{model}/{run_id}@{e}")
                continue
            rows.append({"set": label, "model": model, "arm": arm, "seed": s, "run": run_id, "epoch": e, **fn(b, ft, **kw)})
    df = pd.DataFrame(rows)
    df.attrs["missing"] = missing
    return df


def q_loader(P, model="qwen25vl_3b"):
    return lambda run, e: K.run_preds(P, model, run, e)


def o_loader(P):
    return lambda run, e: K.e1_preds(P, run)


def sw_sets(P: Paths, tau=TAU, kind="kf", items="all", with_d=True) -> pd.DataFrame:
    kw = {"tau": tau, "kind": kind, "items": items}
    parts = [collect(P, CT.SET_Q, "Q", "qwen25vl_3b", _battery(P), q_loader(P), sw_run, **kw)]
    if items == "all":
        parts.append(collect(P, CT.SET_O, "O", "qwen25vl_3b", lambda: K.e1_preds(P, "R0"), o_loader(P), sw_run, **kw))
    if with_d:
        for model, arms in CT.SET_D.items():
            parts.append(collect(P, arms, "D", model, _battery(P, model), q_loader(P, model), sw_run, **kw))
    df = pd.concat(parts, ignore_index=True)
    df.attrs["missing"] = sum((p.attrs.get("missing", []) for p in parts), [])
    return df.assign(tau=tau, kind=kind, items=items)


def floor_sets(P: Paths) -> pd.DataFrame:
    """Part SW at q = kappa_b(0.8): the A12 arms, CM's set A, C on OmniMedVQA and the Part MC arms."""
    kw = {"tau": TAU, "kind": "kb"}
    parts = [collect(P, A12_ARMS, "A12", "qwen25vl_3b", _battery(P), q_loader(P), sw_run, **kw),
             collect(P, CM_A_ARMS, "CM_A", "qwen25vl_3b", _battery(P), q_loader(P), sw_run, **kw),
             collect(P, {"C": CT.SET_O["C"]}, "CM_B", "qwen25vl_3b", lambda: K.e1_preds(P, "R0"), o_loader(P), sw_run, **kw),
             collect(P, MC_ROWS, "MC", "qwen25vl_3b", _battery(P), q_loader(P), sw_run, **kw)]
    return pd.concat(parts, ignore_index=True).assign(tau=TAU, kind="kb", items="all")


def arm_means(runs: pd.DataFrame, cols) -> pd.DataFrame:
    keys = [k for k in ("set", "model", "arm", "tau", "kind", "items") if k in runs.columns]
    g = runs.groupby(keys, sort=False)
    out = g[[c for c in cols if c in runs.columns]].mean()
    out["n_seeds"] = g.size()
    return out.reset_index()


def sw0_check(arms: pd.DataFrame, runs: pd.DataFrame, ct_arms: pd.DataFrame) -> dict:
    worst_id = float(max(runs.id_err.max(), runs.id_err2.max()))
    m = arms.merge(ct_arms, on=["set", "model", "arm"], suffixes=("", "_ct"))
    m["gap"] = (m.r - (m.obs_ct - m.ct_in_sample_ct)).abs()
    n_expected = len(ct_arms)
    return {"identity_max": worst_id, "identity_ok": bool(worst_id < 1e-12), "arms_matched": int(len(m)),
            "arms_expected": n_expected, "max_gap": float(m.gap.max()) if len(m) else float("nan"),
            "pass": bool(worst_id < 1e-12 and len(m) == n_expected and m.gap.max() < 1e-9)}


def mc0_check(mc_a_arms: pd.DataFrame, cm_arms: pd.DataFrame) -> dict:
    ref = cm_arms[cm_arms.set == "A"][["arm", "floor"]]
    m = mc_a_arms.merge(ref, on="arm", suffixes=("", "_cm"))
    gap = float((m[f"floor_{TAU}"] - m.floor).abs().max()) if len(m) else float("nan")
    return {"arms_matched": int(len(m)), "arms_expected": int(len(ref)), "max_gap": gap,
            "pass": bool(len(m) == len(ref) and gap < 1e-9)}


def correlations(arms_q: pd.DataFrame) -> dict:
    y = arms_q.r.abs()
    return {c: float(spearmanr(y, arms_q[c]).correlation) for c in ("mu", "phi_cap", "phi_in", "S_strat", "C", "flips")}


# ----------------------------------------------------------------------------- run
def run(P: Paths) -> dict:
    P.out.mkdir(parents=True, exist_ok=True)
    ct_arms = pd.concat([pd.read_csv(f) for f in (P.ct_dir / "ct_arms.csv", P.ct_dir / "ct_arms_D.csv") if f.exists()])
    cm_arms = pd.read_csv(P.cm_dir / "cm_arms.csv")

    main = sw_sets(P)
    am = arm_means(main, [*TERMS, "obs", "cw_base", "ct_in_sample"])
    out = {"SW0": sw0_check(am, main, ct_arms), "missing": main.attrs.get("missing", [])}
    q = am[am.set == "Q"]
    out["SW1"] = sw1_reading(q)
    out["SW2"] = sw2_reading(q[q.arm.isin(["LSG@10", "LSG@5"])])
    out["SW3"] = sw3_reading(q, float(q.cw_base.iloc[0]))

    kb = floor_sets(P)
    akb = arm_means(kb, [*TERMS, "obs", "cw_base"])

    battery = _battery(P)()
    mc = collect(P, MC_ROWS, "MC", "qwen25vl_3b", lambda: battery, q_loader(P), lambda b, f: mc_run(b, f))
    mc_sec = collect(P, MC_SECONDARY, "MC_secondary", "qwen25vl_3b", lambda: battery, q_loader(P), lambda b, f: mc_run(b, f))
    mc_a = collect(P, CM_A_ARMS, "CM_A", "qwen25vl_3b", lambda: battery, q_loader(P), lambda b, f: mc_run(b, f))
    mc_cols = ["acc", "aurc", "aurc_base", "cm_xfit", "not_removable",
               *[f"{p}_{t}" for t in (TAU, *SECONDARY_TAUS) for p in ("floor", "cw_ft", "cw_base")]]
    out["MC0"] = mc0_check(arm_means(mc_a, mc_cols), cm_arms)
    out["MC1"] = mc1_reading(mc)
    out["MC2"] = mc2_reading(out["MC1"])
    out["MC3"] = mc3_reading(mc)

    sec = {"tau": {}, "binary_Q": None}
    tau_runs = [sw_sets(P, tau=t, with_d=False) for t in SECONDARY_TAUS]
    for t, tr in zip(SECONDARY_TAUS, tau_runs):
        at = arm_means(tr, TERMS)
        sec["tau"][str(t)] = {s: {c: float(np.median(at[at.set == s][c])) for c in ("r", "d_ans", "S_strat", "I", "mu")}
                              for s in ("Q", "O")}
    bin_runs = sw_sets(P, items="binary", with_d=False)
    ab = arm_means(bin_runs, TERMS)
    sec["binary_Q"] = {c: float(np.median(ab[c])) for c in ("r", "d_ans", "S_strat", "C", "I", "mu")}
    sec["per_set_medians"] = {f"{s}/{mdl}": {c: float(np.median(g[c])) for c in ("r", "d_ans", "S_strat", "C", "I", "mu",
                                                                                  "D_over_mu")}
                              for (s, mdl), g in am.groupby(["set", "model"])}
    sec["second_order_Q"] = {"median_S2_over_S_pool": float(np.median(q.S2 / q.S_pool.replace(0, np.nan))),
                             "median_D_over_mu": float(np.median(q.D_over_mu))}
    sec["in_sample_rho_Q"] = {"S_strat_in": float(np.median(q.S_strat_in)), "I_in": float(np.median(q.I_in))}
    sec["spearman_abs_r_Q"] = correlations(q)
    out["secondary"] = sec

    main.to_csv(P.out / "sw_runs.csv", index=False)
    am.to_csv(P.out / "sw_arms.csv", index=False)
    kb.to_csv(P.out / "sw_runs_kb.csv", index=False)
    akb.to_csv(P.out / "sw_arms_kb.csv", index=False)
    pd.concat(tau_runs + [bin_runs]).to_csv(P.out / "sw_runs_secondary.csv", index=False)
    pd.concat([mc, mc_sec, mc_a]).to_csv(P.out / "mc_runs.csv", index=False)
    mca = arm_means(pd.concat([mc, mc_sec]), mc_cols)
    mca.to_csv(P.out / "mc_arms.csv", index=False)
    (P.out / "sw_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    out["_arms_Q"], out["_mc"] = q, mca
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Paths.out))
    a = ap.parse_args(argv)
    P = Paths(out=Path(a.out))
    out = run(P)
    for name in ("SW0", "MC0"):
        print(name, "PASS" if out[name]["pass"] else "FAIL", json.dumps(out[name], default=float))
    for name in ("SW1", "SW2", "SW3"):
        print(name, "->", out[name]["reading"])
    print("MC2 ->", out["MC2"]["sentence"])
    print("MC3 -> beating early stopping:", out["MC3"]["beating"] or "none")
    cols = ["arm", "obs", "r", "d_ans", "S_strat", "C", "I", "mu", "flips"]
    print(out["_arms_Q"][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(out["_mc"][["set", "arm", "n_seeds", f"cw_ft_{TAU}", f"floor_{TAU}", "not_removable", "aurc", "acc"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {P.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
