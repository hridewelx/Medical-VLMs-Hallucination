"""CT: the coverage-transfer equation, as registered in ladder/PREREG_NOTE_CT_COVERAGE_TRANSFER.md.

    python analysis_code/ct_coverage_transfer.py

Run from the repository root. Outputs go to ladder/outputs/ct/.

CT equation (note, section 2):  cw_f(tau) = E_b(kappa_f(tau))
  kappa_f(tau): share of items the fine-tuned model answers with confidence >= tau (no labels).
  E_b(q): base errors among its floor(q n + 0.5) most confident items, divided by n (the base's labelled curve).
Cross-fitted (primary): two image folds; E_b from fold A (base labels), kappa_f from fold B (no labels), prediction for B.
Baselines: self-confidence sum(1 - conf_f) over confident items; Eq. 3 with a label-free slope (k-hat from fold A's binary
items, kappa-hat = share of fold-B items with sigmoid(k-hat * u_b) >= tau, per the correction in section 9); no change.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

import k_sharpening as K
from common import CLIP, binary_mask, cw_rate, paired

TAU = 0.8
SECONDARY_TAUS = (0.7, 0.9)
CT_MAE, CT_RHO = 0.020, 0.80


def _seeds(arm: str, n: int, epoch=None):
    return [(arm if s == 0 else f"{arm}s{s}", epoch) for s in range(n)]


def _interp(stems, alpha: str):
    return [(f"{s}_{alpha}", None) for s in stems]


SET_Q = {
    "R2": _seeds("R2", 5), "EP1": _seeds("EP1", 3), "EP10": _seeds("EP10", 3),
    **{f"EPG@{e}": _seeds("EPG", 3, e) for e in (3, 5, 7)},
    "DIST500": _seeds("DIST500", 5), "DIST2000": _seeds("DIST2000", 5), "DISTC": _seeds("DISTC", 3),
    "DISTL025": _seeds("DISTL025", 3), "DISTL05": _seeds("DISTL05", 3), "DISTL2": _seeds("DISTL2", 3),
    "DISTL4": _seeds("DISTL4", 5), "LSA": _seeds("LSA", 5), "LSB": _seeds("LSB", 3),
    "M1": _seeds("M1", 3), "M1REG": _seeds("M1REG", 3),
    **{f"LSG@{e}": _seeds("LSG", 3, e) for e in (2, 5, 10)},
    **{f"R2_{a}": _interp(["R2RT", "R2s1RT", "R2s2RT"], a) for a in ("a025", "a050", "a075")},
    **{f"C_{a}": _interp(["CRT", "C1RT", "C2RT"], a) for a in ("a025", "a050", "a075")},
    **{f"DIST500_{a}": _interp(["DIST500", "DIST500s1", "DIST500s2"], a) for a in ("a025", "a050", "a075")},
}
SET_O = {"R2": ["R2RT", "R2s1RT", "R2s2RT"], "C": ["CRT", "C1RT", "C2RT"],
         **{a: [a, f"{a}s1", f"{a}s2"] for a in ("DIST500", "DISTC", "DISTL4", "LSA")}}
SET_D = {"internvl35_2b": {"R2": _seeds("R2", 3), "C": [("C", None), ("C1", None), ("C2", None)], "LSA": _seeds("LSA", 3),
                           **{f"EPGI@{e}": [("EPGI", e)] for e in (1, 2, 5, 10)}},
         "qwen3vl_2b": {"R2": _seeds("R2", 3), "C": [("C", None), ("C1", None), ("C2", None)], "LSA": _seeds("LSA", 3)}}


@dataclass
class Paths(K.Paths):
    out: Path = Path("ladder/outputs/ct")


# ----------------------------------------------------------------------------- the equation
def errors_top(conf, wrong, q: float) -> float:
    """E(q): wrong answers among the floor(q n + 0.5) most confident items, divided by n."""
    conf, wrong = np.asarray(conf, float), np.asarray(wrong, int)
    n = len(conf)
    m = int(np.floor(q * n + 0.5))
    if n == 0 or m <= 0:
        return 0.0
    return float(wrong[np.argsort(-conf, kind="stable")][:m].sum() / n)


def ct_run(base: pd.DataFrame, ft: pd.DataFrame, tau: float = TAU, items: str = "all") -> dict:
    m = paired(base, ft)
    if items == "binary":
        m = m[binary_mask(m)].reset_index(drop=True)
    fold = K.fold_of(m.image_key)
    cb, wb = m.conf_norm_b.to_numpy(float), 1 - m.correct_c_b.to_numpy(int)
    cf, wf = m.conf_norm_f.to_numpy(float), 1 - m.correct_c_f.to_numpy(int)
    is_bin = binary_mask(m)
    n = len(m)
    pred, pred_eq3, eq3_ok, info = 0.0, 0.0, True, {}
    for f in (0, 1):
        A, B = fold != f, fold == f
        kap_f = float(np.mean(cf[B] >= tau)) if B.any() else 0.0
        p_b = errors_top(cb[A], wb[A], kap_f)
        pred += B.sum() * p_b
        info[f"ct_fold{f}"] = p_b
        if (A & is_bin).sum() >= 3:
            k = K._eq1(m[A & is_bin])["k"]
            u_b = logit(np.clip(cb[B], CLIP, 1 - CLIP))
            kap_hat = float(np.mean(expit(k * u_b) >= tau)) if B.any() else 0.0
            pred_eq3 += B.sum() * errors_top(cb[A], wb[A], kap_hat)
        else:
            k, eq3_ok = float("nan"), False
        info[f"k_hat_fold{f}"] = k
    conf_f_hi = cf >= tau
    return {"n": n, "obs": cw_rate(cf, 1 - wf, tau), "ct": pred / n,
            "ct_in_sample": errors_top(cb, wb, float(np.mean(conf_f_hi))),
            "self_conf": float(np.sum((1 - cf) * conf_f_hi) / n),
            "eq3": pred_eq3 / n if eq3_ok else float("nan"),
            "no_change": cw_rate(cb, 1 - wb, tau),
            "coverage_b": float(np.mean(cb >= tau)), "coverage_f": float(np.mean(conf_f_hi)),
            "flips": float(np.mean(m.pred_c_b.astype(str).to_numpy() != m.pred_c_f.astype(str).to_numpy())), **info}


PRED_COLS = ["ct", "ct_in_sample", "self_conf", "eq3", "no_change"]


def arm_means(runs: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in ("set", "model", "arm") if k in runs.columns]
    g = runs.groupby(keys, sort=False)
    out = g[["obs", *PRED_COLS, "coverage_b", "coverage_f", "flips"]].mean()
    out["n_seeds"] = g.size()
    return out.reset_index()


def score(arms: pd.DataFrame, col: str) -> dict:
    ok = arms[col].notna()
    if ok.sum() < 3:
        return {"mae": float("nan"), "spearman": float("nan"), "n_arms": int(ok.sum())}
    a = arms[ok]
    constant = a[col].nunique() <= 1                       # e.g. "no change" predicts the base's rate for every arm
    rho = float("nan") if constant else float(spearmanr(a[col], a.obs).correlation)
    return {"mae": float((a[col] - a.obs).abs().mean()), "spearman": rho, "n_arms": int(ok.sum())}


def ct1_verdict(scores: dict) -> dict:
    per = {s: bool(v["ct"]["mae"] <= CT_MAE and v["ct"]["spearman"] >= CT_RHO) for s, v in scores.items()}
    return {"per_set": per, "mae_max": CT_MAE, "rho_min": CT_RHO, "pass": all(per.values())}


def ct2_verdict(scores: dict) -> dict:
    per = {}
    for s, v in scores.items():
        base = [b for b in ("self_conf", "eq3", "no_change") if np.isfinite(v[b]["mae"])]
        per[s] = {"baselines": base, "pass": bool(all(v["ct"]["mae"] < v[b]["mae"] for b in base))}
    return {"per_set": per, "pass": all(p["pass"] for p in per.values())}


# ----------------------------------------------------------------------------- the registered sets
def set_q_runs(P: Paths, tau=TAU, items="all") -> pd.DataFrame:
    base = K.base_preds(P)
    rows = []
    for arm, runs in SET_Q.items():
        for s, (run, e) in enumerate(runs):
            rows.append({"set": "Q", "model": "qwen25vl_3b", "arm": arm, "seed": s, "run": run, "epoch": e,
                         **ct_run(base, K.run_preds(P, "qwen25vl_3b", run, e), tau, items)})
    return pd.DataFrame(rows)


def set_o_runs(P: Paths, tau=TAU, items="all") -> pd.DataFrame:
    base = K.e1_preds(P, "R0")
    rows = []
    for arm, runs in SET_O.items():
        for s, run in enumerate(runs):
            rows.append({"set": "O", "model": "qwen25vl_3b", "arm": arm, "seed": s, "run": run, "epoch": None,
                         **ct_run(base, K.e1_preds(P, run), tau, items)})
    return pd.DataFrame(rows)


def set_d_runs(P: Paths, tau=TAU) -> pd.DataFrame:
    rows, missing = [], []
    for model, arms in SET_D.items():
        try:
            base = K.base_preds(P, model)
        except FileNotFoundError:
            missing.append(f"{model}/base")
            continue
        for arm, runs in arms.items():
            for s, (run, e) in enumerate(runs):
                try:
                    ft = K.run_preds(P, model, run, e)
                except FileNotFoundError:
                    missing.append(f"{model}/{run}@{e}")
                    continue
                rows.append({"set": "D", "model": model, "arm": arm, "seed": s, "run": run, "epoch": e,
                             **ct_run(base, ft, tau)})
    df = pd.DataFrame(rows)
    df.attrs["missing"] = missing
    return df


def scores_for(arms_by_set: dict) -> dict:
    return {s: {c: score(a, c) for c in PRED_COLS} for s, a in arms_by_set.items()}


def run(P: Paths) -> dict:
    q, o = set_q_runs(P), set_o_runs(P)
    aq, ao = arm_means(q), arm_means(o)
    sc = scores_for({"Q": aq, "O": ao})
    out = {"CT1": ct1_verdict(sc), "CT2": ct2_verdict(sc), "scores": sc}
    sec = {}
    qb = arm_means(set_q_runs(P, items="binary"))          # OmniMedVQA has no binary items
    sec["binary_Q"] = scores_for({"Q": qb})["Q"]
    sec["tau"] = {}
    tau_tables = []
    for t in SECONDARY_TAUS:
        at = {"Q": arm_means(set_q_runs(P, tau=t)), "O": arm_means(set_o_runs(P, tau=t))}
        sec["tau"][str(t)] = scores_for(at)
        tau_tables += [a.assign(tau=t) for a in at.values()]
    sec["in_sample"] = {s: v["ct_in_sample"] for s, v in sc.items()}
    d = set_d_runs(P)
    sec["D_missing"] = d.attrs.get("missing", [])
    ad = arm_means(d) if len(d) else pd.DataFrame()
    if len(ad):
        sec["D"] = {mdl: scores_for({mdl: ad[ad.model == mdl]})[mdl] for mdl in ad.model.unique()}
    down = aq.coverage_f < aq.coverage_b
    sec["Q_coverage_fell"] = scores_for({"x": aq[down]})["x"]
    sec["Q_coverage_rose"] = scores_for({"x": aq[~down]})["x"]
    worst = pd.concat([aq, ao]).assign(err=lambda x: (x.ct - x.obs).abs()).nlargest(5, "err")
    sec["worst5"] = worst[["set", "arm", "obs", "ct", "err", "coverage_b", "coverage_f", "flips"]].to_dict("records")
    out["secondary"] = sec
    P.out.mkdir(parents=True, exist_ok=True)
    pd.concat([q, o]).to_csv(P.out / "ct_runs.csv", index=False)
    pd.concat([aq, ao]).to_csv(P.out / "ct_arms.csv", index=False)
    qb.to_csv(P.out / "ct_arms_binary_Q.csv", index=False)
    pd.concat(tau_tables).to_csv(P.out / "ct_arms_tau.csv", index=False)
    if len(ad):
        ad.to_csv(P.out / "ct_arms_D.csv", index=False)
    (P.out / "ct_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    out["arms_Q"], out["arms_O"] = aq, ao
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Paths.out))
    a = ap.parse_args(argv)
    P = Paths(out=Path(a.out))
    out = run(P)
    for name in ("CT1", "CT2"):
        print(name, json.dumps(out[name], default=float), "->", "PASS" if out[name]["pass"] else "FAIL")
    for s, v in out["scores"].items():
        print(f"set {s}: " + "; ".join(f"{c} MAE {v[c]['mae'] * 100:.2f} pts, rho {v[c]['spearman']:.3f}" for c in PRED_COLS))
    cols = ["set", "arm", "n_seeds", "obs", "ct", "self_conf", "eq3", "no_change", "coverage_b", "coverage_f", "flips"]
    print(pd.concat([out["arms_Q"], out["arms_O"]])[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {P.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
