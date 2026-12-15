"""CM: label-free recalibration by matching the base model's coverage, as registered in ladder/PREREG_NOTE_CM_COVERAGE_MATCH.md.

    python analysis_code/cm_coverage_match.py

Run from the repository root. Outputs go to ladder/outputs/cm/.

The method (note, section 2). On unlabelled items U:
  c_b = share of base confidences >= tau;  m = round(c_b * |U|);  t_f = m-th largest fine-tuned confidence on U.
  An evaluation item is confident if its fine-tuned confidence is >= t_f. The same decisions as a map of confidences are the
  logit shift conf' = sigmoid(logit(conf) - logit(t_f) + logit(tau)), used only for ECE.
  Two image folds (fold = sha256(image_key) mod 2, as in P4): t_f is set on one fold and applied to the other.
No gold label is used to set t_f. Labels are used only to score the result.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

import k_sharpening as K
from a12_recalibration_floor import split as a12_split
from common import CLIP, apply_temperature, binary_mask, cw_rate, ece, fit_temperature, paired, run_name

TAU = 0.8
SECONDARY_TAUS = (0.7, 0.9)
MIN_RISE = 0.02                       # eligibility: seed-mean cw@0.8 rise of at least 2.0 points
CM1_SHARE, CM1_MIN_A, CM2_MIN_A = 0.70, 7, 6
SET_A = {"R3": 5, "R4": 3, "S500": 3, "MIX500": 3, "PATH500": 3, "RADB500": 3, "RADC500": 3, "LRB500": 3}
SET_A_NOT = {"R1": 3, "S1000": 3, "LRA500": 3}
SET_B = {"C": ["CRT", "C1RT", "C2RT"]}
SET_B_NOT = {"R2": ["R2RT", "R2s1RT", "R2s2RT"]}
DACA_T_RANGE = (0.05, 50.0)


@dataclass
class Paths(K.Paths):
    out: Path = Path("ladder/outputs/cm")


# ----------------------------------------------------------------------------- the method
def matched_threshold(conf_b_u, conf_f_u, tau: float = TAU, c_b: float | None = None) -> float:
    """t_f: the m-th largest fine-tuned confidence on U, with m = round(c_b |U|) (half up). c_b defaults to the base's own
    coverage on U; pass c_b to use a coverage measured elsewhere (secondary 5). Returns +inf when m = 0."""
    conf_f_u = np.asarray(conf_f_u, float)
    if c_b is None:
        c_b = float(np.mean(np.asarray(conf_b_u, float) >= tau))
    m = int(np.floor(c_b * len(conf_f_u) + 0.5))
    if m <= 0:
        return float("inf")
    return float(np.sort(conf_f_u)[::-1][min(m, len(conf_f_u)) - 1])


def logit_shift(conf, t_f: float, tau: float = TAU) -> np.ndarray:
    """The monotone map with the same decisions as conf >= t_f: sigmoid(logit(conf) - logit(t_f) + logit(tau))."""
    conf = np.clip(np.asarray(conf, float), CLIP, 1 - CLIP)
    if not np.isfinite(t_f):
        return np.zeros_like(conf)
    return expit(logit(conf) - logit(np.clip(t_f, CLIP, 1 - CLIP)) + logit(tau))


def _bern_kl(p, q) -> np.ndarray:
    p, q = np.clip(p, CLIP, 1 - CLIP), np.clip(q, CLIP, 1 - CLIP)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def daca_style_temperature(conf_b, conf_f, agree) -> float:
    """One temperature minimizing mean KL(Bernoulli(conf_b) || Bernoulli(sigmoid(logit(conf_f) / T))) over agreement items.
    An approximation of DACA (Luo et al. 2025): only the chosen answer's confidence is stored."""
    agree = np.asarray(agree, bool)
    if not agree.any():
        return 1.0
    pb, zf = np.asarray(conf_b, float)[agree], logit(np.clip(np.asarray(conf_f, float)[agree], CLIP, 1 - CLIP))
    res = minimize_scalar(lambda lt: float(np.mean(_bern_kl(pb, expit(zf / np.exp(lt))))),
                          bounds=tuple(np.log(DACA_T_RANGE)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def cm_fix(base: pd.DataFrame, ft: pd.DataFrame, tau: float = TAU, c_b: float | None = None) -> dict:
    """CM and its comparators on two image folds, for one fine-tuned run against its base on the same items."""
    m = paired(base, ft)
    fold = K.fold_of(m.image_key)
    cb, wb = m.conf_norm_b.to_numpy(float), 1 - m.correct_c_b.to_numpy(int)
    cf, corr_f = m.conf_norm_f.to_numpy(float), m.correct_c_f.to_numpy(int)
    wf = 1 - corr_f
    agree = (m.pred_c_b.astype(str) == m.pred_c_f.astype(str)).to_numpy()
    is_bin = binary_mask(m)
    dec = np.zeros(len(m), bool)
    conf_cm, conf_daca, conf_ts, conf_k = cf.copy(), cf.copy(), cf.copy(), cf.copy()
    info = {}
    for f in (0, 1):
        tr, te = fold != f, fold == f
        t = matched_threshold(cb[tr], cf[tr], tau, c_b)
        dec[te] = cf[te] >= t
        conf_cm[te] = logit_shift(cf[te], t, tau)
        T_d = daca_style_temperature(cb[tr], cf[tr], agree[tr])
        conf_daca[te] = apply_temperature(cf[te], T_d)
        T_l = fit_temperature(cf[tr], corr_f[tr])
        conf_ts[te] = apply_temperature(cf[te], T_l)
        if (tr & is_bin).sum() >= 3:
            k = K._eq1(m[tr & is_bin])["k"]
            conf_k[te] = apply_temperature(cf[te], k)
        else:
            k = float("nan")
        info.update({f"t_f_fold{f}": t, f"T_daca_fold{f}": T_d, f"T_labelled_fold{f}": T_l, f"k_hat_fold{f}": k})
    n = len(m)
    out = {"n": n, "cw_base": cw_rate(cb, 1 - wb, tau), "cw_ft": cw_rate(cf, corr_f, tau),
           "cw_cm": float(np.mean(dec & (wf == 1))), "cw_daca": cw_rate(conf_daca, corr_f, tau),
           "cw_ts_labelled": cw_rate(conf_ts, corr_f, tau),
           "cw_kdiv": cw_rate(conf_k, corr_f, tau) if is_bin.any() else float("nan"),
           "floor": a12_split(cb, 1 - wb, cf, corr_f, tau)["H_floor"],
           "coverage_base": float(np.mean(cb >= tau)), "coverage_ft": float(np.mean(cf >= tau)),
           "coverage_cm": float(np.mean(dec)), "coverage_daca": float(np.mean(conf_daca >= tau)),
           "ece_ft": ece(cf, corr_f), "ece_cm": ece(conf_cm, corr_f), "ece_daca": ece(conf_daca, corr_f),
           "agree_share": float(agree.mean()),
           "n_map_decision_mismatch": int(np.sum((conf_cm >= tau) != dec)), **info}
    return out


# ----------------------------------------------------------------------------- tables and verdicts
def summarize(runs: pd.DataFrame, keys=("set", "model", "arm")) -> pd.DataFrame:
    keys = [k for k in keys if k in runs.columns]
    cols = ["cw_base", "cw_ft", "cw_cm", "cw_daca", "cw_ts_labelled", "cw_kdiv", "floor", "coverage_base", "coverage_ft",
            "coverage_cm", "ece_ft", "ece_cm", "ece_daca"]
    g = runs.groupby(keys, sort=False)
    s = g[cols].mean()
    s["n_seeds"] = g.size()
    for col, name in [("cw_cm", "share_cm"), ("cw_daca", "share_daca"), ("cw_ts_labelled", "share_ts_labelled"),
                      ("cw_kdiv", "share_kdiv"), ("floor", "share_floor")]:
        s[name] = [K.removed_share(r.cw_ft, r[col], r.cw_base) for _, r in s.iterrows()]
    s["rise"] = s.cw_ft - s.cw_base
    s["cm_minus_floor"] = s.cw_cm - s.floor
    return s.reset_index()


def cm1_verdict(arms_a: pd.DataFrame, arms_b: pd.DataFrame) -> dict:
    ok_a = arms_a.share_cm >= CM1_SHARE
    ok_b = bool((arms_b.share_cm >= CM1_SHARE).all()) and len(arms_b) > 0
    return {"n_A_at_or_above": int(ok_a.sum()), "n_A": int(len(arms_a)), "B_at_or_above": ok_b,
            "threshold": CM1_SHARE, "min_A": CM1_MIN_A, "pass": bool(ok_a.sum() >= CM1_MIN_A and ok_b)}


def cm2_verdict(arms_a: pd.DataFrame) -> dict:
    better = arms_a.share_cm > arms_a.share_daca
    return {"n_A_cm_better": int(better.sum()), "n_A": int(len(arms_a)), "min_A": CM2_MIN_A,
            "pass": bool(better.sum() >= CM2_MIN_A)}


def eligibility(rises: dict) -> list[str]:
    return [a for a, r in rises.items() if r >= MIN_RISE]


# ----------------------------------------------------------------------------- loading the registered sets
def set_a_runs(P: Paths, arms: dict, tau=TAU, c_b=None, label="A") -> pd.DataFrame:
    base = K.base_preds(P)
    rows = []
    for arm, n in arms.items():
        for s in range(n):
            run = run_name(arm, s)
            rows.append({"set": label, "model": "qwen25vl_3b", "arm": arm, "seed": s, "run": run,
                         **cm_fix(base, K.run_preds(P, "qwen25vl_3b", run), tau, c_b)})
    return pd.DataFrame(rows)


def set_b_runs(P: Paths, arms: dict, tau=TAU, c_b=None, label="B") -> pd.DataFrame:
    base = K.e1_preds(P, "R0")
    rows = []
    for arm, runs in arms.items():
        for s, run in enumerate(runs):
            rows.append({"set": label, "model": "qwen25vl_3b", "arm": arm, "seed": s, "run": run,
                         **cm_fix(base, K.e1_preds(P, run), tau, c_b)})
    return pd.DataFrame(rows)


def check_eligibility(P: Paths) -> dict:
    """Recompute the registered eligibility from cw values and stop if it differs from the note's table."""
    base = K.base_preds(P)
    cw_b = cw_rate(base.conf_norm, base.correct_c)
    ra = {arm: float(np.mean([cw_rate(d.conf_norm, d.correct_c) for d in
                              (K.run_preds(P, "qwen25vl_3b", run_name(arm, s)) for s in range(n))])) - cw_b
          for arm, n in {**SET_A, **SET_A_NOT}.items()}
    e1b = K.e1_preds(P, "R0")
    cw_e = cw_rate(e1b.conf_norm, e1b.correct_c)
    rb = {arm: float(np.mean([cw_rate(d.conf_norm, d.correct_c) for d in (K.e1_preds(P, r) for r in runs)])) - cw_e
          for arm, runs in {**SET_B, **SET_B_NOT}.items()}
    got_a, got_b = eligibility(ra), eligibility(rb)
    if sorted(got_a) != sorted(SET_A) or sorted(got_b) != sorted(SET_B):
        raise SystemExit(f"eligibility differs from the registered sets: A {got_a} vs {list(SET_A)}, B {got_b} vs {list(SET_B)}")
    return {"rises_A": ra, "rises_B": rb, "cw_base_battery": cw_b, "cw_base_om7": cw_e}


def exploratory_runs(P: Paths) -> pd.DataFrame:
    """Secondary 4: runs whose floor or slope was already seen. Missing runs are skipped and listed."""
    rows, missing, bases = [], [], {}

    def base_of(key, load):
        if key not in bases:
            bases[key] = load()
        return bases[key]

    def add(label, model, arm, seed, run, base_load, load):
        try:
            base, ft = base_load(), load()
        except FileNotFoundError:
            missing.append(f"{model}/{run}")
            return
        rows.append({"set": label, "model": model, "arm": arm, "seed": seed, "run": run, **cm_fix(base, ft)})

    for model in ["qwen25vl_3b", *K.D2_MODELS]:
        bl = lambda m_=model: base_of(m_, lambda: K.base_preds(P, m_))
        arms = K.P4_ARMS if model == "qwen25vl_3b" else {"R2": 3, "C": 3}
        for arm, n in arms.items():
            for s in range(n):
                add("X_seen", model, arm, s, run_name(arm, s), bl, lambda m_=model, r=run_name(arm, s): K.run_preds(P, m_, r))
    bq = lambda: base_of("qwen25vl_3b", lambda: K.base_preds(P))
    for s, run in enumerate(K.EPG_RUNS):
        for e in K.EPG_EPOCHS[1:]:
            add("X_epg", "qwen25vl_3b", f"EPG@{e}", s, run, bq, lambda r=run, e_=e: K.run_preds(P, "qwen25vl_3b", r, e_))
    bi = lambda: base_of("internvl35_2b", lambda: K.base_preds(P, "internvl35_2b"))
    for e in K.EPGI_EPOCHS[1:]:
        add("X_epg", "internvl35_2b", f"EPGI@{e}", 0, K.EPGI_RUN, bi,
            lambda e_=e: K.run_preds(P, "internvl35_2b", K.EPGI_RUN, e_))
    be = lambda: base_of("om7", lambda: K.e1_preds(P, "R0"))
    for arm, runs in SET_B_NOT.items():
        for s, run in enumerate(runs):
            add("X_om7", "qwen25vl_3b", arm, s, run, be, lambda r=run: K.e1_preds(P, r))
    df = pd.DataFrame(rows)
    df.attrs["missing"] = missing
    return df


def run(P: Paths) -> dict:
    elig = check_eligibility(P)
    a, b = set_a_runs(P, SET_A), set_b_runs(P, SET_B)
    arms_a, arms_b = summarize(a), summarize(b)
    out = {"CM1": cm1_verdict(arms_a, arms_b), "CM2": cm2_verdict(arms_a), "eligibility": elig}
    # secondary 2: other thresholds, each matched at its own tau
    sec2 = []
    for t in SECONDARY_TAUS:
        sec2.append(summarize(pd.concat([set_a_runs(P, SET_A, tau=t), set_b_runs(P, SET_B, tau=t)])).assign(tau=t))
    # secondary 5: the base coverage measured on the other dataset
    bat_cov = float(np.mean(K.base_preds(P).conf_norm >= TAU))
    om7_cov = float(np.mean(K.e1_preds(P, "R0").conf_norm >= TAU))
    tr_a = summarize(set_a_runs(P, SET_A, c_b=om7_cov, label="A_with_om7_coverage"))
    tr_b = summarize(set_b_runs(P, SET_B, c_b=bat_cov, label="B_with_battery_coverage"))
    out["secondary_5"] = {"battery_base_coverage": bat_cov, "om7_base_coverage": om7_cov,
                          "arms": pd.concat([tr_a, tr_b]).to_dict("records")}
    x = exploratory_runs(P)
    out["secondary_4_missing"] = x.attrs.get("missing", [])
    P.out.mkdir(parents=True, exist_ok=True)
    pd.concat([a, b]).to_csv(P.out / "cm_runs.csv", index=False)
    pd.concat([arms_a, arms_b]).to_csv(P.out / "cm_arms.csv", index=False)
    pd.concat(sec2).to_csv(P.out / "cm_secondary_tau.csv", index=False)
    pd.concat([tr_a, tr_b]).to_csv(P.out / "cm_secondary_transfer.csv", index=False)
    if len(x):
        x.to_csv(P.out / "cm_exploratory_runs.csv", index=False)
        summarize(x).to_csv(P.out / "cm_exploratory_arms.csv", index=False)
    (P.out / "cm_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    out["arms_A"], out["arms_B"] = arms_a, arms_b
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Paths.out))
    a = ap.parse_args(argv)
    P = Paths(out=Path(a.out))
    out = run(P)
    for name in ("CM1", "CM2"):
        print(name, json.dumps(out[name], default=float), "->", "PASS" if out[name]["pass"] else "FAIL")
    cols = ["set", "arm", "n_seeds", "cw_base", "cw_ft", "cw_cm", "floor", "cw_daca", "cw_ts_labelled", "share_cm",
            "share_daca", "share_ts_labelled", "share_floor", "coverage_base", "coverage_cm"]
    print(pd.concat([out["arms_A"], out["arms_B"]])[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {P.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
