"""K: the sharpening equation and the label-free fix, as registered in ladder/PREREG_NOTE_K_SHARPENING.md.

    python analysis_code/k_sharpening.py p4     # P4 and its secondaries on runs that already exist (allowed after b496052)
    python analysis_code/k_sharpening.py fit    # P1-P3 and secondaries 1-4, 6, 7; refuses to run until every EPG and LSG
                                               # run is evaluated

Run from the repository root. Outputs go to ladder/outputs/k/.

Equations (section 2 of the note):
  Eq. 1  z_ft = k * z_b + b on binary items; k_obs is the OLS slope (the A1 fit). No labels.
  Eq. 2  k = 1 + beta * x, x = ln(L_1 / L_E); beta fitted through the origin on the 18 EPG checkpoint evaluations.
  Eq. 3  cw_hat = mean over items of 1[base wrong] * 1[sigmoid(k * u_b) >= tau], u = logit(conf_norm).

One registered secondary cannot run as written: section 5.5 estimates k-hat on OM7 with the Eq. 1 fit, but OM7 (E1) has no
binary items. The script reports that and runs only the other direction (k-hat from the battery, applied to OM7).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logit
from scipy.stats import spearmanr

from a12_recalibration_floor import split as a12_split
from common import (CLIP, apply_temperature, binary_mask, cw_rate, fit_temperature, load_predictions, paired, run_name,
                    signed_logit_yes)

TAU = 0.8
HELD_OUT = {"R1": 3, "R3": 5, "R4": 3, "C": 5, "S500": 3, "S1000": 3, "MIX500": 3, "PATH500": 3,
            "RADB500": 3, "RADC500": 3, "LRA500": 3, "LRB500": 3}
EPG_RUNS, EPG_EPOCHS = ["EPG", "EPGs1", "EPGs2"], [1, 2, 3, 5, 7, 10]
LSG_RUNS, LSG_EPOCHS = ["LSG", "LSGs1", "LSGs2"], [2, 5, 10]
EPGI_RUN, EPGI_EPOCHS = "EPGI", [1, 2, 5, 10]
P4_ARMS = {"R2": 5, "C": 5}
D2_MODELS = ["internvl35_2b", "qwen3vl_2b"]
E1_RETRAIN = {"R2": "R2RT", "R2s1": "R2s1RT", "R2s2": "R2s2RT", "C": "CRT", "C1": "C1RT", "C2": "C2RT"}
P1_TOL, P1_MIN_ARMS, P2_MAE, P2_RHO, P3_RATIO, P4_SHARE = 0.20, 10, 0.020, 0.80, 0.5, 0.70
BUDGET = 0.01      # section 5.6: cw_hat within 1 point of the base


@dataclass
class Paths:
    ladder: Path = Path("ladder/outputs/ladder")
    e0: Path = Path("e0_medvlm/outputs/e0")
    e1: Path = Path("ladder/outputs/e1/qwen25vl_3b")
    out: Path = Path("ladder/outputs/k")


# ----------------------------------------------------------------------------- loading
def base_preds(P: Paths, model: str = "qwen25vl_3b") -> pd.DataFrame:
    return load_predictions(P.e0 / model / "predictions.csv")


def train_info(P: Paths, model: str, run: str) -> dict:
    return json.load(open(P.ladder / model / run / "train.json"))


def preds_file(P: Paths, model: str, run: str, epoch: int | None = None) -> Path:
    d = P.ladder / model / run
    if epoch is not None:
        tj = d / "train.json"
        final = json.load(open(tj))["epochs"] if tj.exists() else None
        if epoch != final:
            return d / "checkpoints" / f"ep{epoch}" / "eval" / "predictions.csv"
    return d / "eval" / "predictions.csv"


def run_preds(P: Paths, model: str, run: str, epoch: int | None = None) -> pd.DataFrame:
    return load_predictions(preds_file(P, model, run, epoch))


def e1_preds(P: Paths, run: str) -> pd.DataFrame:
    d = P.e1 / run
    return load_predictions(d / "eval" / "predictions.csv" if (d / "eval" / "predictions.csv").exists() else d / "predictions.csv")


# ----------------------------------------------------------------------------- the equations
def u_of(conf) -> np.ndarray:
    return logit(np.clip(np.asarray(conf, float), CLIP, 1 - CLIP))


def eq1_fit(base: pd.DataFrame, ft: pd.DataFrame) -> dict:
    """OLS of z_ft on z_b over binary items (A1's fit), with fit quality."""
    m = paired(base, ft)
    mask = binary_mask(m)
    return _eq1(m[mask])


def _eq1(mb: pd.DataFrame) -> dict:
    zb = signed_logit_yes(mb["pred_c_b"], mb["conf_norm_b"])
    zf = signed_logit_yes(mb["pred_c_f"], mb["conf_norm_f"])
    k, b = np.polyfit(zb, zf, 1)
    resid = zf - (k * zb + b)
    r2 = 1 - resid.var() / zf.var() if zf.var() > 0 else float("nan")
    return {"k": float(k), "b": float(b), "r2": float(r2), "resid_sd": float(resid.std()), "n_binary": int(len(mb))}


def x_of(train: dict, epoch: int | None = None) -> float:
    """x = ln(L_1 / L_E). A finished run uses last_epoch_loss; a checkpoint uses that epoch's entry of epoch_losses."""
    l1 = float(train["first_epoch_loss"])
    if epoch is None or epoch == train["epochs"]:
        le = float(train["last_epoch_loss"])
    else:
        if "epoch_losses" not in train:
            raise KeyError(f"train.json of {train.get('rung', '?')} has no epoch_losses; needed for epoch {epoch}")
        le = float(train["epoch_losses"][epoch - 1])
    return float(np.log(l1 / le))


def fit_through_origin(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float((x * y).sum() / (x * x).sum())


def cw_hat(base: pd.DataFrame, k: float, tau: float = TAU, binary_only: bool = True) -> float:
    """Eq. 3: the base's wrong answers, with their confidence log-odds multiplied by k."""
    mask = binary_mask(base) if binary_only else np.ones(len(base), bool)
    conf, wrong = base["conf_norm"].to_numpy()[mask], 1 - base["correct_c"].to_numpy()[mask]
    sharpened = apply_temperature(conf, 1.0 / k)
    return float(np.mean((wrong == 1) & (sharpened >= tau)))


def cw_observed(df: pd.DataFrame, tau: float = TAU, binary_only: bool = True) -> float:
    mask = binary_mask(df) if binary_only else np.ones(len(df), bool)
    return cw_rate(df["conf_norm"].to_numpy()[mask], df["correct_c"].to_numpy()[mask], tau)


# ----------------------------------------------------------------------------- verdicts
def p1_verdict(arms: pd.DataFrame) -> dict:
    """arms: one row per held-out arm with k_pred, k_obs (seed means)."""
    rel = (arms.k_pred - arms.k_obs).abs() / arms.k_obs
    ok = rel <= P1_TOL
    c_ok = bool(ok[arms.arm == "C"].all()) and (arms.arm == "C").any()
    return {"n_within": int(ok.sum()), "n_arms": int(len(arms)), "C_within": c_ok,
            "pass": bool(ok.sum() >= P1_MIN_ARMS and c_ok)}


def p2_verdict(arms: pd.DataFrame, pred_col: str = "cw_pred") -> dict:
    mae = float((arms[pred_col] - arms.cw_obs).abs().mean())
    rho = float(spearmanr(arms[pred_col], arms.cw_obs).correlation)
    return {"mae": mae, "spearman": rho, "pass": bool(mae <= P2_MAE and rho >= P2_RHO)}


def p3_verdict(dk_ls: float, dk_ce: float) -> dict:
    ok = dk_ce > 0 and dk_ls < P3_RATIO * dk_ce
    return {"dk_lsg": dk_ls, "dk_epg": dk_ce, "ratio": dk_ls / dk_ce if dk_ce else float("nan"), "pass": bool(ok)}


def removed_share(cw_ft: float, cw_fixed: float, cw_base: float) -> float:
    return (cw_ft - cw_fixed) / (cw_ft - cw_base) if abs(cw_ft - cw_base) > 1e-12 else float("nan")


# ----------------------------------------------------------------------------- P4: the label-free fix
def fold_of(keys) -> np.ndarray:
    return np.array([int(hashlib.sha256(str(k).encode()).hexdigest(), 16) % 2 for k in keys])


def labelfree_fix(base: pd.DataFrame, ft: pd.DataFrame, tau: float = TAU) -> dict:
    """Two image folds. k-hat from the other fold's binary items (no labels); every item of the fold is rescaled u -> u / k-hat.
    Beside it: out-of-fold temperature scaling fitted with labels on the same folds, and the A12 floor."""
    m = paired(base, ft)
    fold = fold_of(m.image_key)
    conf_f, corr_f = m.conf_norm_f.to_numpy(), m.correct_c_f.to_numpy()
    fixed, ts, khat, temps = conf_f.copy(), conf_f.copy(), [], []
    is_bin = binary_mask(m)
    for f in (0, 1):
        tr, te = fold != f, fold == f
        k = _eq1(m[tr & is_bin])["k"]
        T = fit_temperature(conf_f[tr], corr_f[tr])
        fixed[te] = apply_temperature(conf_f[te], k)
        ts[te] = apply_temperature(conf_f[te], T)
        khat.append(k), temps.append(T)
    floor = a12_split(m.conf_norm_b.to_numpy(), m.correct_c_b.to_numpy(), conf_f, corr_f, tau)["H_floor"]
    return {"cw_base": cw_rate(m.conf_norm_b, m.correct_c_b, tau), "cw_ft": cw_rate(conf_f, corr_f, tau),
            "cw_fixed": cw_rate(fixed, corr_f, tau), "cw_ts_labelled": cw_rate(ts, corr_f, tau), "a12_floor": floor,
            "k_hat_fold0": khat[0], "k_hat_fold1": khat[1], "T_fold0": temps[0], "T_fold1": temps[1],
            "conf_fixed": fixed}


def p4_table(P: Paths, model: str, arms: dict) -> pd.DataFrame:
    base = base_preds(P, model)
    rows = []
    for arm, n in arms.items():
        for s in range(n):
            run = run_name(arm, s)
            r = labelfree_fix(base, run_preds(P, model, run))
            r.pop("conf_fixed")
            rows.append({"model": model, "arm": arm, "seed": s, "run": run, **r})
    return pd.DataFrame(rows)


def p4_summary(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["model", "arm"])
    s = g[["cw_base", "cw_ft", "cw_fixed", "cw_ts_labelled", "a12_floor"]].mean()
    s["n_seeds"] = g.size()
    for col, name in [("cw_fixed", "share_fixed"), ("cw_ts_labelled", "share_ts_labelled"), ("a12_floor", "share_a12_floor")]:
        s[name] = [removed_share(r.cw_ft, r[col], r.cw_base) for _, r in s.iterrows()]
    return s.reset_index()


def p4_cross_dataset(P: Paths) -> dict:
    """Section 5.5, across datasets. Battery -> OM7 runs; OM7 -> battery cannot (OM7 has no binary items)."""
    e1_base = e1_preds(P, "R0")
    n_bin = int(binary_mask(e1_base).sum())
    out = {"om7_binary_items": n_bin, "om7_to_battery": "not run: the Eq. 1 fit needs binary items and OM7 has none"
           if n_bin == 0 else "not implemented"}
    base = base_preds(P)
    rows = []
    for orig, rt in E1_RETRAIN.items():
        k = eq1_fit(base, run_preds(P, "qwen25vl_3b", orig))["k"]
        e1 = e1_preds(P, rt)
        m = paired(e1_base, e1)
        fixed = apply_temperature(m.conf_norm_f, k)
        rows.append({"battery_run": orig, "om7_run": rt, "k_hat_battery": k, "cw_base": cw_rate(m.conf_norm_b, m.correct_c_b),
                     "cw_ft": cw_rate(m.conf_norm_f, m.correct_c_f), "cw_fixed": cw_rate(fixed, m.correct_c_f)})
    df = pd.DataFrame(rows)
    df["arm"] = df.battery_run.str[0].map({"R": "R2", "C": "C"})
    summ = df.groupby("arm")[["cw_base", "cw_ft", "cw_fixed"]].mean()
    summ["share_fixed"] = [removed_share(r.cw_ft, r.cw_fixed, r.cw_base) for _, r in summ.iterrows()]
    out["battery_to_om7_runs"] = df.to_dict("records")
    out["battery_to_om7_arms"] = summ.reset_index().to_dict("records")
    return out


# ----------------------------------------------------------------------------- P1-P3 and secondaries
def required_fit_files(P: Paths) -> list[Path]:
    need = []
    for runs, eps in ((EPG_RUNS, EPG_EPOCHS), (LSG_RUNS, LSG_EPOCHS)):
        for run in runs:
            need.append(P.ladder / "qwen25vl_3b" / run / "train.json")
            need += [preds_file(P, "qwen25vl_3b", run, e) for e in eps]
    return need


def grid_points(P: Paths, model: str, runs, epochs, base) -> pd.DataFrame:
    rows = []
    for s, run in enumerate(runs):
        tr = train_info(P, model, run)
        for e in epochs:
            ft = run_preds(P, model, run, e)
            rows.append({"model": model, "run": run, "seed": s, "epoch": e, "x": x_of(tr, e), **eq1_fit(base, ft),
                         "cw_obs_bin": cw_observed(ft), "cw_obs_all": cw_observed(ft, binary_only=False)})
    return pd.DataFrame(rows)


def predict_runs(P: Paths, model: str, arms: dict, base, beta: float, beta_e: float | None = None) -> pd.DataFrame:
    rows = []
    for arm, n in arms.items():
        for s in range(n):
            run = run_name(arm, s)
            tr, ft = train_info(P, model, run), run_preds(P, model, run)
            x = x_of(tr)
            fit = eq1_fit(base, ft)
            k_pred = 1 + beta * x
            row = {"model": model, "arm": arm, "seed": s, "run": run, "x": x, "epochs": tr["epochs"], "k_obs": fit["k"],
                   "b_obs": fit["b"], "r2": fit["r2"], "k_pred": k_pred,
                   "cw_obs": cw_observed(ft), "cw_pred": cw_hat(base, k_pred), "cw_oracle": cw_hat(base, fit["k"]),
                   "cw_obs_all": cw_observed(ft, binary_only=False), "cw_pred_all": cw_hat(base, k_pred, binary_only=False)}
            if beta_e is not None:
                row["k_pred_passes"] = 1 + beta_e * np.log(tr["epochs"])
            rows.append(row)
    return pd.DataFrame(rows)


def arm_means(runs: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in runs.columns if c not in ("model", "arm", "seed", "run")]
    g = runs.groupby("arm", sort=False)
    out = g[cols].mean()
    out["n_seeds"] = g.size()
    return out.reset_index()


def loss_budget(base, beta: float, budget: float = BUDGET) -> dict:
    """Section 5.6: the largest x with cw_hat(1 + beta x) <= base binary cw + budget."""
    target = cw_observed(base) + budget
    f = lambda x: cw_hat(base, 1 + beta * x) - target
    hi = 1.0
    while f(hi) <= 0 and hi < 64:
        hi *= 2
    x_star = float(brentq(f, 0.0, hi)) if f(0.0) < 0 < f(hi) else float("nan")
    return {"x_star": x_star, "loss_ratio_floor": float(np.exp(-x_star)), "k_at_budget": 1 + beta * x_star,
            "cw_base_bin": cw_observed(base), "budget": budget}


def run_fit(P: Paths) -> dict:
    missing = [str(p) for p in required_fit_files(P) if not p.exists()]
    if missing:
        raise SystemExit(f"P1-P3 wait for every EPG and LSG run (note section 7). Missing {len(missing)}, e.g. {missing[:3]}")
    base = base_preds(P)
    epg = grid_points(P, "qwen25vl_3b", EPG_RUNS, EPG_EPOCHS, base)
    lsg = grid_points(P, "qwen25vl_3b", LSG_RUNS, LSG_EPOCHS, base)
    beta = fit_through_origin(epg.x, epg.k - 1)
    pos = epg.epoch > 1
    beta_e = fit_through_origin(np.log(epg.epoch[pos]), epg.k[pos] - 1)
    held = predict_runs(P, "qwen25vl_3b", HELD_OUT, base, beta, beta_e)
    arms = arm_means(held)
    p1, p2 = p1_verdict(arms), p2_verdict(arms)
    p2_oracle = p2_verdict(arms, "cw_oracle")
    p2_all = p2_verdict(arms.assign(cw_obs=arms.cw_obs_all), "cw_pred_all")
    rival = p1_verdict(arms.assign(k_pred=arms.k_pred_passes))
    dk = lambda d: float((d[d.epoch == 10].set_index("seed").k - d[d.epoch == 2].set_index("seed").k).mean())
    p3 = p3_verdict(dk(lsg), dk(epg))
    by_epoch = pd.concat([epg.assign(block="EPG"), lsg.assign(block="LSG")]).groupby(["block", "epoch"])[
        ["k", "cw_obs_bin", "cw_obs_all", "x"]].mean().reset_index()
    out = {"beta": beta, "beta_passes_rival": beta_e, "P1": p1, "P2": p2, "P2_with_k_obs": p2_oracle,
           "P2_all_items": p2_all, "rival_passes_P1_rule": rival, "P3": p3, "loss_budget": loss_budget(base, beta)}
    # secondary 4: InternVL (beta_I from EPGI) and Qwen3-VL (Qwen2.5-VL's beta)
    sec4 = {}
    epgi_files = [preds_file(P, "internvl35_2b", EPGI_RUN, e) for e in EPGI_EPOCHS]
    if all(f.exists() for f in epgi_files):
        bi = base_preds(P, "internvl35_2b")
        pts = grid_points(P, "internvl35_2b", [EPGI_RUN], EPGI_EPOCHS, bi)
        beta_i = fit_through_origin(pts.x, pts.k - 1)
        sec4["internvl35_2b"] = {"beta_I": beta_i, "points": pts.to_dict("records"),
                                 "arms": arm_means(predict_runs(P, "internvl35_2b", {"R2": 3, "C": 3}, bi, beta_i)).to_dict("records")}
    else:
        sec4["internvl35_2b"] = "EPGI not evaluated yet"
    bq = base_preds(P, "qwen3vl_2b")
    sec4["qwen3vl_2b"] = {"beta_used": beta,
                          "arms": arm_means(predict_runs(P, "qwen3vl_2b", {"R2": 3, "C": 3}, bq, beta)).to_dict("records")}
    out["secondary_4"] = sec4
    P.out.mkdir(parents=True, exist_ok=True)
    epg.to_csv(P.out / "fit_epg_points.csv", index=False)
    lsg.to_csv(P.out / "fit_lsg_points.csv", index=False)
    held.to_csv(P.out / "heldout_runs.csv", index=False)
    arms.to_csv(P.out / "heldout_arms.csv", index=False)
    by_epoch.to_csv(P.out / "by_epoch.csv", index=False)
    (P.out / "fit_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def run_p4(P: Paths) -> dict:
    runs = pd.concat([p4_table(P, "qwen25vl_3b", P4_ARMS)] +
                     [p4_table(P, m, {"R2": 3, "C": 3}) for m in D2_MODELS], ignore_index=True)
    summ = p4_summary(runs)
    q = summ[summ.model == "qwen25vl_3b"].set_index("arm")
    verdict = {"share_R2": float(q.loc["R2", "share_fixed"]), "share_C": float(q.loc["C", "share_fixed"]),
               "threshold": P4_SHARE,
               "pass": bool(q.loc["R2", "share_fixed"] >= P4_SHARE and q.loc["C", "share_fixed"] >= P4_SHARE)}
    out = {"P4": verdict, "arms": summ.to_dict("records"), "cross_dataset": p4_cross_dataset(P)}
    P.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(P.out / "p4_runs.csv", index=False)
    summ.to_csv(P.out / "p4_arms.csv", index=False)
    (P.out / "p4_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["p4", "fit"])
    ap.add_argument("--out", default=str(Paths.out))
    a = ap.parse_args(argv)
    P = Paths(out=Path(a.out))
    if a.what == "p4":
        out = run_p4(P)
        v = out["P4"]
        print(f"P4 label-free fix (Qwen2.5-VL, five seeds): removed share R2 {v['share_R2']:.3f}, C {v['share_C']:.3f}; "
              f"threshold {v['threshold']}: {'PASS' if v['pass'] else 'FAIL'}")
        print(pd.DataFrame(out["arms"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        cd = out["cross_dataset"]
        print("OM7 -> battery:", cd["om7_to_battery"])
        print(pd.DataFrame(cd["battery_to_om7_arms"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    else:
        out = run_fit(P)
        print(json.dumps({k: out[k] for k in ("beta", "P1", "P2", "P2_with_k_obs", "P3", "loss_budget")}, indent=2, default=float))
    print(f"wrote {P.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
