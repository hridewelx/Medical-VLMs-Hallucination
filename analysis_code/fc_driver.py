"""FC driver: write forecasts from the sketches, then (separately) score them (PREREG_NOTE_FC_FORECAST.md).

  py analysis_code/fc_driver.py forecast --model qwen25vl_3b --phase pilot     # reads no outcome of any run
  py analysis_code/fc_driver.py forecast --model qwen25vl_3b --phase 1 desc
  py analysis_code/fc_driver.py score    --model qwen25vl_3b

`forecast` reads the units (ladder/outputs/fc/<model>/), the plan (ladder/fc_plans/<model>.json), the pool, each run's
schedule fields (epochs, lr, accum, seed from train.json; from the config when the run has not trained) and the base's
committed predictions. It never reads a fine-tuned run's predictions or losses. `score` reads them, and only for
runs whose forecast file already exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "ladder"))

import fc_forecast as F                                                    # noqa: E402
import k_sharpening as K                                                   # noqa: E402
from common import binary_mask, cw_rate, signed_logit_yes, paired          # noqa: E402

FC_OUT = REPO / "ladder" / "outputs" / "fc"
PLANS = REPO / "ladder" / "fc_plans"
SCHED_KEYS = ("epochs", "lr", "accum", "seed")
NOISE_LIMIT = {"cw_ct": 0.005, "k": 0.05}          # sketch-noise rule (note section 4)
PILOT_RHO, PILOT_K_TOL = 0.30, 0.30                 # pilot gate (note section 6)


def schedule_for(spec: dict, run_dir: Path) -> F.Schedule:
    """From the run's train.json when it has trained (schedule fields only), else from its config."""
    tj = run_dir / "train.json"
    if tj.exists():
        t = json.load(open(tj))
        return F.Schedule(epochs=int(t["epochs"]), seed=int(t["seed"]), lr=float(t["lr"]), accum=int(t["accum"]))
    return F.schedule_from_config(json.load(open(REPO / "ladder" / spec["config"])), int(spec["seed"]))


def train_ids_for(spec: dict, pool: list) -> list:
    import fc_gradients as FG
    return [r["pool_id"] for r in FG.rows_for(spec, pool)]


def load_pool():
    from config import load_config, LPaths
    from train_rung import load_pool as lp
    return lp(LPaths(load_config(None)))[0]


def forecast(model: str, phases, vscale: bool = True) -> list:
    plan = json.load(open(PLANS / f"{model}.json"))
    folder = FC_OUT / model
    U = F.load_units(folder)
    ref_norm2 = json.load(open(folder / "preconditioner.json"))["ref_norm2"]
    base = K.base_preds(K.Paths(), model)
    pool = load_pool()
    rows = []
    for spec in plan["runs"]:
        if spec["phase"] not in phases:
            continue
        out_f = folder / "forecasts" / f"{spec['run']}.json"
        if out_f.exists():
            continue
        sched = schedule_for(spec, REPO / "ladder" / "outputs" / "ladder" / model / spec["run"])
        ids = train_ids_for(spec, pool)
        at = K.EPG_EPOCHS if spec["arm"] == "EPG" else (K.EPGI_EPOCHS if spec["arm"] == "EPGI" else None)
        fc = F.forecast_run(U, ids, sched, ref_norm2, base, vscale=vscale, at_epochs=at)
        noise = F.sketch_noise(U, ids, sched, ref_norm2, base, vscale=vscale)
        rec = {"model": model, **spec, "schedule": {k: getattr(sched, k) for k in SCHED_KEYS},
               **{k: fc[k] for k in ("k", "b", "r2", "kappa", "kappa_base", "cw_ct", "cw_direct", "knob_slope", "knob_r2",
                                     "epoch_loss", "steps", "clipped_steps", "n_train", "n_eval")}, **noise}
        if at:
            final = {k: fc[k] for k in ("k", "kappa", "cw_ct", "cw_direct")}
            rec["by_epoch"] = {str(e): (final if e == sched.epochs else
                                        {k: fc["by_epoch"][e][k] for k in ("k", "kappa", "cw_ct", "cw_direct")}) for e in at}
        out_f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(out_f, "w"), indent=1)
        np.savez(folder / "forecasts" / f"{spec['run']}_delta.npz", uid=np.array(fc["eval_ids"]), kind=fc["kind"],
                 v0=fc["v0"], delta=fc["delta"])
        rows.append(rec)
        print(f"[fc] forecast {model}/{spec['run']}: k {rec['k']:.3f}, kappa {rec['kappa']:.3f}, cw {100 * rec['cw_ct']:.2f}"
              f" (+/- {100 * rec['se_cw_ct']:.2f} sketch)")
    return rows


def observed(model: str, run: str, base: pd.DataFrame, epoch: int | None = None) -> dict:
    ft = K.run_preds(K.Paths(), model, run, epoch)
    m = paired(base, ft)
    return {"k_obs": K.eq1_fit(base, ft)["k"], "cw_obs": cw_rate(ft["conf_norm"], ft["correct_c"]),
            "cw_base": cw_rate(base["conf_norm"], base["correct_c"]), "_paired": m}


def score(model: str) -> dict:
    plan = json.load(open(PLANS / f"{model}.json"))
    folder = FC_OUT / model
    base = K.base_preds(K.Paths(), model)
    runs = []
    for spec in plan["runs"]:
        f = folder / "forecasts" / f"{spec['run']}.json"
        if not f.exists() or not (REPO / "ladder" / "outputs" / "ladder" / model / spec["run"] / "eval").exists():
            continue
        fc = json.load(open(f))
        ob = observed(model, spec["run"], base)
        tr = K.train_info(K.Paths(), model, spec["run"])
        bl = F.baselines(base["conf_norm"], base["correct_c"], K.x_of(tr), int(tr["epochs"]))
        row = {"run": spec["run"], "arm": spec["arm"], "phase": spec["phase"], "k_pred": fc["k"], "cw_pred": fc["cw_ct"],
               "cw_direct": fc["cw_direct"], "kappa_pred": fc["kappa"], "se_cw": fc["se_cw_ct"], "se_k": fc["se_k"],
               "knob_slope": fc["knob_slope"], "knob_r2": fc["knob_r2"], "k_obs": ob["k_obs"], "cw_obs": ob["cw_obs"],
               "cw_base": ob["cw_base"], **bl, "loss_pred_first": fc["epoch_loss"][0], "loss_pred_last": fc["epoch_loss"][-1],
               "loss_obs_first": tr["first_epoch_loss"], "loss_obs_last": tr["last_epoch_loss"]}
        if spec["phase"] == "pilot":
            d = np.load(folder / "forecasts" / f"{spec['run']}_delta.npz", allow_pickle=False)
            pm = ob["_paired"]; pm = pm[binary_mask(pm)]
            dz = pd.Series(signed_logit_yes(pm["pred_c_f"], pm["conf_norm_f"]) - signed_logit_yes(pm["pred_c_b"], pm["conf_norm_b"]),
                           index=pm["uid"])
            pred = pd.Series(d["delta"], index=d["uid"])
            common = dz.index.intersection(pred.index)
            row["item_spearman"] = float(spearmanr(pred[common], dz[common])[0])
        if "by_epoch" in fc:
            row["by_epoch"] = {e: {**v, **{k: val for k, val in observed(model, spec["run"], base, int(e)).items() if k != "_paired"}}
                               for e, v in fc["by_epoch"].items()}
        runs.append(row)
    df = pd.DataFrame(runs)
    out = {"model": model, "n_runs": len(df)}
    if len(df):
        ph1 = df[df["phase"] == "1"]
        if len(ph1):
            num = [c for c in ph1.columns if c not in ("run", "arm", "phase", "by_epoch") and np.issubdtype(ph1[c].dtype, np.number)]
            arms = ph1.groupby("arm")[num].mean().reset_index()
            arms.to_csv(folder / "score_arms.csv", index=False)
            out["phase1"] = F.pass_rules(arms)
        pil = df[df["phase"] == "pilot"]
        if len(pil):
            r = pil.iloc[0]
            out["pilot"] = {"item_spearman": r["item_spearman"], "k_pred": r["k_pred"], "k_obs": r["k_obs"],
                            "rho_ok": bool(r["item_spearman"] >= PILOT_RHO),
                            "k_ok": bool(abs(r["k_pred"] - r["k_obs"]) <= PILOT_K_TOL * abs(r["k_obs"]))}
            out["pilot"]["pass"] = out["pilot"]["rho_ok"] and out["pilot"]["k_ok"]
        df.drop(columns=[c for c in ("by_epoch",) if c in df]).to_csv(folder / "score_runs.csv", index=False)
        json.dump({r["run"]: r["by_epoch"] for r in runs if "by_epoch" in r}, open(folder / "score_by_epoch.json", "w"), indent=1)
    json.dump(out, open(folder / "score_summary.json", "w"), indent=1, default=float)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["forecast", "score"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", nargs="+", default=["1"], choices=["1", "desc", "pilot"])
    a = ap.parse_args(argv)
    if a.mode == "forecast":
        forecast(a.model, set(a.phase))
    else:
        print(json.dumps(score(a.model), indent=1, default=float))


if __name__ == "__main__":
    main()
