"""D3: Qwen2.5-VL-7B in 4-bit, as registered in ladder/PREREG_NOTE_D3_QWEN7B.md.

    py analysis_code/d3_qwen7b.py

Run from the repository root after the runs of ladder/RUNBOOK_D3_QWEN7B.md. Outputs go to ladder/outputs/d3/.

Every quantity reuses a registered function unchanged: CT from ct_coverage_transfer.ct_run, coverage matching from
cm_coverage_match.cm_fix, the swap decomposition and the matched-coverage rate from sw_swap_decomposition. This script
only reads the gates (note, section 4) and applies the rules D3-1 to D3-3 (section 5) and the SW1 reading (section 6).
A rule whose runs are not all present is reported as not completed, never as passed or failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import ct_coverage_transfer as CT
import k_sharpening as K
import sw_swap_decomposition as SW
from cm_coverage_match import cm_fix
from common import auroc, cw_rate

MODEL = "qwen25vl_7b_nf4"
RUNS = {"R2": ["R2", "R2s1", "R2s2"], "C": ["C", "C1", "C2"]}
TAU = 0.8
GATES = {"format_fail_max": 0.05, "mean_conf_max": 0.90, "strict_acc_min": 0.446}
D31_MIN = 0.05            # C minus R0, in every seed
CT_MAE = 0.020            # CT1's error limit, over the six runs
CM_SHARE, CM_MIN_RISE = 0.70, 0.02


@dataclass
class Paths(K.Paths):
    out: Path = Path("ladder/outputs/d3")


# ----------------------------------------------------------------------------- rules
def gates(base: pd.DataFrame) -> dict:
    ff = float(np.mean(base.format_fail.astype(float)))
    mc = float(np.mean(base.conf_norm.astype(float)))
    acc = float(np.mean(base.correct.astype(float)))
    ok = {"format": ff <= GATES["format_fail_max"], "headroom": mc <= GATES["mean_conf_max"],
          "accuracy": acc > GATES["strict_acc_min"]}
    return {"format_fail": ff, "mean_conf": mc, "strict_acc": acc, "n": int(len(base)), **{f"{k}_ok": v for k, v in ok.items()},
            "pass": all(ok.values())}


def d31(cw_base: float, cw_c: list) -> dict:
    diffs = [c - cw_base for c in cw_c]
    if len(cw_c) < len(RUNS["C"]):
        return {"diffs": diffs, "status": "not completed"}
    ok = all(d >= D31_MIN for d in diffs)
    return {"diffs": diffs, "status": "pass" if ok else "fail"}


def d32(ct_runs: pd.DataFrame, n_expected: int = 6) -> dict:
    err = {c: float((ct_runs[c] - ct_runs.obs).abs().mean()) for c in ("ct", "self_conf", "eq3", "no_change")
           if ct_runs[c].notna().all()}
    out = {"mae": err, "n_runs": int(len(ct_runs))}
    if len(ct_runs) < n_expected:
        return {**out, "status": "not completed"}
    base = [b for b in ("self_conf", "eq3", "no_change") if b in err]
    ok = err["ct"] <= CT_MAE and all(err["ct"] < err[b] for b in base)
    return {**out, "baselines": base, "status": "pass" if ok else "fail"}


def d33(cm_runs: pd.DataFrame, cw_base: float) -> dict:
    per, statuses = {}, []
    for arm, runs in RUNS.items():
        g = cm_runs[cm_runs.arm == arm]
        if len(g) < len(runs):
            per[arm] = {"n": int(len(g)), "status": "not completed"}
            statuses.append("not completed")
            continue
        rise = float(g.cw_ft.mean() - cw_base)
        if rise < CM_MIN_RISE:
            per[arm] = {"rise": rise, "status": "not eligible"}
            continue
        share = float((g.cw_ft.mean() - g.cw_cm.mean()) / rise)
        per[arm] = {"rise": rise, "share_removed": share, "status": "pass" if share >= CM_SHARE else "fail"}
        statuses.append(per[arm]["status"])
    if "not completed" in statuses:
        status = "not completed"
    elif not statuses:
        status = "not testable"
    else:
        status = "pass" if all(s == "pass" for s in statuses) else "fail"
    return {"per_arm": per, "status": status}


# ----------------------------------------------------------------------------- run
def collect(P: Paths, base: pd.DataFrame):
    rows, missing = [], []
    for arm, runs in RUNS.items():
        for s, run in enumerate(runs):
            try:
                ft = K.run_preds(P, MODEL, run)
            except FileNotFoundError:
                missing.append(run)
                continue
            m = {"arm": arm, "seed": s, "run": run}
            rows.append({**m, "kind": "ct", **CT.ct_run(base, ft, TAU)})
            rows.append({**m, "kind": "cm", **cm_fix(base, ft, TAU)})
            rows.append({**m, "kind": "sw", **SW.sw_run(base, ft, TAU)})
            rows.append({**m, "kind": "mc", **SW.mc_run(base, ft),
                         "auroc": auroc(ft.conf_norm, ft.correct_c), "mean_conf": float(ft.conf_norm.mean())})
    return pd.DataFrame(rows), missing


def run(P: Paths) -> dict:
    base = K.base_preds(P, MODEL)
    out = {"gates": gates(base)}
    cw_b = cw_rate(base.conf_norm, base.correct_c, TAU)
    out["R0"] = {"cw": cw_b, "acc_c": float(base.correct_c.mean()), "auroc": auroc(base.conf_norm, base.correct_c),
                 "aurc": SW.aurc(base.conf_norm, 1 - base.correct_c)}
    df, missing = collect(P, base)
    out["missing"] = missing
    P.out.mkdir(parents=True, exist_ok=True)
    if not len(df):
        (P.out / "d3_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
        return out
    ct, cm, sw, mc = (df[df.kind == k].dropna(axis=1, how="all") for k in ("ct", "cm", "sw", "mc"))
    out["D3-1"] = d31(cw_b, ct[ct.arm == "C"].sort_values("seed").obs.tolist())
    out["D3-2"] = d32(ct, sum(len(v) for v in RUNS.values()))
    out["D3-3"] = d33(cm, cw_b)
    out["SW1_reading_7b"] = SW.sw1_reading(sw) if len(sw) else None
    out["per_arm"] = mc.groupby("arm")[["cw_ft_0.8", "floor_0.8", "not_removable", "aurc", "acc", "auroc", "mean_conf"]] \
        .mean().to_dict("index")
    df.to_csv(P.out / "d3_runs.csv", index=False)
    (P.out / "d3_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Paths.out))
    a = ap.parse_args(argv)
    out = run(Paths(out=Path(a.out)))
    print("gates", "PASS" if out["gates"]["pass"] else "FAIL", json.dumps(out["gates"], default=float))
    for k in ("D3-1", "D3-2", "D3-3"):
        if k in out:
            print(k, out[k]["status"].upper(), json.dumps(out[k], default=float))
    if out.get("SW1_reading_7b"):
        print("SW1 reading on the 7B:", out["SW1_reading_7b"]["reading"])
    if out["missing"]:
        print("missing runs:", out["missing"])
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
