"""Holm correction over the fixed family of pre-registered tests. CPU only.

Family (defined in the prereg clarification, committed BEFORE this script is run):
  paired by seed, two-sided paired t-test with 2 degrees of freedom (3 seeds), on cw@0.8:
    F1  H2 raw        RADC500 - RADB500
    F2  H2 scaled     RADC500 - RADB500   (cross-fitted temperature-scaled cw@0.8)
    F3  distill raw   DIST500 - R2
    F4  distill scaled DIST500 - R2
    F5  LR low        LRA500 - R2
    F6  LR high       LRB500 - R2
  plus the two p-values already written by medvh_table.py:
    F7  H3a (bootstrap p), F8  H3b (visual-category paired t p)
The verdict column applies each addendum's own prediction. F4 is an equivalence-style prediction ("indistinguishable
after scaling"): it is judged on the unadjusted interval crossing zero, not on a p-value, and is listed for completeness.

  py claims_holm.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from medvh_table import holm, p_t_df2  # noqa: E402
from transplant_decomp import aligned, load_preds, seed_interval  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TAU = 0.8


def suffix(s):
    return "" if s == 0 else f"s{s}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--r0", default=str(REPO / "e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv"))
    ap.add_argument("--h3", default=str(REPO / "ladder/outputs/medvh/medvh_h3.json"))
    ap.add_argument("--out", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b/claims_holm.csv"))
    a = ap.parse_args()
    mdir = Path(a.model_dir)
    r0 = load_preds(a.r0)
    scaled = {r["rung"]: float(r["cw08_scaled"]) for r in csv.DictReader(open(mdir / "temperature_xfit_table.csv"))}
    cache = {}

    def raw(name):
        if name not in cache:
            conf, corr = aligned(load_preds(mdir / name / "eval" / "predictions.csv"), r0)
            cache[name] = float(np.mean((corr == 0) & (conf >= TAU)))
        return cache[name]

    spec = [("F1 H2 raw (RADC500 - RADB500)", "RADC500", "RADB500", raw),
            ("F2 H2 scaled (RADC500 - RADB500)", "RADC500", "RADB500", scaled.get),
            ("F3 distill raw (DIST500 - R2)", "DIST500", "R2", raw),
            ("F4 distill scaled (DIST500 - R2)", "DIST500", "R2", scaled.get),
            ("F5 LR low (LRA500 - R2)", "LRA500", "R2", raw),
            ("F6 LR high (LRB500 - R2)", "LRB500", "R2", raw)]
    rows = []
    for label, an, bn, fn in spec:
        d = np.array([fn(an + suffix(s)) - fn(bn + suffix(s)) for s in (0, 1, 2)])
        sd = d.std(ddof=1)
        t = float(d.mean() / (sd / np.sqrt(3))) if sd > 0 else float("inf")
        lo, hi = seed_interval(d)
        rows.append(dict(claim=label, mean=float(d.mean()), lo=lo, hi=hi, p=p_t_df2(t)))
    h3 = json.load(open(a.h3))
    rows.append(dict(claim="F7 H3a (calibration channel)", mean=h3["H3a"]["diff"], lo=h3["H3a"]["boot_ci95"][0], hi=h3["H3a"]["boot_ci95"][1],
                     p=h3["H3a"]["p"], rule=h3["H3a"]["interval_rule_met"]))
    vis = h3["H3b"]["by_category"]["visual"]
    rows.append(dict(claim="F8 H3b (visual, RADC500 - RADB500)", mean=vis["mean"], lo=vis["lo"], hi=vis["hi"], p=h3["H3b"]["p"],
                     rule=h3["H3b"]["interval_rule_met"]))

    family = [i for i, r in enumerate(rows) if not r["claim"].startswith("F4")]   # F4 is equivalence-style, not in the Holm family
    adj = holm([rows[i]["p"] for i in family])
    for i, ap_ in zip(family, adj):
        rows[i]["p_holm"] = ap_
    rows[[i for i, r in enumerate(rows) if r["claim"].startswith("F4")][0]]["p_holm"] = float("nan")

    raw_h2_mean = rows[0]["mean"]

    def verdict(r):
        c, ph = r["claim"], r.get("p_holm", float("nan"))
        sig = ph < 0.05
        if c.startswith("F1"):
            if r["mean"] >= 0.03 and sig:
                return "prediction MET (>= +3 pts, significant after Holm)"
            if sig and r["mean"] < 0:
                return "REVERSAL, significant after Holm (concentrated is lower)"
            return "prediction NOT met" + ("" if not sig else " (effect smaller than +3 pts)")
        if c.startswith("F2"):
            same = np.sign(r["mean"]) == np.sign(raw_h2_mean)
            return "effect persists under scaling" if sig and same else "effect does NOT persist under scaling"
        if c.startswith("F3"):
            return "MET (below zero, significant after Holm)" if r["hi"] < 0 and sig else "NOT met"
        if c.startswith("F4"):
            return "MET (interval crosses zero)" if r["lo"] <= 0 <= r["hi"] else "NOT met (a difference remains after scaling)"
        if c.startswith("F5"):
            return "ordering MET (LRA < R2)" if r["mean"] < 0 and sig else "ordering NOT shown"
        if c.startswith("F6"):
            return "ordering MET (LRB > R2)" if r["mean"] > 0 and sig else "ordering NOT shown"
        return "SUPPORTED" if r["rule"] and sig else "NOT supported"

    for r in rows:
        r["verdict"] = verdict(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["claim", "mean", "lo", "hi", "p", "p_holm", "verdict"], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("wrote", a.out, f"(Holm family of {len(family)})\n")
    print(f"{'claim':38s} {'mean':>8s} {'interval':>22s} {'p':>7s} {'p_Holm':>7s}  verdict")
    for r in rows:
        ph = "  n/a" if np.isnan(r["p_holm"]) else f"{r['p_holm']:.3f}"
        print(f"{r['claim']:38s} {r['mean']:+8.4f} [{r['lo']:+8.4f},{r['hi']:+8.4f}] {r['p']:7.3f} {ph:>7s}  {r['verdict']}")


if __name__ == "__main__":
    main()
