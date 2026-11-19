"""Figures drawn ONLY from committed aggregate tables (no per-item data, no MedVH item text). CPU only.

  fig1_decomposition   per arm: the rise in cw@0.8 split into confidence inflation and accuracy loss (transplant_arms.csv)
  fig2_raw_vs_scaled   per arm: raw cw@0.8 against cross-fitted temperature-scaled cw@0.8 (transplant_runs.csv, temperature_xfit_table.csv)
  fig3_medvh_h3a       battery change in ECE against MedVH rise, per category, one point per adapter run (medvh_runs.csv, medvh_h3.json)
  fig4_contrasts       the pre-registered paired contrasts with seed intervals and Holm-adjusted p (claims_holm.csv)

  py make_figures.py            # writes PNG and PDF into ladder/outputs/figures/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ARMS = ["R1", "R2", "R3", "R4", "C", "S500", "S1000", "MIX500", "PATH500", "RADB500", "RADC500", "LRA500", "LRB500",
        "DIST500", "DIST2000"]
LABEL = {"R1": "R1\n100", "R2": "R2\n500", "R3": "R3\n2,000", "R4": "R4\n10,000", "C": "C\n100 x 10 ep", "S500": "S500\nSLAKE",
         "S1000": "S1000\nSLAKE", "MIX500": "MIX500\n50% SLAKE", "PATH500": "PATH500\n0% SLAKE",
         "RADB500": "stratified\n500", "RADC500": "concentrated\n500", "LRA500": "lr 5e-5\n500",
         "LRB500": "lr 2e-4\n500", "DIST500": "distilled\n500", "DIST2000": "distilled\n2,000"}
BLUE, ORANGE, GREY, RED = "#2b6cb0", "#dd8452", "#8c8c8c", "#c0392b"


def rungs_of(arm):
    return [arm, "C1", "C2"] if arm == "C" else [arm, arm + "s1", arm + "s2"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def fig1(arms, out):
    rows = {r["arm"]: r for r in arms if abs(float(r["tau"]) - 0.8) < 1e-9}
    use = [a for a in ARMS if a in rows]
    x = np.arange(len(use))
    infl = np.array([float(rows[a]["infl"]) for a in use]) * 100
    accl = np.array([float(rows[a]["acc_loss"]) for a in use]) * 100
    tot = np.array([float(rows[a]["total"]) for a in use]) * 100
    lo = np.array([float(rows[a]["total_seed_lo"]) for a in use]) * 100
    hi = np.array([float(rows[a]["total_seed_hi"]) for a in use]) * 100
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    ax.bar(x, infl, color=BLUE, label="confidence inflation")
    ax.bar(x, accl, bottom=np.where(accl >= 0, infl, 0), color=ORANGE, label="accuracy loss")
    ax.errorbar(x, tot, yerr=[tot - lo, hi - tot], fmt="o", color="black", ms=3, capsize=3, label="total rise, seed interval")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, [LABEL[a] for a in use], fontsize=7, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("rise in cw@0.8 over the base model (points)")
    ax.set_title("Where the extra confident-wrong answers come from (tau = 0.8, mean of 3 seeds)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig1_decomposition")


def fig2(runs, temp, out):
    r08 = next(r for r in runs if abs(float(r["tau"]) - 0.8) < 1e-9)   # the first row is tau 0.7
    cw0 = float(r08["h0"]) * 100
    t = {r["rung"]: float(r["cw08_scaled"]) * 100 for r in temp}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    use = []
    for a in ARMS:
        rows = [r for r in runs if r["arm"] == a and abs(float(r["tau"]) - 0.8) < 1e-9]
        sc = [t[n] for n in rungs_of(a) if n in t]
        if rows and sc:
            use.append((a, [float(r["h1"]) * 100 for r in rows], sc))
    for i, (a, raw, sc) in enumerate(use):
        ax.scatter([i - 0.12] * len(raw), raw, color=RED, s=14, alpha=0.5)
        ax.scatter([i + 0.12] * len(sc), sc, color=BLUE, s=14, alpha=0.5)
        ax.plot([i - 0.12, i + 0.12], [np.mean(raw), np.mean(sc)], color=GREY, lw=1)
        ax.scatter([i - 0.12], [np.mean(raw)], color=RED, s=40, marker="D")
        ax.scatter([i + 0.12], [np.mean(sc)], color=BLUE, s=40, marker="D")
    ax.axhline(cw0, color=RED, ls=":", lw=1, label=f"base, raw ({cw0:.1f}%)")
    if "R0" in t:
        ax.axhline(t["R0"], color=BLUE, ls=":", lw=1, label=f"base, scaled ({t['R0']:.1f}%)")
    ax.set_xticks(range(len(use)), [LABEL[a] for a, _, _ in use], fontsize=8)
    ax.set_ylabel("cw@0.8 (%)")
    ax.set_title("Raw (red) against cross-fitted temperature-scaled (blue) confident-wrong rate; diamonds are seed means")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig2_raw_vs_scaled")


def fig3(medvh_runs, h3, out):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for cat, color in (("visual", ORANGE), ("knowledge", BLUE)):
        rs = [r for r in medvh_runs if r["category"] == cat and abs(float(r["tau"]) - 0.8) < 1e-9]
        ax.scatter([float(r["battery_d_ece"]) for r in rs], [float(r["rise"]) * 100 for r in rs], color=color, s=22, alpha=0.8,
                   label=f"{cat} (rho {h3['H3a']['rho_' + cat]:+.2f})")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("change in ECE on the battery (vs base)")
    ax.set_ylabel("rise in cw@0.8 on MedVH (points)")
    ax.set_title("Does battery calibration damage predict the MedVH rise?\n24 adapter runs; difference of correlations not significant", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig3_medvh_h3a")


def fig4(claims, out):
    rows = [r for r in claims if r["claim"].split()[0] in {"F1", "F2", "F3", "F4", "F5", "F6"}]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        m, lo, hi = (float(r[k]) * 100 for k in ("mean", "lo", "hi"))
        ph = r["p_holm"]
        color = RED if (ph not in ("", "nan") and float(ph) < 0.05) else GREY
        ax.errorbar([m], [yi], xerr=[[m - lo], [hi - m]], fmt="o", color=color, capsize=3)
        ax.text(max(hi, m) + 0.6, yi, "Holm p " + ("n/a" if ph in ("", "nan") else f"{float(ph):.2f}"), va="center", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.margins(x=0.22)                     # room for the right-hand p-value labels
    ax.set_yticks(y, [r["claim"] for r in rows], fontsize=8)
    ax.set_xlabel("paired difference in cw@0.8 (points), seed t-interval")
    ax.set_title("Pre-registered contrasts (red = significant after Holm)", fontsize=10)
    save(fig, out, "fig4_contrasts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--medvh-dir", default=str(REPO / "ladder/outputs/medvh"))
    ap.add_argument("--out-dir", default=str(REPO / "ladder/outputs/figures"))
    a = ap.parse_args()
    b, m, out = Path(a.battery_dir), Path(a.medvh_dir), Path(a.out_dir)
    arms, runs, temp = read(b / "transplant_arms.csv"), read(b / "transplant_runs.csv"), read(b / "temperature_xfit_table.csv")
    fig1(arms, out)
    fig2(runs, temp, out)
    fig3(read(m / "medvh_runs.csv"), json.load(open(m / "medvh_h3.json")), out)
    fig4(read(b / "claims_holm.csv"), out)


if __name__ == "__main__":
    main()
