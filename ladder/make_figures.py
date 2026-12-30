"""The paper's result figures, drawn from committed aggregate tables. CPU.

  py ladder/make_figures.py                            # -> ladder/outputs/figures/
  py ladder/make_figures.py --paper-dir paper/figures  # also writes the paper's copies

fig1: cw@0.8 rise split into confidence and accuracy. fig2: raw vs temperature-scaled cw@0.8. fig3: battery change in ECE
vs MedVH rise. fig4: the paired contrasts with Holm-adjusted p.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
INK, INK2, MUTED, GRID, AXIS = "#1F2933", "#52606D", "#7A8699", "#E4E8ED", "#9AA5B1"
BLUE, ORANGE, RED, GREY = "#3B6FB6", "#D9730A", "#C0392B", "#8A939E"

# display order: run folder -> (paper name, descriptor)
GROUPS = [("Scale ladder", ["R1", "R2", "R3", "R4"]), ("Steps fixed", ["C", "S1000"]),
          ("Composition", ["S500", "MIX500", "PATH500"]), ("Balance", ["RADB500", "RADC500"]),
          ("Learning rate", ["LRA500", "LRB500"]), ("KL anchor", ["DIST500", "DIST2000"])]
ARMS = [a for _, g in GROUPS for a in g]
NAME = {"RADB500": "B500", "RADC500": "C500"}
# second label line: training items, SLAKE share, draw or learning rate
DESC = {"R1": "100", "R2": "500", "R3": "2k", "R4": "10k", "C": "100, 10 ep", "S500": "100%", "S1000": "1k, 1 ep",
        "MIX500": "50%", "PATH500": "0%", "RADB500": "strat.", "RADC500": "conc.", "LRA500": "5e-5",
        "LRB500": "2e-4", "DIST500": "500", "DIST2000": "2k"}
TEXT_W = 6.27  # A4 text width; fig1-2 use all of it, fig3-4 85%
PAPER_NAME = {"fig1_decomposition": "fig1-decomposition", "fig2_raw_vs_scaled": "fig2-raw-vs-scaled",
              "fig3_medvh_h3a": "fig3-medvh-h3a", "fig4_contrasts": "fig4-contrasts"}


def style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.labelcolor": INK,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6.5, "legend.frameon": False,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "savefig.dpi": 300})


def clean(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def arm_axis(ax, use, y_name=-0.035, y_desc=-0.115):
    """Two-line category labels and group brackets along the top."""
    x = np.arange(len(use))
    ax.set_xticks(x, [""] * len(use))
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(use) - 0.45)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    names = [ax.text(i, y_name, NAME.get(a, a), transform=tr, ha="center", va="top", fontsize=6.0, color=INK)
             for i, a in enumerate(use)]
    for i, a in enumerate(use):
        ax.text(i, y_desc, DESC[a], transform=tr, ha="center", va="top", fontsize=5.5, color=MUTED)
    # shrink names until neighbours are 2 pt apart
    fig = ax.figure
    min_gap = 2 / 72 * fig.dpi
    while names[0].get_fontsize() > 4.8:
        r = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(r) for t in names]
        if all(b1.x0 - b0.x1 >= min_gap for b0, b1 in zip(boxes, boxes[1:])):
            break
        for t in names:
            t.set_fontsize(t.get_fontsize() - 0.1)
    for g, members in GROUPS:
        idx = [use.index(a) for a in members if a in use]
        if not idx:
            continue
        lo, hi = min(idx) - 0.38, max(idx) + 0.38
        ax.plot([lo, hi], [1.015, 1.015], transform=tr, color=AXIS, lw=0.6, clip_on=False)
        ax.text((lo + hi) / 2, 1.04, g, transform=tr, ha="center", va="bottom", fontsize=6.3, color=INK2)
        if max(idx) < len(use) - 1:
            ax.axvline(max(idx) + 0.5, color=GRID, lw=0.6, zorder=0)


def rungs_of(arm):
    return [arm, "C1", "C2"] if arm == "C" else [arm, arm + "s1", arm + "s2"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fit_width(fig, target):
    """Resize the canvas until the tight bounding box has the printed width."""
    for _ in range(6):
        bw = fig.get_tightbbox(fig.canvas.get_renderer()).width
        if abs(bw - target) < 0.005:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + (target - bw), h)
        if fig.get_layout_engine() is None and getattr(fig, "_fit_tight", False):
            fig.tight_layout(w_pad=1.2)


def save(fig, out, name, paper_dir=None, width=None):
    if width:
        fit_width(fig, width)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")
    if paper_dir:
        paper_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            shutil.copyfile(out / f"{name}.{ext}", paper_dir / f"{PAPER_NAME[name]}.{ext}")


def fig1(arms, out, paper_dir=None):
    rows = {r["arm"]: r for r in arms if abs(float(r["tau"]) - 0.8) < 1e-9}
    use = [a for a in ARMS if a in rows]
    x = np.arange(len(use))
    get = lambda k: np.array([float(rows[a][k]) for a in use]) * 100  # noqa: E731
    infl, accl, tot, lo, hi = get("infl"), get("acc_loss"), get("total"), get("total_seed_lo"), get("total_seed_hi")
    fig, ax = plt.subplots(figsize=(6.3, 2.55))
    ax.bar(x, infl, width=0.62, color=BLUE, zorder=2)
    ax.bar(x, accl, width=0.62, bottom=np.where(accl >= 0, infl, 0), color=ORANGE, zorder=2)
    ax.errorbar(x, tot, yerr=[tot - lo, hi - tot], fmt="o", color=INK, ms=2.6, lw=0.8, capsize=2, capthick=0.8,
                zorder=3)
    ax.axhline(0, color=INK2, lw=0.6, zorder=2)
    ax.set_ylabel("Rise in cw@0.8 over the base (points)")
    ax.set_ylim(-3, 29)
    clean(ax)
    arm_axis(ax, use)
    ax.legend(handles=[Patch(color=BLUE, label="Confidence inflation"), Patch(color=ORANGE, label="Accuracy loss"),
                       Line2D([], [], color=INK, marker="o", ms=2.6, lw=0.8, label="Total rise, seed interval")],
              loc="upper left", bbox_to_anchor=(0.375, 0.95), ncol=1, handlelength=1.2, borderaxespad=0.2)
    save(fig, out, "fig1_decomposition", paper_dir, width=TEXT_W)


def fig2(runs, temp, out, paper_dir=None):
    r08 = next(r for r in runs if abs(float(r["tau"]) - 0.8) < 1e-9)  # the first row is tau 0.7
    cw0 = float(r08["h0"]) * 100
    t = {r["rung"]: float(r["cw08_scaled"]) * 100 for r in temp}
    fig, ax = plt.subplots(figsize=(6.3, 2.55))
    use = []
    for a in ARMS:
        rows = [r for r in runs if r["arm"] == a and abs(float(r["tau"]) - 0.8) < 1e-9]
        sc = [t[n] for n in rungs_of(a) if n in t]
        if rows and sc:
            use.append((a, [float(r["h1"]) * 100 for r in rows], sc))
    d = 0.14
    for i, (a, raw, sc) in enumerate(use):
        ax.plot([i - d, i + d], [np.mean(raw), np.mean(sc)], color=AXIS, lw=0.8, zorder=1)
        ax.scatter([i - d] * len(raw), raw, color=RED, s=7, alpha=0.45, lw=0, zorder=2)
        ax.scatter([i + d] * len(sc), sc, color=BLUE, s=7, alpha=0.45, lw=0, zorder=2)
        ax.scatter([i - d], [np.mean(raw)], color=RED, s=22, marker="D", edgecolor="white", lw=0.5, zorder=3)
        ax.scatter([i + d], [np.mean(sc)], color=BLUE, s=22, marker="D", edgecolor="white", lw=0.5, zorder=3)
    ax.axhline(cw0, color=RED, ls=(0, (2, 2)), lw=0.7, zorder=0)
    ax.axhline(t["R0"], color=BLUE, ls=(0, (2, 2)), lw=0.7, zorder=0)
    names = [a for a, _, _ in use]
    clean(ax)
    arm_axis(ax, names)
    ax.set_ylim(0, 26)
    ax.set_ylabel("cw@0.8 (%)")
    ax.legend(handles=[Line2D([], [], color=RED, marker="D", ls="", ms=3.6, label="Raw"),
                       Line2D([], [], color=BLUE, marker="D", ls="", ms=3.6, label="Temperature-scaled (cross-fitted)"),
                       Line2D([], [], color=RED, ls=(0, (2, 2)), lw=0.7, label=f"Base model, raw ({cw0:.1f}%)"),
                       Line2D([], [], color=BLUE, ls=(0, (2, 2)), lw=0.7, label=f"Base model, scaled ({t['R0']:.1f}%)")],
              loc="upper left", bbox_to_anchor=(0.375, 0.97), handlelength=1.6, borderaxespad=0.2)
    save(fig, out, "fig2_raw_vs_scaled", paper_dir, width=TEXT_W)


def fig3(medvh_runs, h3, out, paper_dir=None):
    fig, axes = plt.subplots(1, 2, figsize=(5.35, 2.35), sharex=True, sharey=True)
    for ax, (cat, color, title) in zip(axes, (("visual", ORANGE, "Visual items"), ("knowledge", BLUE, "Knowledge items"))):
        rs = [r for r in medvh_runs if r["category"] == cat and abs(float(r["tau"]) - 0.8) < 1e-9]
        ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
        ax.axvline(0, color=AXIS, lw=0.6, zorder=1)
        ax.scatter([float(r["battery_d_ece"]) for r in rs], [float(r["rise"]) * 100 for r in rs], color=color, s=16,
                   edgecolor="white", lw=0.5, zorder=3)
        rho = h3["H3a"]["rho_" + cat]
        ax.set_title(f"{title}   " + r"$\rho$" + f" = {rho:.2f}, {len(rs)} runs", fontsize=7, color=INK, loc="left",
                     pad=4)
        ax.set_xlabel("Change in battery ECE vs base")
        clean(ax, grid="both")
    axes[0].set_ylabel("Rise in MedVH cw@0.8 (points)")
    fig.tight_layout(w_pad=1.2)
    fig._fit_tight = True
    save(fig, out, "fig3_medvh_h3a", paper_dir, width=0.85 * TEXT_W)


CONTRAST = {"F1": ("Balance, raw", "C500 \u2212 B500"), "F2": ("Balance, scaled", "C500 \u2212 B500"),
            "F3": ("KL anchor, raw", "DIST500 \u2212 R2"), "F4": ("KL anchor, scaled", "DIST500 \u2212 R2"),
            "F5": ("Lower learning rate", "LRA500 \u2212 R2"), "F6": ("Higher learning rate", "LRB500 \u2212 R2")}


def fig4(claims, out, paper_dir=None):
    rows = [r for r in claims if r["claim"].split()[0] in CONTRAST]
    fig, ax = plt.subplots(figsize=(5.35, 2.15))
    y = np.arange(len(rows))[::-1]
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yi, r in zip(y, rows):
        m, lo, hi = (float(r[k]) * 100 for k in ("mean", "lo", "hi"))
        ph = r["p_holm"]
        sig = ph not in ("", "nan") and float(ph) < 0.05
        color = RED if sig else GREY
        ax.plot([lo, hi], [yi, yi], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
        ax.scatter([m], [yi], color=color, s=20, edgecolor="white", lw=0.5, zorder=3)
        ax.text(1.03, yi, "n/a" if ph in ("", "nan") else f"{float(ph):.2f}", transform=tr, va="center",
                ha="left", fontsize=6.5, color=INK if sig else INK2, fontweight="bold" if sig else "normal")
    ax.text(1.03, len(rows) - 0.35, "Holm p", transform=tr, va="center", ha="left", fontsize=6.3, color=MUTED)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    labels = []
    for r in rows:
        k = r["claim"].split()[0]
        labels.append(f"{k}  {CONTRAST[k][0]}\n{CONTRAST[k][1]}")
    ax.set_yticks(y, labels, fontsize=6.3, linespacing=1.15)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Paired difference in cw@0.8 (points), seed t-interval")
    clean(ax, grid="x")
    ax.spines["left"].set_visible(False)
    save(fig, out, "fig4_contrasts", paper_dir, width=0.85 * TEXT_W)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--medvh-dir", default=str(REPO / "ladder/outputs/medvh"))
    ap.add_argument("--out-dir", default=str(REPO / "ladder/outputs/figures"))
    ap.add_argument("--paper-dir", default=None, help="also copy each figure here under its paper file name")
    a = ap.parse_args()
    style()
    b, m, out = Path(a.battery_dir), Path(a.medvh_dir), Path(a.out_dir)
    pd_ = Path(a.paper_dir) if a.paper_dir else None
    arms, runs, temp = read(b / "transplant_arms.csv"), read(b / "transplant_runs.csv"), read(b / "temperature_xfit_table.csv")
    fig1(arms, out, pd_)
    fig2(runs, temp, out, pd_)
    with open(m / "medvh_h3.json", encoding="utf-8") as f:
        fig3(read(m / "medvh_runs.csv"), json.load(f), out, pd_)
    fig4(read(b / "claims_holm.csv"), out, pd_)


if __name__ == "__main__":
    main()
