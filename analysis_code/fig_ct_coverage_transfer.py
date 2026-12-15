"""Figure for the CT block: predicted (Eq. ct, cross-fitted) against observed cw@0.8, one point per arm (seed means).

    python analysis_code/fig_ct_coverage_transfer.py [--out paper/figures/fig-ct-coverage-transfer.pdf]

Reads ladder/outputs/ct/ct_arms.csv (sets Q and O) and ct_arms_D.csv (the two further models), written by
ct_coverage_transfer.py. Colours are the reference categorical slots 1-4 (validated, light surface); each series also has
its own marker shape, because three of the four fall below 3:1 contrast on white. The numbers are in the paper's Table ct.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = [  # (label, colour, marker) in fixed categorical order
    ("Battery, Qwen2.5-VL-3B (29 arms)", "#257de0", "o"),
    ("Unexposed OmniMedVQA (6 arms)", "#f47230", "s"),
    ("InternVL3.5-2B (7 arms)", "#00b894", "^"),
    ("Qwen3-VL-2B (3 arms)", "#f2a600", "D"),
]


def load(root: Path) -> list[pd.DataFrame]:
    a = pd.read_csv(root / "ct_arms.csv")
    d = pd.read_csv(root / "ct_arms_D.csv")
    return [a[a.set == "Q"], a[a.set == "O"], d[d.model == "internvl35_2b"], d[d.model == "qwen3vl_2b"]]


def draw(groups, out: Path):
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})
    fig, ax = plt.subplots(figsize=(3.7, 3.5))
    ax.set_facecolor(SURFACE)
    lim = 35
    ax.plot([0, lim], [0, lim], ls=(0, (4, 3)), lw=1.0, color=INK2, zorder=1)
    for (label, colour, marker), g in zip(SERIES, groups):
        ax.scatter(g.ct * 100, g.obs * 100, s=30, marker=marker, color=colour, edgecolor=SURFACE, linewidth=0.8,
                   label=label, zorder=3)
    q = groups[0]
    worst = q.loc[(q.ct - q.obs).abs().idxmax()]
    ax.annotate("Label smoothing, 10 epochs\n(39% of answers flip)", xy=(worst.ct * 100, worst.obs * 100),
                xytext=(6.5, 0.6), color=INK, fontsize=7, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(0, lim), ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted: base errors at the fine-tuned coverage (%)")
    ax.set_ylabel("Observed confident-wrong rate, cw@0.8 (%)")
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="ladder/outputs/ct")
    ap.add_argument("--out", default="paper/figures/fig-ct-coverage-transfer.pdf")
    a = ap.parse_args(argv)
    draw(load(Path(a.root)), Path(a.out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
