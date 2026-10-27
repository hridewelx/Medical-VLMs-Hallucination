"""Legacy one-scalar temperature scaling per rung, on the primary instrument by default.

Reads each run's predictions.csv, fits one scalar T on a random half of the *images* (so the
held-out half is untouched), applies it to the held-out half, and reports raw vs scaled ECE plus
AUROC on all items. This is the linear-probability scaling (`p / T`) kept for provenance;
`temperature_xfit.py` is the logit-space, cross-fitted version the README reports. No GPU.

  python temperature.py --config configs/ladder_all.json [--instrument conf_norm|conf_first]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup

COLS = {"conf_norm": "correct_c", "conf_first": "correct"}


def extra(ap):
    ap.add_argument("--instrument", choices=sorted(COLS), default="conf_norm",
                    help="confidence column; correctness is its constrained/raw partner")


def fit_temperature(conf, correct, grid=np.arange(0.20, 5.001, 0.05)):
    """One scalar minimising ECE on the given items."""
    from e0.metrics import ece
    best, bt = float("inf"), 1.0
    for T in grid:
        p = np.clip(conf / T, 1e-6, 1 - 1e-6)
        e = ece(p, correct)
        if e < best:
            best, bt = e, T
    return bt


def main():
    cfg, paths, args = setup("Temperature scaling per rung", extra)
    add_import_paths(paths)
    from e0.metrics import ece
    from sklearn.metrics import roc_auc_score
    conf_col, ok_col = args.instrument, COLS[args.instrument]

    runs = [("R0", paths.r0_run)] + [(n, paths.rung(n)[3]) for n in sorted(cfg.rungs, key=lambda k: cfg.rungs[k])]
    rows = []
    for name, folder in runs:
        pred = Path(folder) / "predictions.csv"
        if not pred.exists():
            print(f"note: {name} has no eval predictions, skipped")
            continue
        d = pd.read_csv(pred).dropna(subset=[conf_col, ok_col])
        conf = d[conf_col].values.astype(float)
        ok = d[ok_col].values.astype(int)
        # split by image, not by item: items on one image are not independent
        keys = d.image_key.values
        uniq = list(pd.unique(keys))
        np.random.default_rng(0).shuffle(uniq)
        is_fit = np.array([k in set(uniq[:len(uniq) // 2]) for k in keys])
        held = ~is_fit
        T = fit_temperature(conf[is_fit], ok[is_fit])
        scaled = np.clip(conf[held] / T, 1e-6, 1 - 1e-6)
        rows.append({"rung": name, "T": round(float(T), 2),
                     "ece_held_raw": round(float(ece(conf[held], ok[held])), 4),
                     "ece_held_Tscaled": round(float(ece(scaled, ok[held])), 4),
                     "auroc": round(float(roc_auc_score(ok, conf)), 4),
                     "mean_conf": round(float(conf.mean()), 4), "acc": round(float(ok.mean()), 4),
                     "n": len(d)})
    if not rows:
        sys.exit("nothing to scale")
    T = pd.DataFrame(rows)
    print(T.to_string(index=False))
    out = paths.model / "temperature_table.csv"
    T.to_csv(out, index=False)
    spread_raw = T.ece_held_raw.max() - T.ece_held_raw.min()
    spread_scaled = T.ece_held_Tscaled.max() - T.ece_held_Tscaled.min()
    print(f"\nspread across rungs: raw {spread_raw:.4f} -> scaled {spread_scaled:.4f} "
          f"({100 * (1 - spread_scaled / spread_raw):.0f}% removed by one scalar)")
    print("auroc range across rungs:", f"{T.auroc.min():.3f} to {T.auroc.max():.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
