"""Cross-fitted temperature scaling: fixes the mixed-basis comparison in the README.

Two temperature fits per run, both cross-fitted over 100 random image halves (fit on one half,
evaluate on the other, average across splits):
  - T chosen by NLL (standard Guo-style temperature scaling) on the logit of the first-token
    probability.
  - T chosen by direct ECE minimisation over a fine grid (0.02 steps), reported as a diagnostic
    to separate "residual damage any monotone scalar cannot fix" from "NLL-optimal but
    ECE-suboptimal scaling".
Reports each run's mean scaled held-out ECE for both objectives and the paired difference against
R0's scaled held-out ECE on the same split, with 2.5/97.5 percentiles across splits. CPU only.

  python temperature_xfit.py --config configs/ladder_all.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup

SPLITS = 100
SEED0 = 10_000
ECE_GRID = np.arange(0.20, 5.001, 0.02)


def logit(conf):
    conf = np.clip(conf, 1e-6, 1 - 1e-6)
    return np.log(conf / (1 - conf))


def apply_T(z, T):
    return 1.0 / (1.0 + np.exp(-z / T))


def nll_of(p, ok):
    return -(ok * np.log(p) + (1 - ok) * np.log(1 - p)).mean()


def fit_T_nll(z, ok):
    return minimize_scalar(lambda t: nll_of(apply_T(z, t), ok),
                           bounds=(0.2, 5.0), method="bounded").x


def ece_of(p, ok):
    from e0.metrics import ece
    return ece(p, ok)


def fit_T_ece(z, ok):
    vals = np.array([ece_of(apply_T(z, t), ok) for t in ECE_GRID])
    return float(ECE_GRID[int(np.argmin(vals))])


def pct(xs):
    return round(float(np.percentile(xs, 2.5)), 4), round(float(np.percentile(xs, 97.5)), 4)


def main():
    cfg, paths, _ = setup("Cross-fitted temperature scaling")
    add_import_paths(paths)

    runs = [("R0", Path(paths.r0_run))] + [(n, Path(paths.rung(n)[3])) for n in sorted(cfg.rungs, key=lambda k: cfg.rungs[k])]
    data, keys = {}, None
    for name, folder in runs:
        p = folder / "predictions.csv"
        if not p.exists():
            print(f"note: {name} has no eval predictions, skipped")
            continue
        d = pd.read_csv(p).dropna(subset=["conf_first", "correct"])
        if keys is None:
            keys = d.image_key.values
        else:
            assert set(d.image_key) == set(keys), f"{name} image set differs from R0"
        data[name] = d

    uniq = pd.unique(keys)
    z = {n: logit(d.conf_first.values.astype(float)) for n, d in data.items()}
    ok = {n: d.correct.values.astype(int) for n, d in data.items()}
    names = list(data)

    st = {n: {"T_nll": [], "T_ece": [], "s_nll": [], "s_ece": []} for n in names}
    dd = {n: {"nll": [], "ece": []} for n in names if n != "R0"}

    for k in range(SPLITS):
        s = np.random.default_rng(SEED0 + k).permutation(len(uniq))
        half = uniq[s[:len(uniq) // 2]]
        fit_m = np.isin(keys, half)
        held_m = ~fit_m

        Tn0 = fit_T_nll(z["R0"][fit_m], ok["R0"][fit_m])
        Te0 = fit_T_ece(z["R0"][fit_m], ok["R0"][fit_m])
        s_nll0 = ece_of(apply_T(z["R0"][held_m], Tn0), ok["R0"][held_m])
        s_ece0 = ece_of(apply_T(z["R0"][held_m], Te0), ok["R0"][held_m])
        st["R0"]["T_nll"].append(Tn0)
        st["R0"]["T_ece"].append(Te0)
        st["R0"]["s_nll"].append(s_nll0)
        st["R0"]["s_ece"].append(s_ece0)

        for n in names:
            if n == "R0":
                continue
            Tn = fit_T_nll(z[n][fit_m], ok[n][fit_m])
            Te = fit_T_ece(z[n][fit_m], ok[n][fit_m])
            sn = ece_of(apply_T(z[n][held_m], Tn), ok[n][held_m])
            se = ece_of(apply_T(z[n][held_m], Te), ok[n][held_m])
            st[n]["T_nll"].append(Tn)
            st[n]["T_ece"].append(Te)
            st[n]["s_nll"].append(sn)
            st[n]["s_ece"].append(se)
            dd[n]["nll"].append(sn - s_nll0)
            dd[n]["ece"].append(se - s_ece0)

    rows = []
    for n in names:
        row = {"rung": n,
               "T_nll": round(float(np.mean(st[n]["T_nll"])), 3),
               "T_ece": round(float(np.mean(st[n]["T_ece"])), 3),
               "s_nll": round(float(np.mean(st[n]["s_nll"])), 4),
               "s_ece": round(float(np.mean(st[n]["s_ece"])), 4)}
        if n != "R0":
            lo, hi = pct(dd[n]["nll"])
            lo2, hi2 = pct(dd[n]["ece"])
            row |= {"d_nll": round(float(np.mean(dd[n]["nll"])), 4), "d_lo": lo, "d_hi": hi,
                    "d_ece": round(float(np.mean(dd[n]["ece"])), 4), "de_lo": lo2, "de_hi": hi2}
        rows.append(row)
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False))
    out = paths.model / "temperature_xfit_table.csv"
    tbl.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
