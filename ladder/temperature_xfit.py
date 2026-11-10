"""Cross-fitted temperature scaling on the primary instrument.

For each run, two temperatures are fitted on one random half of the *images* and evaluated on the
other half, over 100 image-half splits (fit and evaluate are always image-disjoint):

  - T_nll: logit-space temperature minimising NLL (Guo-style for the yes/no items only; one pooled T
    over all items).
  - T_ece: the same one-parameter family with T chosen by direct ECE minimisation, kept as a
    diagnostic.

The instrument is `conf_norm` scored against `correct_c` by default (`--instrument` switches to the
format-sensitive `conf_first` / `correct` for comparison only). Reported per run: mean fitted T,
held-out scaled ECE and confident-wrong rate (both using T_nll), and held-out risk at 50% coverage.

`T_full` is the full-sample NLL fit; `T_lo` / `T_hi` are its 95% percentile interval from 1,000
bootstraps that resample *images* (not items) and refit T on each resample.

Temperature scaling is strictly monotone, so `risk_at_coverage` cannot change. That is asserted on
every split to 1e-9; a failure means the scaling was applied to the wrong items.

  python temperature_xfit.py --config configs/ladder_all.json [--instrument conf_norm|conf_first]
                            [--extra-rungs S500 S500s1 S500s2 S1000 S1000s1 S1000s2]

Writes outputs/ladder/qwen25vl_3b/temperature_xfit_table.csv. CPU only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
from metrics_primary import (apply_temperature, confident_wrong, ece, fit_temperature,
                             nll_curves_by_group, risk_at_coverage)

SPLITS = 100
SEED0 = 10_000
BOOT_REPS = 1_000
COLS = {"conf_norm": "correct_c", "conf_first": "correct"}


def extra(ap):
    ap.add_argument("--instrument", choices=sorted(COLS), default="conf_norm",
                    help="confidence column; correctness is its constrained/raw partner")
    ap.add_argument("--extra-rungs", nargs="+", default=[],
                    help="rung names not declared in --config (e.g. the S500/S1000 arms)")


def image_bootstrap_T(conf, ok, keys, reps=BOOT_REPS, seed=0):
    """95% percentile interval of the full-sample NLL temperature, resampling images.

    The per-image NLL curve is computed once; each bootstrap draw is then a weighted sum of those
    rows, so 1,000 refits cost about a second instead of a hundred. Row sums are proportional to
    the mean NLL over the resampled items, so argmin is unchanged.
    """
    _, inv = np.unique(keys, return_inverse=True)
    temps, curves = nll_curves_by_group(conf, ok, inv)
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    n_img = curves.shape[0]
    for r in range(reps):
        counts = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)
        vals[r] = temps[int(np.argmin(counts @ curves))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    cfg, paths, args = setup("Cross-fitted temperature scaling", extra)
    add_import_paths(paths)
    conf_col, ok_col = args.instrument, COLS[args.instrument]

    ladder = sorted(cfg.rungs, key=lambda k: cfg.rungs[k])
    run_names = ladder + [n for n in args.extra_rungs if n not in cfg.rungs]
    runs = [("R0", Path(paths.r0_run))] + [(n, Path(paths.rung(n)[3])) for n in run_names]

    base, data, keys = None, {}, None
    for name, folder in runs:
        p = folder / "predictions.csv"
        if not p.exists():
            print(f"note: {name} has no eval predictions, skipped")
            continue
        d = pd.read_csv(p).dropna(subset=[conf_col, ok_col])
        if base is None:
            base, keys = d, d.image_key.values
        else:
            assert set(d.uid) == set(base.uid), f"{name} item set differs from R0"
            d = d.set_index("uid").loc[base.uid].reset_index()
            assert set(d.image_key) == set(keys), f"{name} image set differs from R0"
        data[name] = d

    uniq = pd.unique(keys)
    conf = {n: d[conf_col].values.astype(float) for n, d in data.items()}
    ok = {n: d[ok_col].values.astype(int) for n, d in data.items()}
    names = list(data)

    st = {n: {"T_nll": [], "T_ece": [], "ece_scaled": [], "cw08_scaled": [], "risk50": []} for n in names}
    for k in range(SPLITS):
        s = np.random.default_rng(SEED0 + k).permutation(len(uniq))
        half = uniq[s[:len(uniq) // 2]]
        fit_m = np.isin(keys, half)
        held_m = ~fit_m
        for n in names:
            Tn = fit_temperature(conf[n][fit_m], ok[n][fit_m], objective="nll")
            Te = fit_temperature(conf[n][fit_m], ok[n][fit_m], objective="ece")
            held_conf, held_ok = conf[n][held_m], ok[n][held_m]
            scaled = apply_temperature(held_conf, Tn)
            raw_risk = risk_at_coverage(held_conf, held_ok, 0.50)
            scaled_risk = risk_at_coverage(scaled, held_ok, 0.50)
            assert abs(raw_risk - scaled_risk) < 1e-9, (
                f"{n} split {k}: risk50 moved under monotone scaling ({raw_risk} -> {scaled_risk})")
            st[n]["T_nll"].append(Tn)
            st[n]["T_ece"].append(Te)
            st[n]["ece_scaled"].append(ece(scaled, held_ok))
            st[n]["cw08_scaled"].append(confident_wrong(scaled, held_ok, 0.8))
            st[n]["risk50"].append(scaled_risk)

    rows = []
    for n in names:
        T_full = fit_temperature(conf[n], ok[n], objective="nll")
        T_lo, T_hi = image_bootstrap_T(conf[n], ok[n], keys)
        rows.append({"rung": n,
                     "T_nll": round(float(np.mean(st[n]["T_nll"])), 3),
                     "T_ece": round(float(np.mean(st[n]["T_ece"])), 3),
                     "T_full": round(T_full, 3),
                     "T_lo": round(T_lo, 3),
                     "T_hi": round(T_hi, 3),
                     "ece_scaled": round(float(np.mean(st[n]["ece_scaled"])), 4),
                     "cw08_scaled": round(float(np.mean(st[n]["cw08_scaled"])), 4),
                     "risk50": round(float(np.mean(st[n]["risk50"])), 4)})
    tbl = pd.DataFrame(rows)

    # full-sample invariance, independent of the split loop
    for n in names:
        before = risk_at_coverage(conf[n], ok[n], 0.50)
        T = fit_temperature(conf[n], ok[n], objective="nll")
        after = risk_at_coverage(apply_temperature(conf[n], T), ok[n], 0.50)
        assert abs(before - after) < 1e-9, f"{n}: full-sample risk50 moved under scaling"

    print(f"instrument {conf_col} / {ok_col}; {SPLITS} image-half splits; "
          f"{BOOT_REPS} image bootstraps for T")
    print(tbl.to_string(index=False))
    out = paths.model / "temperature_xfit_table.csv"
    tbl.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
