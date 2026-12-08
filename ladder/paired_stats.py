"""Paired run-vs-R0 statistics on the primary (constrained) instrument.

For each rung run: AUROC, accuracy, risk@50% and cw@0.8 on the same 3,471 battery items as R0,
and a paired difference against R0 with a bootstrap over the 493 images (items on one image are
not independent). Per config, the three per-seed paired differences get a t-interval (df=2).

Two different uncertainties, never mixed:

  - `eval_bootstrap`: item/image sampling noise for ONE fixed model. It answers "if the battery
    were a different draw of images, how much would this run's difference move?".
  - `training_seed_t`: run-to-run noise from the three training seeds, computed from the three
    per-seed point differences only. The bootstrap interval is NOT folded into it.

`--arms` adds a pooled estimate: the mean 63-step AUROC difference over the named arms (default
C,R2), with a hierarchical bootstrap that resamples arms, then seeds within arm, then images
within run. Written to `pooled_table.csv`. The pooled estimate is exploratory only: four arms
cannot estimate arm-level variance.

`--extra-rungs` loads runs that the config does not declare (the S500/S1000 arms) for pooling
only. They are deliberately not written to the per-run `paired_table.csv`.

  python paired_stats.py --config configs/ladder_all.json [--instrument conf_norm|conf_first]
                         [--arms C R2 S500 S1000]
                         [--extra-rungs S500 S500s1 S500s2 S1000 S1000s1 S1000s2]

CPU only; nothing is re-run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
from metrics_primary import auroc, confident_wrong, risk_at_coverage

REPS = 5000
POOLED_REPS = 1000
COLS = {"conf_norm": "correct_c", "conf_first": "correct"}
SEEDS = {"R1": ("R1", "R1s1", "R1s2"), "C": ("C", "C1", "C2", "C3", "C4"),
         "R2": ("R2", "R2s1", "R2s2", "R2s3", "R2s4")}
# Two-sided 95% Student-t by runs in the seed group. df = n - 1.
T95 = {2: 4.303, 3: 3.182, 4: 2.776}
# Arms that may be pooled; the two composition/scale arms are loaded via --extra-rungs.
POOL_ARMS = dict(SEEDS, S500=("S500", "S500s1", "S500s2"),
                 S1000=("S1000", "S1000s1", "S1000s2"))


def extra(ap):
    ap.add_argument("--instrument", choices=sorted(COLS), default="conf_norm",
                    help="confidence column; correctness is its constrained/raw partner")
    ap.add_argument("--arms", nargs="+", default=["C", "R2"],
                    help="config arms to pool (each must have a seed group); default C R2")
    ap.add_argument("--extra-rungs", nargs="+", default=[],
                    help="rung names not declared in --config, used for pooling only")


def boot(run_cl, base_cl, rng):
    """run_cl / base_cl: same-length lists of (conf, ok) arrays over the same images.

    Returns the bootstrap distributions of the run-minus-R0 differences for AUROC, accuracy,
    risk@50% and cw@0.8. All four are computed from the same image resample, so they are paired
    across metrics as well as across models.
    """
    n_img = len(run_cl)
    a_d, acc_d, risk_d, cw_d, skipped = [], [], [], [], 0
    for _ in range(REPS):
        pick = rng.integers(0, n_img, n_img)
        rc = np.concatenate([run_cl[i][0] for i in pick])
        ro = np.concatenate([run_cl[i][1] for i in pick])
        zc = np.concatenate([base_cl[i][0] for i in pick])
        zo = np.concatenate([base_cl[i][1] for i in pick])
        a1, a2 = auroc(rc, ro), auroc(zc, zo)
        if not (np.isfinite(a1) and np.isfinite(a2)):
            skipped += 1
            continue
        a_d.append(a1 - a2)
        acc_d.append(ro.mean() - zo.mean())
        risk_d.append(risk_at_coverage(rc, ro, 0.50) - risk_at_coverage(zc, zo, 0.50))
        cw_d.append(confident_wrong(rc, ro, 0.8) - confident_wrong(zc, zo, 0.8))
    return (np.array(a_d), np.array(acc_d), np.array(risk_d), np.array(cw_d), skipped)


def cluster_list(d, conf_col, ok_col):
    g = d.groupby("image_key")
    return [(np.asarray(a, float), np.asarray(b, int))
            for a, b in zip(g[conf_col].apply(np.array), g[ok_col].apply(np.array))]


def pooled_ci(arm_runs, clusters, base_cl, rng, reps=POOLED_REPS):
    """Hierarchical bootstrap: arms, then seeds within arm, then images within run."""
    n_img = len(base_cl)
    vals = []
    for _ in range(reps):
        chosen = rng.integers(0, len(arm_runs), len(arm_runs))
        rep_vals = []
        for ai in chosen:
            name = arm_runs[ai][rng.integers(0, len(arm_runs[ai]))]
            pick = rng.integers(0, n_img, n_img)
            rc = np.concatenate([clusters[name][i][0] for i in pick])
            ro = np.concatenate([clusters[name][i][1] for i in pick])
            zc = np.concatenate([base_cl[i][0] for i in pick])
            zo = np.concatenate([base_cl[i][1] for i in pick])
            rep_vals.append(auroc(rc, ro) - auroc(zc, zo))
        vals.append(float(np.mean(rep_vals)))
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    cfg, paths, args = setup("Paired run vs R0 statistics", extra)
    add_import_paths(paths)
    conf_col, ok_col = args.instrument, COLS[args.instrument]

    ladder = sorted(cfg.rungs, key=lambda k: cfg.rungs[k])
    run_names = ladder + [n for n in args.extra_rungs if n not in cfg.rungs]
    runs = [("R0", Path(paths.r0_run))] + [(n, Path(paths.rung(n)[3])) for n in run_names]
    base = None
    frames = {}
    for name, folder in runs:
        p = folder / "predictions.csv"
        if not p.exists():
            print(f"note: {name} has no eval predictions, skipped")
            continue
        d = pd.read_csv(p).dropna(subset=[conf_col, ok_col])
        if base is None:
            base = d
        else:
            assert set(d.uid) == set(base.uid), f"{name} item set differs from R0"
            d = d.set_index("uid").loc[base.uid].reset_index()
        frames[name] = d

    base_cl = cluster_list(base, conf_col, ok_col)
    clusters = {n: cluster_list(d, conf_col, ok_col) for n, d in frames.items()}
    a0 = auroc(base[conf_col].values.astype(float), base[ok_col].values.astype(int))
    base_conf = base[conf_col].values.astype(float)
    base_ok = base[ok_col].values.astype(int)
    r0_risk50 = risk_at_coverage(base_conf, base_ok, 0.50)
    r0_cw08 = confident_wrong(base_conf, base_ok, 0.8)
    rng = np.random.default_rng(0)

    # Point differences for every loaded run, including the extra pooling arms.
    per = {}
    for name in [n for n, _ in runs if n in frames and n != "R0"]:
        d = frames[name]
        run_conf = d[conf_col].values.astype(float)
        run_ok = d[ok_col].values.astype(int)
        a1 = auroc(run_conf, run_ok)
        risk50 = risk_at_coverage(run_conf, run_ok, 0.50)
        cw08 = confident_wrong(run_conf, run_ok, 0.8)
        per[name] = {"rung": name, "instrument": conf_col,
                     "auroc": round(a1, 4), "auroc_diff": round(a1 - a0, 4),
                     "acc": round(run_ok.mean(), 4),
                     "acc_diff": round(run_ok.mean() - base_ok.mean(), 4),
                     "risk50": round(risk50, 4), "risk50_diff": round(risk50 - r0_risk50, 4),
                     "cw08": round(cw08, 4), "cw08_diff": round(cw08 - r0_cw08, 4)}

    # The per-run table stays the nine declared ladder runs.
    rows = []
    for name in [n for n in ladder if n in frames]:
        row = dict(per[name])
        ad, sd, rd, cd, sk = boot(clusters[name], base_cl, rng)
        row["auroc_ci"] = "[%1.3f, %1.3f]" % tuple(np.percentile(ad, [2.5, 97.5]))
        row["acc_ci"] = "[%1.3f, %1.3f]" % tuple(np.percentile(sd, [2.5, 97.5]))
        row["risk50_ci"] = "[%1.3f, %1.3f]" % tuple(np.percentile(rd, [2.5, 97.5]))
        row["cw08_ci"] = "[%1.3f, %1.3f]" % tuple(np.percentile(cd, [2.5, 97.5]))
        row["skipped_reps"] = sk
        row["noise"] = "eval_bootstrap (one fixed model; 493 images)"
        rows.append(row)
        print(f"  {name}: auroc_diff {row['auroc_diff']:+.4f} {row['auroc_ci']}  "
              f"acc_diff {row['acc_diff']:+.4f} {row['acc_ci']}  "
              f"risk50_diff {row['risk50_diff']:+.4f} {row['risk50_ci']}  "
              f"cw08_diff {row['cw08_diff']:+.4f} {row['cw08_ci']}")
    print("\nper config, training-seed t-interval of the per-seed point differences (df = n-1, t from T95);"
          "\nthe image bootstrap above is NOT folded in:")
    conf_rows = []
    for name, group in SEEDS.items():
        a = np.array([per[r]["auroc_diff"] for r in group if r in per])
        s = np.array([per[r]["acc_diff"] for r in group if r in per])
        rk = np.array([per[r]["risk50_diff"] for r in group if r in per])
        cw = np.array([per[r]["cw08_diff"] for r in group if r in per])
        if len(a) < 3:
            print(f"  {name}: only {len(a)} seeds, skipped")
            continue
        tcrit = T95[len(a) - 1]
        h = tcrit * a.std(ddof=1) / np.sqrt(len(a))
        g = tcrit * s.std(ddof=1) / np.sqrt(len(s))
        hr = tcrit * rk.std(ddof=1) / np.sqrt(len(rk))
        hc = tcrit * cw.std(ddof=1) / np.sqrt(len(cw))
        print(f"  {name}: auroc {a.mean():+.4f} [{a.mean() - h:+.4f}, {a.mean() + h:+.4f}]"
              f"  acc {s.mean():+.4f} [{s.mean() - g:+.4f}, {s.mean() + g:+.4f}]"
              f"  risk50 {rk.mean():+.4f} [{rk.mean() - hr:+.4f}, {rk.mean() + hr:+.4f}]"
              f"  cw08 {cw.mean():+.4f} [{cw.mean() - hc:+.4f}, {cw.mean() + hc:+.4f}]")
        conf_rows.append({"config": name, "instrument": conf_col,
                          "auroc_diff_mean": round(a.mean(), 4),
                          "auroc_diff_t_ci": "[%1.3f, %1.3f]" % (a.mean() - h, a.mean() + h),
                          "acc_diff_mean": round(s.mean(), 4),
                          "acc_diff_t_ci": "[%1.3f, %1.3f]" % (s.mean() - g, s.mean() + g),
                          "risk50_diff_mean": round(rk.mean(), 4),
                          "risk50_diff_t_ci": "[%1.3f, %1.3f]" % (rk.mean() - hr, rk.mean() + hr),
                          "cw08_diff_mean": round(cw.mean(), 4),
                          "cw08_diff_t_ci": "[%1.3f, %1.3f]" % (cw.mean() - hc, cw.mean() + hc),
                          "noise": "training_seed_t (per-seed point diffs only)"})

    out = paths.model / "paired_table.csv"
    pd.DataFrame(rows + conf_rows).to_csv(out, index=False)
    print("\nwrote", out)

    # pooled 63-step estimate over the requested arms
    arm_runs = []
    for arm in args.arms:
        if arm not in POOL_ARMS:
            sys.exit(f"unknown arm {arm!r}; known arms: {sorted(POOL_ARMS)}")
        members = [r for r in POOL_ARMS[arm] if r in frames]
        if members:
            arm_runs.append(members)
    if not arm_runs:
        sys.exit("no arm has any run; cannot pool")
    rng2 = np.random.default_rng(1)
    est, lo, hi = pooled_ci(arm_runs, clusters, base_cl, rng2)
    all_runs = [r for arm in arm_runs for r in arm]
    point = float(np.mean([per[r]["auroc_diff"] for r in all_runs]))
    prow = {"arms": ",".join(args.arms), "runs": ",".join(all_runs), "instrument": conf_col,
            "n_runs": len(all_runs), "n_bootstrap": POOLED_REPS,
            "auroc_diff_point": round(point, 4), "auroc_diff": round(est, 4),
            "lo": round(lo, 4), "hi": round(hi, 4),
            "noise": "hierarchical bootstrap: arms -> seeds -> images"}
    pout = paths.model / "pooled_table.csv"
    pd.DataFrame([prow]).to_csv(pout, index=False)
    print(f"pooled {prow['arms']} ({len(all_runs)} runs, 63 steps): auroc_diff {est:+.4f} "
          f"[{lo:+.4f}, {hi:+.4f}]  (point mean {point:+.4f})")
    print("wrote", pout)


if __name__ == "__main__":
    main()
