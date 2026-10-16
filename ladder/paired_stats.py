"""Paired run-vs-R0 statistics: does fine-tuning move discrimination and accuracy?

For each rung run, computes AUROC and accuracy on the same 3471 battery items as R0, then a paired
difference against R0 with a bootstrap over the 493 images (clusters, because items on one image are
not independent). Per config, the three per-seed paired differences get a t-interval (df=2). Every
step uses predictions that already exist; nothing is re-run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
from scipy.stats import rankdata

REPS = 5000


def auroc(ok, conf):
    r = rankdata(conf)
    n_pos = int(ok.sum())
    n_neg = len(ok) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    s = r[ok == 1].sum() - n_pos * (n_pos + 1) / 2
    return s / (n_pos * n_neg)


def boot(run_cl, base_cl, rng):
    """run_cl / base_cl: same-length lists of (conf, ok) arrays over the same images."""
    n_img = len(run_cl)
    a_d, acc_d, skipped = [], [], 0
    for _ in range(REPS):
        pick = rng.integers(0, n_img, n_img)
        rc = np.concatenate([run_cl[i][0] for i in pick])
        ro = np.concatenate([run_cl[i][1] for i in pick])
        zc = np.concatenate([base_cl[i][0] for i in pick])
        zo = np.concatenate([base_cl[i][1] for i in pick])
        a1, a2 = auroc(ro, rc), auroc(zo, zc)
        if not (np.isfinite(a1) and np.isfinite(a2)):
            skipped += 1
            continue
        a_d.append(a1 - a2)
        acc_d.append(ro.mean() - zo.mean())
    return np.array(a_d), np.array(acc_d), skipped


def cluster_list(d):
    g = d.groupby("image_key")
    return [(np.asarray(a), np.asarray(b)) for a, b in zip(g.conf_first.apply(np.array), g.correct.apply(np.array))]


def main():
    cfg, paths, _ = setup("Paired run vs R0 statistics")
    add_import_paths(paths)

    runs = [("R0", Path(paths.r0_run))] + [(n, Path(paths.rung(n)[3])) for n in sorted(cfg.rungs, key=lambda k: cfg.rungs[k])]
    base = None
    frames = {}
    for name, folder in runs:
        p = folder / "predictions.csv"
        if not p.exists():
            print(f"note: {name} has no eval predictions, skipped")
            continue
        d = pd.read_csv(p).dropna(subset=["conf_first", "correct"])
        if base is None:
            base = d
            frames[name] = d
        else:
            assert set(d.uid) == set(base.uid), f"{name} item set differs from R0"
            d = d.set_index("uid").loc[base.uid].reset_index()
            frames[name] = d

    base_cl = cluster_list(base)
    a0 = auroc(base.correct.values.astype(int), base.conf_first.values.astype(float))
    rng = np.random.default_rng(0)
    rows = []
    for name in [n for n, _ in runs if n in frames]:
        if name == "R0":
            continue
        d = frames[name]
        a1 = auroc(d.correct.values.astype(int), d.conf_first.values.astype(float))
        row = {"rung": name, "auroc": round(a1, 4), "auroc_diff": round(a1 - a0, 4),
               "acc": round(d.correct.mean(), 4),
               "acc_diff": round(d.correct.mean() - base.correct.mean(), 4)}
        ad, sd, sk = boot(cluster_list(d), base_cl, rng)
        row["auroc_ci"] = "[%1.3f, %1.3f]" % tuple(np.percentile(ad, [2.5, 97.5]))
        row["acc_ci"] = "[%1.3f, %1.3f]" % tuple(np.percentile(sd, [2.5, 97.5]))
        row["skipped_reps"] = sk
        rows.append(row)
        print(f"  {name}: auroc_diff {a1 - a0:+.4f} {row['auroc_ci']}  "
              f"acc_diff {row['acc_diff']:+.4f} {row['acc_ci']}")

    seeds = {"R1": ("R1", "R1s1", "R1s2"), "C": ("C", "C1", "C2"), "R2": ("R2", "R2s1", "R2s2")}
    per = {r["rung"]: r for r in rows}
    print("\nper config, seed-level t-interval of paired differences (df=2, t=4.303):")
    conf_rows = []
    for name, group in seeds.items():
        a = np.array([per[r]["auroc_diff"] for r in group if r in per])
        s = np.array([per[r]["acc_diff"] for r in group if r in per])
        if len(a) < 3:
            print(f"  {name}: only {len(a)} seeds, skipped")
            continue
        h = 4.303 * a.std(ddof=1) / np.sqrt(len(a))
        g = 4.303 * s.std(ddof=1) / np.sqrt(len(s))
        print(f"  {name}: auroc {a.mean():+.4f} [{a.mean() - h:+.4f}, {a.mean() + h:+.4f}]"
              f"  acc {s.mean():+.4f} [{s.mean() - g:+.4f}, {s.mean() + g:+.4f}]")
        conf_rows.append({"config": name, "auroc_diff_mean": round(a.mean(), 4),
                          "auroc_diff_t_ci": "[%1.3f, %1.3f]" % (a.mean() - h, a.mean() + h),
                          "acc_diff_mean": round(s.mean(), 4),
                          "acc_diff_t_ci": "[%1.3f, %1.3f]" % (s.mean() - g, s.mean() + g)})

    out = paths.model / "paired_table.csv"
    pd.DataFrame(rows + conf_rows).to_csv(out, index=False)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
