"""Calibration and confident-wrong metrics, image-clustered bootstrap. Pure functions, no GPU."""
from __future__ import annotations

import numpy as np


def ece(conf, correct, n_bins=10):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1); tot = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any(): tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


def mean_conf_wrong(conf, correct):
    w = np.asarray(correct) == 0
    return float(np.mean(np.asarray(conf)[w])) if w.any() else float("nan")


def cw_rate(conf, correct, thr):
    """Confident-wrong rate over ALL items."""
    return float(np.mean((np.asarray(correct) == 0) & (np.asarray(conf) >= thr)))


STATS = {"acc": lambda c, y: float(np.mean(y)), "mean_conf": lambda c, y: float(np.mean(c)), "ece10": ece,
         "brier": lambda c, y: float(np.mean((np.asarray(c) - np.asarray(y)) ** 2)), "mean_conf_wrong": mean_conf_wrong,
         **{f"cw@{t}": (lambda c, y, t=t: cw_rate(c, y, t)) for t in (0.5, 0.7, 0.8, 0.9)}}


def auroc(c, y):
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y): return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, c))


def summarize(df, conf_col, correct_col="correct"):
    d = df[[conf_col, correct_col]].dropna()
    if len(d) == 0: return {"n": 0}
    c, y = d[conf_col].values, d[correct_col].values.astype(int)
    out = {"n": int(len(d))}; out.update({k: f(c, y) for k, f in STATS.items()}); out["auroc"] = auroc(c, y)
    return out


def cluster_ci(df, fn, B=500, seed=0, cluster="image_key"):
    """fn(sub_df)->float. Resamples whole images, because items on one image are not independent."""
    df = df.reset_index(drop=True); groups = list(df.groupby(cluster).indices.values())
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(df.iloc[np.concatenate([groups[i] for i in pick])]))
    return float(fn(df)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
