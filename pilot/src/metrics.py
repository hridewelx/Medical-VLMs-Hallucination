"""Numpy-only metrics, so they can be unit-tested and reused on CPU."""
import re
import numpy as np


def first_word(text: str) -> str:
    m = re.findall(r"[a-z]+", text.lower())
    return m[0] if m else ""


def ece(conf, correct, n_bins: int = 10) -> float:
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def summarize(rows, conf_key):
    """rows: list of dicts with 'correct' (0/1) and conf_key. NaN confidences are dropped."""
    ok = [r for r in rows if r.get(conf_key) is not None and not np.isnan(r[conf_key])]
    if not ok:
        return {"n": 0}
    c = np.array([r[conf_key] for r in ok], float)
    y = np.array([r["correct"] for r in ok], float)
    out = {
        "n": int(len(ok)),
        "acc": float(y.mean()),
        "mean_conf": float(c.mean()),
        "ece10": ece(c, y, 10),
        "brier": float(np.mean((c - y) ** 2)),
    }
    if 0 < y.sum() < len(y):
        from sklearn.metrics import roc_auc_score
        out["auroc_conf_vs_correct"] = float(roc_auc_score(y, c))
    else:
        out["auroc_conf_vs_correct"] = None
    return out
