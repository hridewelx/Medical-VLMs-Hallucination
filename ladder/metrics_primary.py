"""Primary calibration metrics for the ladder, on the constrained instrument.

The study's primary instrument is `conf_norm` (probability of the constrained answer among the
valid answer tokens) paired with `correct_c` (constrained-answer correctness). `conf_first` is
format-sensitive and is reported as a secondary instrument only.

Pure numpy, no I/O: every function takes arrays and returns floats. Probabilities are clipped to
[1e-6, 1 - 1e-6] so logit / NLL stay finite.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def _clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def ece(conf, correct, bins: int = 10) -> float:
    """Equal-width-bin expected calibration error, weighted by bin count.

    Bin i covers [i/bins, (i+1)/bins); the last bin includes 1.0. Empty bins contribute zero.
    """
    conf = _clip(conf)
    correct = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    cnt = np.bincount(idx, minlength=bins).astype(float)
    sum_conf = np.bincount(idx, weights=conf, minlength=bins)
    sum_ok = np.bincount(idx, weights=correct, minlength=bins)
    nz = cnt > 0
    gaps = np.abs(sum_conf[nz] / cnt[nz] - sum_ok[nz] / cnt[nz])
    return float(np.sum(cnt[nz] / conf.size * gaps))


def auroc(conf, correct) -> float:
    """Rank-based AUROC (Mann-Whitney), average ranks for ties."""
    conf = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(conf, kind="mergesort")
    sorted_conf = conf[order]
    ranks = np.empty(len(conf), dtype=float)
    i = 0
    while i < len(conf):
        j = i
        while j + 1 < len(conf) and sorted_conf[j + 1] == sorted_conf[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def tie_fraction(conf) -> float:
    """Share of item pairs whose confidence values are exactly equal, over all pairs.

    This is generated rather than asserted: a value near zero licenses "no tied pairs" in the
    AUROC / bootstrap discussion.
    """
    conf = np.asarray(conf, dtype=float)
    n = len(conf)
    if n < 2:
        return float("nan")
    _, counts = np.unique(conf, return_counts=True)
    tied = float(np.sum(counts * (counts - 1) / 2.0))
    return tied / (n * (n - 1) / 2.0)


def confident_wrong(conf, correct, tau: float = 0.8) -> float:
    """Fraction of ALL items that are wrong and answered at or above `tau`.

    This is the joint rate, not the error rate conditional on being confident: it falls when a
    scaling pushes answers below `tau`, which is exactly what the scaled column is meant to show.
    """
    conf = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    if conf.size == 0:
        return float("nan")
    return float(np.mean((y == 0) & (conf >= tau)))


def risk_at_coverage(conf, correct, coverage: float) -> float:
    """Error rate among the top `ceil(coverage * n)` items by confidence (descending)."""
    conf = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    n = len(conf)
    k = int(np.ceil(coverage * n))
    if n == 0 or k <= 0:
        return float("nan")
    order = np.argsort(-conf, kind="mergesort")[:k]
    return float(np.mean(y[order] == 0))


def _logit(p) -> np.ndarray:
    p = _clip(p)
    return np.log(p / (1.0 - p))


def apply_temperature(conf, T: float) -> np.ndarray:
    """p' = sigmoid(logit(p) / T)."""
    if T <= 0:
        raise ValueError(f"temperature must be positive, got {T}")
    return 1.0 / (1.0 + np.exp(-_logit(conf) / T))


def _nll(p, y) -> float:
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(conf, correct, grid=(0.5, 16.0, 0.01), objective: str = "nll") -> float:
    """In-sample scalar temperature on a fixed grid.

    objective='nll' fits sigmoid(logit(p)/T) by NLL (Guo-style for two-option items only);
    objective='ece' minimises the binned ECE directly. Both are in-sample fits: they are not held
    out.
    """
    assert objective in ("nll", "ece"), f"objective must be 'nll' or 'ece', got {objective!r}"
    lo, hi, step = grid
    temps = np.arange(lo, hi + step / 2.0, step)
    y = np.asarray(correct, dtype=float)
    if objective == "nll":
        vals = [_nll(apply_temperature(conf, t), y) for t in temps]
    else:
        vals = [ece(apply_temperature(conf, t), y) for t in temps]
    return float(temps[int(np.argmin(vals))])


def fit_temperature_fast(conf, correct, grid=(0.5, 16.0, 0.01)) -> float:
    """`fit_temperature(..., objective='nll')` vectorised over the temperature grid.

    Same grid, same clipping, same first-minimum rule; used by the image bootstrap, where the
    reference implementation would be too slow (1,000 refits per run). A unit test asserts that
    the two return the same grid point.
    """
    lo, hi, step = grid
    temps = np.arange(lo, hi + step / 2.0, step)
    # -log sigmoid(z) = softplus(-z) and -log(1 - sigmoid(z)) = softplus(z); clipping the
    # probability to EPS is the same as clipping z to [logit(EPS), logit(1 - EPS)].
    bound = float(-np.log(EPS / (1.0 - EPS)))
    z = np.clip(_logit(conf)[:, None] / temps[None, :], -bound, bound)
    y = np.asarray(correct, dtype=float)[:, None]
    vals = np.mean(y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(0.0, z), axis=0)
    return float(temps[int(np.argmin(vals))])


def nll_curves_by_group(conf, correct, groups, grid=(0.5, 16.0, 0.01)):
    """NLL on the temperature grid for each group (e.g. image): an n_groups x n_temps matrix.

    `groups` is a zero-based integer label per item. Row sums are the total NLL of the items in
    that group; reweighting the rows by bootstrap multiplicities therefore gives the NLL of a
    resampled set without recomputing the loss for every item. Same grid and clipping as
    `fit_temperature(..., objective='nll')`.
    """
    lo, hi, step = grid
    temps = np.arange(lo, hi + step / 2.0, step)
    bound = float(-np.log(EPS / (1.0 - EPS)))
    z = _logit(conf)
    y = np.asarray(correct, dtype=float)
    groups = np.asarray(groups)
    n_groups = int(groups.max()) + 1 if len(groups) else 0
    out = np.zeros((n_groups, len(temps)))
    for g in range(n_groups):
        m = groups == g
        zg = np.clip(z[m][:, None] / temps[None, :], -bound, bound)
        yg = y[m][:, None]
        out[g] = np.sum(yg * np.logaddexp(0.0, -zg) + (1.0 - yg) * np.logaddexp(0.0, zg), axis=0)
    return temps, out


def transfer(conf_run, conf_r0):
    """OLS of logit(conf_run) on logit(conf_r0). Returns (slope, R^2)."""
    x = _logit(conf_r0)
    y = _logit(conf_run)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float("nan"), float("nan")
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    pred = design @ np.array([slope, intercept])
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(r2)
