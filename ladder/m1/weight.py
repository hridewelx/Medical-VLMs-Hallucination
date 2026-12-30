"""The M1 weight whose mean gold-class share at the minimiser equals the anchor's, on the training items.

At the M1 minimiser the share is sigmoid(m_base + d), with 1 - sigmoid(m_base + d) = 2 * lam * d. The anchor's is
(1 + lam pg) / (1 + lam (pg + po)). Use both base class masses: pg + po < 1.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def m1_equilibrium_share(m_base, lam):
    """Gold-class share at the M1 minimiser, per item (bisection)."""
    m_base = np.asarray(m_base, float)
    lo, hi = np.zeros_like(m_base), np.full_like(m_base, 1e3)
    for _ in range(200):
        mid = (lo + hi) / 2
        f = (1 - _sigmoid(m_base + mid)) - 2 * lam * mid  # decreasing in d
        lo, hi = np.where(f > 0, mid, lo), np.where(f > 0, hi, mid)
    return _sigmoid(m_base + (lo + hi) / 2)


def anchor_share(p_gold_base, p_other_base, lam):
    pg, po = np.asarray(p_gold_base, float), np.asarray(p_other_base, float)
    return (1 + lam * pg) / (1 + lam * (pg + po))


def matched_lambda(p_gold_base, p_other_base, lam_anchor=1.0):
    pg, po = np.asarray(p_gold_base, float), np.asarray(p_other_base, float)
    target = anchor_share(pg, po, lam_anchor).mean()
    m_base = np.log(pg) - np.log(po)
    lo, hi = 1e-4, 1e3
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if m1_equilibrium_share(m_base, mid).mean() > target:  # the mean share falls as lam rises
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
