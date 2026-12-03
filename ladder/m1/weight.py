"""Pick the M1 weight by matching the anchor's mean confidence on the training items. numpy only.

Imports:     numpy.
Imported by: you, once, before any M1 run (the result is pinned in the dated prereg note).

For a binary row, CE drives the mass outside the two answer classes to zero, so at the minimiser of
    CE + lam * max(0, m - m_base)^2          (token-normalised, as in margin.py)
the gold-class share is sigmoid(m_base + d) with d >= 0 solving  1 - sigmoid(m_base + d) = 2 * lam * d.
The anchor's gold-class share at its minimiser is (1 + lam pg) / (1 + lam (pg + po)) from the base class masses.
`matched_lambda` returns the M1 weight whose MEAN share equals the anchor's at lam_anchor. The share is what conf_norm,
and so cw@0.8, reads. Use BOTH class masses (p_cls_base, p_oth_base from t3.answer_position_stats): assuming
po = 1 - pg is wrong whenever valid_mass < 1 (the matched weight drops from 0.10 to 0.08 at valid_mass 0.85).
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def m1_equilibrium_share(m_base, lam):
    """Gold-class share at the M1 minimiser for each item (vectorised bisection)."""
    m_base = np.asarray(m_base, float)
    lo, hi = np.zeros_like(m_base), np.full_like(m_base, 1e3)
    for _ in range(200):
        mid = (lo + hi) / 2
        f = (1 - _sigmoid(m_base + mid)) - 2 * lam * mid          # decreasing in d, f(0) > 0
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
        if m1_equilibrium_share(m_base, mid).mean() > target:      # mean share falls as lam rises
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
