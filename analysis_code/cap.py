"""The cap a KL anchor puts on the gold probability: c = (1 + lam * p) / (1 + lam), with p = p_base(gold).

It bounds the minimiser of CE + lam * KL(p_base || p_theta) on training items, not held-out confidence.
"""
from __future__ import annotations

import numpy as np


def cap(lam, p):
    lam, p = np.asarray(lam, float), np.asarray(p, float)
    return (1.0 + lam * p) / (1.0 + lam)


def lam_for_cap(c, p):
    """Anchor weight that gives cap c at base gold probability p. Needs c > p."""
    c, p = np.asarray(c, float), np.asarray(p, float)
    if np.any(c <= p) or np.any(c >= 1):
        raise ValueError("need p < c < 1")
    return (1.0 - c) / (c - p)


def label_smoothing_target(c: float, n_other: int):
    """Gold target mass c; the rest is shared equally by the other valid answers."""
    if not (0 < c <= 1) or n_other < 1:
        raise ValueError("need 0 < c <= 1 and n_other >= 1")
    return c, (1.0 - c) / n_other


def print_table(lams=(0.25, 0.5, 1, 2, 4), ps=(0.5, 0.6, 0.7)):
    print("lam  " + "  ".join(f"p={p:.1f}" for p in ps))
    for l in lams:
        print(f"{l:<5}" + "  ".join(f"{float(cap(l, p)):.3f}" for p in ps))


if __name__ == "__main__":
    print_table()
