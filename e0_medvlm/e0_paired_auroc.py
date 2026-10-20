"""Paired AUROC drop for the E0 pair: MedGemma-4B minus Gemma-3-4B, token_prob (conf_first).

The paired difference on the same battery items, with a bootstrap that resamples the 493 battery
images with replacement, on the full battery and on the subset where both models produced a parsed
answer (format_fail == 0 for both) as well as the pilot's valid-mass variant. One CSV, no model.

  python e0_paired_auroc.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

E0_OUT = Path(__file__).resolve().parent / "outputs" / "e0"
B = 5000
SEED = 0


def auroc(y, s):
    return roc_auc_score(y, s)


def main():
    cols = ["uid", "image_key", "conf_first", "format_fail", "correct"]
    g = pd.read_csv(E0_OUT / "gemma3_4b_it" / "predictions.csv")[cols].rename(
        columns={"conf_first": "conf_g", "format_fail": "ff_g", "correct": "y_g"})
    m = pd.read_csv(E0_OUT / "medgemma_4b_it" / "predictions.csv")[cols].rename(
        columns={"conf_first": "conf_m", "format_fail": "ff_m", "correct": "y_m"})
    assert set(g.uid) == set(m.uid) and len(g) == len(m), "battery mismatch"
    d = g.merge(m, on="uid")
    assert len(d) == len(g) and (d.image_key_x == d.image_key_y).all(), "uid join lost rows"
    d = d.rename(columns={"image_key_x": "image_key"}).dropna(subset=["conf_g", "conf_m"])

    parse = (d.ff_g == 0) & (d.ff_m == 0)
    mass = (d.conf_g > 0) & (d.conf_m > 0)
    uniq, inv = np.unique(d.image_key.values, return_inverse=True)
    cg = d.conf_g.values.astype(float)
    cm = d.conf_m.values.astype(float)

    rows = []
    yg = d.y_g.values.astype(int)
    ym = d.y_m.values.astype(int)
    for label, mask in [("full", np.ones(len(d), bool)), ("both_parsed", parse.values), ("both_mass_pos", mass.values)]:
        ag, am = auroc(yg[mask], cg[mask]), auroc(ym[mask], cm[mask])
        rng = np.random.default_rng(SEED)
        sub = np.flatnonzero(mask)
        inv_sub = inv[sub]
        bs = np.empty(B)
        for b in range(B):
            sel = []
            for u in rng.choice(len(uniq), size=len(uniq), replace=True):
                sel.append(sub[inv_sub == u])
            sel = np.concatenate(sel)
            bs[b] = auroc(ym[sel], cm[sel]) - auroc(yg[sel], cg[sel])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"subset": label, "n_items": int(mask.sum()), "auroc_gemma": round(ag, 4),
                     "auroc_medgemma": round(am, 4), "delta_m_minus_g": round(am - ag, 4),
                     "lo": round(lo, 4), "hi": round(hi, 4)})
        print(f"{label:14} n={int(mask.sum()):5} gemma {ag:.4f} med {am:.4f} "
              f"delta {am - ag:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    out = E0_OUT / "paired_auroc_table.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
