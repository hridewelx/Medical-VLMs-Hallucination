"""Format decomposition and paired AUROC for the E0 pair (Gemma-3-4B vs MedGemma-4B).

Two questions, both CPU-only:

  1. Format decomposition. For each model, how does token-probability AUROC look when the wrong
     answers are split by failure type? `auroc_parsed_wrong` scores correct answers against
     parsed-but-wrong ones; `auroc_unparseable` scores correct answers against answers the strict
     parser could not read. If confidence only tracks "did it answer in the expected shape", the
     second number is what inflates the headline AUROC.
  2. The paired constrained AUROC difference (MedGemma minus Gemma, `conf_norm` vs `correct_c`),
     with an image-clustered bootstrap over the 493 battery images.

Also reports binary accuracy against the majority-class baseline (59.0% on this battery).

  python e0_paired_auroc.py

Writes outputs/e0/format_decomposition.csv and (unchanged protocol) outputs/e0/paired_auroc_table.csv.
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
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, s))


def decomposition(d, name):
    y = d.correct.values.astype(int)
    ff = d.format_fail.values.astype(int)
    conf = d.conf_first.values.astype(float)
    parsed = ff == 0
    unparseable = ff == 1
    m_parsed = (y == 1) | ((y == 0) & parsed)
    m_unparse = (y == 1) | ((y == 0) & unparseable)
    binary = d.question_type.eq("binary").values
    gold_yes = d.gold[binary].eq("yes").mean()
    return {
        "model": name,
        "n": int(len(d)),
        "format_fail_rate": float(ff.mean()),
        "auroc_full": auroc(y, conf),
        "auroc_parsed_wrong": auroc(y[m_parsed], conf[m_parsed]),
        "auroc_unparseable": auroc(y[m_unparse], conf[m_unparse]),
        "auroc_constrained": auroc(d.correct_c.values.astype(int), d.conf_norm.values.astype(float)),
        "mean_conf_unparseable": float(conf[unparseable].mean()) if unparseable.any() else float("nan"),
        "mean_conf_correct": float(conf[y == 1].mean()),
        "binary_acc": float(y[binary].mean()),
        "binary_majority": float(max(gold_yes, 1 - gold_yes)),
        "auroc_constrained_delta": float("nan"),
        "auroc_constrained_lo": float("nan"),
        "auroc_constrained_hi": float("nan"),
    }


def main():
    cols = ["uid", "image_key", "question_type", "gold", "conf_first", "conf_norm",
            "format_fail", "correct", "correct_c"]
    g = pd.read_csv(E0_OUT / "gemma3_4b_it" / "predictions.csv")[cols]
    m = pd.read_csv(E0_OUT / "medgemma_4b_it" / "predictions.csv")[cols]
    assert set(g.uid) == set(m.uid) and len(g) == len(m), "battery mismatch"
    d = g.merge(m, on="uid", suffixes=("_g", "_m"))
    assert len(d) == len(g), "uid join lost rows"
    assert (d.image_key_g == d.image_key_m).all(), "image_key differs across the pair"
    d = d.rename(columns={"image_key_g": "image_key"})
    assert (d.question_type_g == d.question_type_m).all() and (d.gold_g == d.gold_m).all()

    gd = d.rename(columns={c: c[:-2] for c in d.columns if c.endswith("_g")})
    md = d.rename(columns={c: c[:-2] for c in d.columns if c.endswith("_m")})

    rows = [decomposition(gd, "gemma3_4b_it"), decomposition(md, "medgemma_4b_it")]

    # paired constrained AUROC delta, image-clustered
    yg = d.correct_c_g.values.astype(int)
    ym = d.correct_c_m.values.astype(int)
    cg = d.conf_norm_g.values.astype(float)
    cm = d.conf_norm_m.values.astype(float)
    ag, am = auroc(yg, cg), auroc(ym, cm)
    uniq, inv = np.unique(d.image_key.values, return_inverse=True)
    rng = np.random.default_rng(SEED)
    bs = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        sel = np.concatenate([np.flatnonzero(inv == u) for u in pick])
        bs[b] = auroc(ym[sel], cm[sel]) - auroc(yg[sel], cg[sel])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append({"model": "medgemma_minus_gemma", "n": int(len(d)),
                 "format_fail_rate": float("nan"),
                 "auroc_full": float("nan"), "auroc_parsed_wrong": float("nan"),
                 "auroc_unparseable": float("nan"), "auroc_constrained": am - ag,
                 "mean_conf_unparseable": float("nan"), "mean_conf_correct": float("nan"),
                 "binary_acc": float("nan"), "binary_majority": float("nan"),
                 "auroc_constrained_delta": am - ag,
                 "auroc_constrained_lo": lo, "auroc_constrained_hi": hi})

    out = E0_OUT / "format_decomposition.csv"
    tbl = pd.DataFrame(rows)
    tbl.to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        print(tbl.round(4).to_string(index=False))
    print(f"\npaired constrained AUROC: gemma {ag:.4f} medgemma {am:.4f} "
          f"delta {am - ag:+.4f} [{lo:+.4f}, {hi:+.4f}]  (image-clustered, B={B})")
    print("wrote", out)

    # keep the original conf_first protocol for provenance
    parse = (d.format_fail_g == 0) & (d.format_fail_m == 0)
    mass = (d.conf_first_g > 0) & (d.conf_first_m > 0)
    rows2 = []
    for label, mask in [("full", np.ones(len(d), bool)), ("both_parsed", parse.values), ("both_mass_pos", mass.values)]:
        mask = np.asarray(mask, bool)
        ag2, am2 = auroc(d.correct_g.values[mask], d.conf_first_g.values[mask]), \
            auroc(d.correct_m.values[mask], d.conf_first_m.values[mask])
        rng2 = np.random.default_rng(SEED)
        sub = np.flatnonzero(mask)
        inv_sub = inv[sub]
        bs2 = np.empty(B)
        for b in range(B):
            sel = np.concatenate([sub[inv_sub == u] for u in rng2.choice(len(uniq), size=len(uniq), replace=True)])
            bs2[b] = auroc(d.correct_m.values[sel], d.conf_first_m.values[sel]) - \
                auroc(d.correct_g.values[sel], d.conf_first_g.values[sel])
        lo2, hi2 = np.percentile(bs2, [2.5, 97.5])
        rows2.append({"subset": label, "n_items": int(mask.sum()), "auroc_gemma": round(ag2, 4),
                      "auroc_medgemma": round(am2, 4), "delta_m_minus_g": round(am2 - ag2, 4),
                      "lo": round(lo2, 4), "hi": round(hi2, 4)})
    out2 = E0_OUT / "paired_auroc_table.csv"
    pd.DataFrame(rows2).to_csv(out2, index=False)
    print("wrote", out2)


if __name__ == "__main__":
    main()
