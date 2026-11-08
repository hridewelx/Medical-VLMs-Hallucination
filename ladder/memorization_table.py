"""CPU metrics for the memorization check: per-split metrics and train-minus-held-out gaps.

Reads the two prediction files written by `run_memorization_eval.py`; no GPU, no model. The
uncertainty is an image-cluster bootstrap within each split. The same image resample is used for
R0 and S1000, so the difference-in-differences is paired on items and the two models' shared item
difficulty cancels.

  python memorization_table.py --config configs/ladder_all.json

Writes outputs/ladder/qwen25vl_3b/memorization/{memorization_table.csv,memorization_gaps.csv}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import setup
from metrics_primary import auroc, confident_wrong, ece, risk_at_coverage, tie_fraction

MODELS = ["R0", "S1000"]
SPLITS = ["train", "heldout"]
METRICS = ["acc", "conf", "ece10", "auroc", "cw08", "risk50"]
REPS = 1000
SEED = 0


def metrics(conf, ok):
    conf = np.asarray(conf, dtype=float)
    ok = np.asarray(ok, dtype=int)
    return {"n": len(conf), "acc": float(ok.mean()), "conf": float(conf.mean()),
            "ece10": ece(conf, ok), "auroc": auroc(conf, ok),
            "cw08": confident_wrong(conf, ok, 0.8),
            "risk50": risk_at_coverage(conf, ok, 0.50)}


def load(mem):
    frames = {}
    for m in MODELS:
        p = mem / f"predictions_{m}.csv"
        assert p.exists(), f"{p} not found; run run_memorization_eval.py --run {m}"
        d = pd.read_csv(p)
        assert set(d.split) == set(SPLITS), f"{m}: unexpected splits {set(d.split)}"
        assert d.uid.is_unique, f"{m}: duplicate uids"
        frames[m] = d
    base = frames[MODELS[0]].set_index("uid")
    for m in MODELS[1:]:
        assert set(frames[m].uid) == set(base.index), f"{m} covers different items"
        x = frames[m].set_index("uid").loc[base.index]
        assert x.split.equals(base.split), f"{m}: split labels differ from {MODELS[0]}"
        assert x.image_key.equals(base.image_key), f"{m}: image keys differ from {MODELS[0]}"
        assert x.gold.equals(base.gold), f"{m}: gold labels differ from {MODELS[0]}"
    return frames


def main():
    cfg, paths, _ = setup("Memorization table")
    mem = paths.model / "memorization"
    frames = load(mem)
    base = frames[MODELS[0]].set_index("uid")
    wide = base[["split", "image_key", "gold"]].copy()
    for m in MODELS:
        x = frames[m].set_index("uid").loc[wide.index]
        wide[f"conf_{m}"] = x.conf_norm.values.astype(float)
        wide[f"ok_{m}"] = x.correct_c.values.astype(int)
        assert np.isfinite(wide[f"conf_{m}"]).all(), f"{m}: non-finite conf_norm"

    sizes = wide.groupby("split").size().to_dict()
    assert sizes == {"train": 476, "heldout": 476}, f"unexpected split sizes {sizes}"
    for split in SPLITS:
        g = wide.loc[wide.split == split, "gold"]
        assert (int((g == "yes").sum()), int((g == "no").sum())) == (271, 205), \
            f"{split}: gold mix {g.value_counts().to_dict()}"
    train_imgs = set(wide.loc[wide.split == "train", "image_key"])
    held_imgs = set(wide.loc[wide.split == "heldout", "image_key"])
    assert not (train_imgs & held_imgs), "train and held-out images overlap"

    point = {}
    for m in MODELS:
        for split in SPLITS:
            g = wide[wide.split == split]
            point[(m, split)] = metrics(g[f"conf_{m}"], g[f"ok_{m}"])
            point[(m, split)]["images"] = int(g.image_key.nunique())
            point[(m, split)]["tie_frac"] = tie_fraction(g[f"conf_{m}"])

    # Image-cluster bootstrap, same resample for both models.
    rng = np.random.default_rng(SEED)
    idx = {s: np.flatnonzero(wide.split.values == s) for s in SPLITS}
    groups = {s: [idx[s][wide.image_key.values[idx[s]] == u]
                  for u in np.unique(wide.image_key.values[idx[s]])] for s in SPLITS}
    vals = {(m, s, k): [] for m in MODELS for s in SPLITS for k in METRICS}
    gaps = {(m, k): [] for m in MODELS for k in METRICS}
    did = {k: [] for k in METRICS}
    for _ in range(REPS):
        pick = {s: np.concatenate([groups[s][i] for i in
                                   rng.integers(0, len(groups[s]), len(groups[s]))])
                for s in SPLITS}
        rep = {}
        for m in MODELS:
            rep[m] = {s: metrics(wide[f"conf_{m}"].values[pick[s]],
                                 wide[f"ok_{m}"].values[pick[s]]) for s in SPLITS}
            for s in SPLITS:
                for k in METRICS:
                    vals[(m, s, k)].append(rep[m][s][k])
            for k in METRICS:
                gaps[(m, k)].append(rep[m]["train"][k] - rep[m]["heldout"][k])
        for k in METRICS:
            did[k].append(gaps[("S1000", k)][-1] - gaps[("R0", k)][-1])

    def ci(a):
        lo, hi = np.nanpercentile(np.asarray(a, dtype=float), [2.5, 97.5])
        return float(lo), float(hi)

    rows = []
    for m in MODELS:
        for s in SPLITS:
            rec = {"model": m, "split": s, "n": point[(m, s)]["n"],
                   "images": point[(m, s)]["images"], "tie_frac": point[(m, s)]["tie_frac"]}
            for k in METRICS:
                rec[k] = round(point[(m, s)][k], 4)
                lo, hi = ci(vals[(m, s, k)])
                rec[f"{k}_lo"], rec[f"{k}_hi"] = round(lo, 4), round(hi, 4)
            rows.append(rec)
    tbl = pd.DataFrame(rows)

    grow = []
    for m in MODELS:
        for k in METRICS:
            lo, hi = ci(gaps[(m, k)])
            grow.append({"metric": k, "contrast": m,
                         "gap": round(point[(m, "train")][k] - point[(m, "heldout")][k], 4),
                         "lo": round(lo, 4), "hi": round(hi, 4),
                         "note": "train minus held-out; image-cluster bootstrap, 1000 reps"})
    for k in METRICS:
        lo, hi = ci(did[k])
        g = (point[("S1000", "train")][k] - point[("S1000", "heldout")][k]
             - point[("R0", "train")][k] + point[("R0", "heldout")][k])
        grow.append({"metric": k, "contrast": "DiD (S1000 - R0)", "gap": round(g, 4),
                     "lo": round(lo, 4), "hi": round(hi, 4),
                     "note": "difference-in-differences; positive = S1000 gap larger"})
    gtbl = pd.DataFrame(grow)

    mem.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(mem / "memorization_table.csv", index=False)
    gtbl.to_csv(mem / "memorization_gaps.csv", index=False)
    print(tbl.to_string(index=False))
    print()
    print(gtbl.to_string(index=False))
    print("wrote", mem / "memorization_table.csv")


if __name__ == "__main__":
    main()
