"""Shared helpers for the no-training analyses (steps 0 and A).

Column names come from the header of ladder/outputs/ladder/qwen25vl_3b/R2/eval/predictions.csv:
uid, image_key, question_type (binary | multi-choice), subtype (anatomy | symptom | measurement | radiology),
gold, pred_c (constrained prediction), conf_norm (constrained confidence), correct_c, valid_mass, chance, ...
Run from the repository root so the default paths resolve, or pass --root / --base.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import rankdata

RUN_ROOT = Path("ladder/outputs/ladder/qwen25vl_3b")
E0_BASE = Path("e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv")
REQUIRED = ["uid", "image_key", "question_type", "subtype", "gold", "pred_c", "conf_norm", "correct_c"]
CLIP = 1e-6
# paper arm name -> run-directory name (Table 13 of the draft uses the directory names)
ARM_DIRS = {"B500": "RADB500", "C500": "RADC500"}


# ----------------------------------------------------------------------------- paths and loading
def run_name(arm: str, seed: int = 0) -> str:
    """Seed 0 uses the plain name. Seeds 1 and 2 add 's1' or 's2', except the control (C, C1, C2)."""
    arm = ARM_DIRS.get(arm, arm)
    if seed == 0:
        return arm
    return f"C{seed}" if arm == "C" else f"{arm}s{seed}"


def predictions_path(arm: str, seed: int = 0, root: Path = RUN_ROOT, base: Path | None = None) -> Path:
    root = Path(root)
    if arm == "R0":
        cands = [Path(base)] if base else []
        cands += [root / "R0" / "eval" / "predictions.csv", E0_BASE]
        for p in cands:
            if p.exists():
                return p
        raise FileNotFoundError(f"base predictions not found; tried {[str(c) for c in cands]}")
    p = root / run_name(arm, seed) / "eval" / "predictions.csv"
    if not p.exists():
        raise FileNotFoundError(str(p))
    return p


def load_predictions(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; found {list(df.columns)}")
    df = df.sort_values("uid").reset_index(drop=True)
    df["correct_c"] = df["correct_c"].astype(int)
    df["conf_norm"] = df["conf_norm"].astype(float)
    return df


def load_arm(arm: str, seed: int = 0, root: Path = RUN_ROOT, base: Path | None = None) -> pd.DataFrame:
    return load_predictions(predictions_path(arm, seed, root, base))


def paired(base: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    """Merge two runs on uid. Columns get suffixes _b (base) and _f (fine-tuned)."""
    keep = ["uid", "image_key", "question_type", "subtype", "gold", "pred_c", "conf_norm", "correct_c"]
    m = base[keep].merge(ft[keep], on="uid", suffixes=("_b", "_f"))
    if len(m) != len(base) or len(m) != len(ft):
        raise ValueError(f"item sets differ: base {len(base)}, ft {len(ft)}, merged {len(m)}")
    if not (m.image_key_b == m.image_key_f).all():
        raise ValueError("image_key differs between runs for the same uid")
    m["image_key"] = m["image_key_b"]
    m["question_type"] = m["question_type_b"]
    m["subtype"] = m["subtype_b"]
    m["gold"] = m["gold_b"]
    return m.drop(columns=["image_key_b", "image_key_f", "question_type_b", "question_type_f",
                           "subtype_b", "subtype_f", "gold_b", "gold_f"])


# ----------------------------------------------------------------------------- binary items, signed log-odds
def p_yes(pred_c, conf_norm) -> np.ndarray:
    """P(yes) for binary items. conf_norm is the larger of two valid-token probabilities, so this is exact."""
    pred = np.asarray(pd.Series(pred_c).astype(str).str.strip().str.lower())
    conf = np.asarray(conf_norm, dtype=float)
    return np.where(pred == "yes", conf, 1.0 - conf)


def signed_logit_yes(pred_c, conf_norm) -> np.ndarray:
    return logit(np.clip(p_yes(pred_c, conf_norm), CLIP, 1 - CLIP))


def binary_mask(df, suffix: str = "") -> np.ndarray:
    gold = df[f"gold{suffix}" if f"gold{suffix}" in df else "gold"].astype(str).str.lower()
    return (df["question_type"].eq("binary") & gold.isin(["yes", "no"])).to_numpy()


# ----------------------------------------------------------------------------- metrics
def cw_rate(conf, correct, tau: float = 0.8) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, int)
    return float(np.mean((conf >= tau) & (correct == 0)))


def ece(conf, correct, bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def auroc(conf, correct) -> float:
    """Rank-based AUROC of confidence for predicting correctness. Ties get average ranks."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, int)
    n_pos, n_neg = int(correct.sum()), int((1 - correct).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(conf)
    return float((r[correct == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(conf, correct, coverages=None, n_shuffles: int = 100, seed: int = 0):
    """Return (coverages, risk at each coverage, AURC). Ties in confidence are broken at random and averaged."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, int)
    n = len(conf)
    coverages = np.linspace(0.1, 1.0, 10) if coverages is None else np.asarray(coverages, float)
    ks = np.maximum((np.ceil(coverages * n)).astype(int), 1)
    rng = np.random.default_rng(seed)
    risks = np.zeros(len(ks))
    aurc = 0.0
    err = 1 - correct
    for _ in range(n_shuffles):
        order = np.lexsort((rng.random(n), -conf))
        cum = np.cumsum(err[order]) / np.arange(1, n + 1)
        risks += cum[ks - 1]
        aurc += cum.mean()
    return coverages, risks / n_shuffles, aurc / n_shuffles


def apply_temperature(conf, T: float) -> np.ndarray:
    return expit(logit(np.clip(np.asarray(conf, float), CLIP, 1 - CLIP)) / T)


def fit_temperature(conf, correct, lo: float = 0.05, hi: float = 50.0) -> float:
    """Single logit temperature on the confidence of the predicted answer, fitted by NLL.
    This reimplements the idea of the committed temperature table. Expect close but not identical values,
    because the committed fits are cross-fitted over 100 image splits."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    z = logit(np.clip(conf, CLIP, 1 - CLIP))

    def nll(logT):
        p = np.clip(expit(z / np.exp(logT)), CLIP, 1 - CLIP)
        return -np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p))

    res = minimize_scalar(nll, bounds=(np.log(lo), np.log(hi)), method="bounded")
    return float(np.exp(res.x))


# ----------------------------------------------------------------------------- image-clustered bootstrap
def cluster_bootstrap(df: pd.DataFrame, stat, n_boot: int = 1000, seed: int = 0, level: float = 0.95,
                      col: str = "image_key"):
    """stat(df) -> float or 1-D array. Returns (point, lo, hi), each with the same shape as the statistic."""
    groups = [np.asarray(ix) for ix in df.groupby(col).indices.values()]
    rng = np.random.default_rng(seed)
    point = np.asarray(stat(df), float)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        vals.append(np.asarray(stat(df.iloc[idx]), float))
    vals = np.stack(vals)
    a = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(vals, [a, 100 - a], axis=0)
    return point, lo, hi


def t_interval(values, level: float = 0.95):
    """Mean and t-interval over seeds (df = n - 1)."""
    from scipy.stats import t

    v = np.asarray(values, float)
    n = len(v)
    m = v.mean()
    if n < 2:
        return m, float("nan"), float("nan")
    h = t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(m), float(m - h), float(m + h)


# ----------------------------------------------------------------------------- CLI helpers
def add_common_args(ap: argparse.ArgumentParser, arms_default=None):
    ap.add_argument("--root", default=str(RUN_ROOT), help="folder holding one directory per run")
    ap.add_argument("--base", default=None, help="base-model predictions.csv if it is not under --root/R0")
    ap.add_argument("--arms", nargs="+", default=arms_default or ["R2", "C", "DIST500"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="out")
    return ap


def existing_runs(arms, seeds, root, base=None):
    """Yield (arm, seed, dataframe) for the runs that exist. Prints the ones that do not."""
    for arm in arms:
        for s in seeds:
            try:
                yield arm, s, load_arm(arm, s, Path(root), base)
            except FileNotFoundError as e:
                print(f"skip {arm} seed {s}: {e}")
