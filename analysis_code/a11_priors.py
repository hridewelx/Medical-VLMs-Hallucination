"""A11: priors baselines. How much accuracy can a prior reach without looking at the image?

1. Always-yes and always-no accuracy on the binary items. Mixed-set prior baseline (binary: the better constant,
   multiple-choice: mean chance) for the full battery and for a random screening subset (used by the D1 rule).
2. A question-only classifier (TF-IDF + logistic regression) trained on the training pool, tested on the battery's binary items.

The pool file is ladder/outputs/ladder/pool/train_pool.jsonl. Its field names are not known here, so the script looks for
common names and prints the keys it found if it cannot pick them. Pass --q-field / --a-field to override.

    python a11_priors.py --pool ladder/outputs/ladder/pool/train_pool.jsonl --screen 200 --out out/a11
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import RUN_ROOT, auroc, binary_mask, load_arm

Q_CANDS = ["question", "q", "Question", "text", "prompt"]
A_CANDS = ["answer", "gold", "a", "Answer", "label", "answer_text"]


def pick(keys, cands, override):
    if override:
        return override
    for c in cands:
        if c in keys:
            return c
    raise SystemExit(f"cannot find a field among {cands}; keys present: {sorted(keys)}. Use --q-field / --a-field.")


def prior_baseline(df: pd.DataFrame) -> dict:
    b = df[binary_mask(df)]
    gold = b["gold"].astype(str).str.lower()
    acc_no, acc_yes = float((gold == "no").mean()), float((gold == "yes").mean())
    mc = df[~df.index.isin(b.index)]
    chance = float(mc["chance"].mean()) if ("chance" in mc and len(mc)) else float("nan")
    n_b, n_m = len(b), len(mc)
    best_const = max(acc_no, acc_yes)
    mixed = (n_b * best_const + n_m * (chance if n_m else 0.0)) / max(n_b + n_m, 1)
    return {"n": len(df), "n_binary": n_b, "n_mc": n_m, "yes_rate_gold": acc_yes, "always_no_acc": acc_no,
            "always_yes_acc": acc_yes, "mc_chance": chance, "mixed_prior_acc": mixed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RUN_ROOT))
    ap.add_argument("--base", default=None)
    ap.add_argument("--pool", default="ladder/outputs/ladder/pool/train_pool.jsonl")
    ap.add_argument("--q-field", default=None)
    ap.add_argument("--a-field", default=None)
    ap.add_argument("--screen", type=int, default=200, help="size of the random screening subset (D1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/a11")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    bat = load_arm("R0", 0, Path(a.root), a.base)
    res = {"full_battery": prior_baseline(bat)}
    sub = bat.sample(n=min(a.screen, len(bat)), random_state=a.seed)
    res[f"screen_{a.screen}_seed{a.seed}"] = prior_baseline(sub)
    base_acc = float(bat["correct_c"].mean())
    res["base_model"] = {"accuracy_all_items": base_acc,
                         "accuracy_binary_items": float(bat[binary_mask(bat)]["correct_c"].mean())}

    # question-only classifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    recs = [json.loads(l) for l in open(a.pool, encoding="utf8") if l.strip()]
    keys = set(recs[0].keys())
    qf, af = pick(keys, Q_CANDS, a.q_field), pick(keys, A_CANDS, a.a_field)
    tr = pd.DataFrame({"q": [str(r.get(qf, "")) for r in recs], "a": [str(r.get(af, "")).strip().lower() for r in recs]})
    tr = tr[tr["a"].isin(["yes", "no"])]
    print(f"pool: {len(recs)} records, {len(tr)} yes/no (fields: question={qf}, answer={af})")
    bb = bat[binary_mask(bat)].copy()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(vec.fit_transform(tr["q"]), (tr["a"] == "yes").astype(int))
    p = clf.predict_proba(vec.transform(bb["question"].astype(str)))[:, 1]
    y = (bb["gold"].astype(str).str.lower() == "yes").astype(int).to_numpy()
    res["question_only"] = {"binary_accuracy": float(((p >= 0.5).astype(int) == y).mean()),
                            "binary_auroc_for_yes": auroc(p, y), "n_train_yes_no": int(len(tr)),
                            "pool_yes_rate": float((tr["a"] == "yes").mean())}
    (out / "a11_priors.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("\nD1 rule: a candidate model must beat mixed_prior_acc (on the same screening items) by the pre-chosen margin;\n"
          "run the same rule on Qwen2.5-VL-3B first. Note: the base accuracy on binary items alone may be close to the always-no figure.")


if __name__ == "__main__":
    main()
