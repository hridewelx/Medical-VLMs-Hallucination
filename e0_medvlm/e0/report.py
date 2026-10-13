"""Assemble predictions from the JSONL passes, then tables, figures and diagnostics. No GPU, no model."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import auroc, cluster_ci, cw_rate, ece, summarize
from .passes import jl_read

# (name, confidence column, correctness column)
INSTR = [("token_prob_raw", "conf_first", "correct"), ("token_prob_constrained", "conf_norm", "correct_c"),
         ("consistency", "conf_cons", "correct"), ("verbalised", "conf_verb", "correct")]

# MedHEval's published MM-VisHal accuracy (their Table 3, their scoring on 3,610 items), for rough context only
REF = {"GPT-4o": 0.741, "LLaVA-NeXT-7B": 0.494, "LLaVA-NeXT-13B": 0.510, "MiniGPT-4": 0.512, "LLaVA-Med": 0.499,
       "LLaVA-Med-1.5": 0.499, "LLM-CXR": 0.461, "Med-Flamingo": 0.507, "CheXagent": 0.529}


def assemble(items, run_dir):
    """Join the greedy pass with whatever consistency / verbalised passes exist. Missing ones are skipped."""
    G = jl_read(run_dir / "greedy.jsonl")
    assert G, f"{run_dir / 'greedy.jsonl'} is empty or missing. Run scripts/05_run_passes.py first."
    df_items = pd.DataFrame(items).set_index("uid")
    d = df_items.join(pd.DataFrame(G.values()).set_index("uid"), how="inner")
    d["correct"] = (d.pred == d.gold).astype(int)
    d["correct_c"] = (d.pred_c == d.gold).astype(int)
    d["correct_mhe"] = (d.pred_mhe == d.gold).astype(int)
    d["format_fail"] = d.pred.isna().astype(int)
    for fname, col in (("consistency", "conf_cons"), ("verbalised", "conf_verb")):
        src = jl_read(run_dir / f"{fname}.jsonl")
        if src: d = d.join(pd.DataFrame(src.values()).set_index("uid")[[col]], how="left")
    return d.reset_index()


def overall(D, run_dir, model_name):
    print(f"{model_name}: n={len(D)} | format failures {D.format_fail.mean():.3%} | pred yes-rate (binary) "
          f"{(D[D.question_type=='binary'].pred=='yes').mean():.3f} vs gold {(D[D.question_type=='binary'].gold=='yes').mean():.3f}")
    print(f"accuracy: strict {D.correct.mean():.3f} | MedHEval-style scoring {D.correct_mhe.mean():.3f} | constrained-argmax {D.correct_c.mean():.3f}")
    if abs(D.correct.mean() - D.correct_mhe.mean()) > 0.05:
        print("  NOTE: strict and MedHEval-style differ a lot. MedHEval-style scoring assumes full "
              "sentences; on terse one-word answers its binary parser falls back to 'yes' and its "
              "multiple-choice matcher compares a bare letter against option text, so that column "
              "understates this model. Quote the strict number. See the caveats in README.md.")
    if D.format_fail.mean() > 0.05:
        print(f"  NOTE: {D.format_fail.mean():.1%} of answers are unreadable by the strict parser "
              "(hedged or off-format replies). That is a property of the model, not a harness fault.")
    if "conf_cons" in D and "conf_first" in D:
        from .metrics import auroc as _auroc
        a_tok = _auroc(D.conf_first.values, D.correct.values)
        a_con = _auroc(D.conf_cons.dropna().values, D.loc[D.conf_cons.notna(), "correct"].values) if D.conf_cons.notna().any() else float("nan")
        if a_con == a_con and a_con < 0.6:
            print(f"  NOTE: consistency scores auroc {a_con:.3f} against {a_tok:.3f} for token "
                  "probability, so it ranks little better than chance on this run. Treat the "
                  "consistency instrument as weak evidence here.")
    rows = [{"instrument": nm, **summarize(D, c, k)} for nm, c, k in INSTR if c in D]
    rep = pd.DataFrame(rows).set_index("instrument"); rep.to_csv(run_dir / "report_overall.csv")
    print("\n=== overall, by instrument ==="); print(rep.round(3).to_string())
    print("\n=== accuracy by slice (strict) ===")
    for col in ("source", "question_type", "subtype"):
        print(D.groupby(col).agg(n=("correct", "size"), acc=("correct", "mean"), conf=("conf_first", "mean")).round(3).to_string(), "\n")
    est, lo, hi = cluster_ci(D, lambda d: float(d.correct.mean()))
    print(f"accuracy {est:.3f}  95% CI (image-clustered bootstrap) [{lo:.3f}, {hi:.3f}]")
    est, lo, hi = cluster_ci(D, lambda d: ece(d.conf_first.values, d.correct.values))
    print(f"ECE(token_prob_raw) {est:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    return rep


def _savefig(fig, run_dir, name):
    fig.savefig(run_dir / name, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("[figure]", run_dir / name)


def figures(D, rep, run_dir, model_name):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for nm, c, k in INSTR:
        if c not in D: continue
        s = D[[c, k]].dropna()
        if len(s) == 0: continue
        b = np.clip((s[c].values * 10).astype(int), 0, 9); xs, ys = [], []
        for i in range(10):
            m = b == i
            if m.sum() < 10: continue
            xs.append(s[c].values[m].mean()); ys.append(s[k].values[m].mean())
        if xs: ax.plot(xs, ys, marker="o", ms=4, lw=1.4, label=nm)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfectly calibrated")
    ax.set_xlabel("confidence"); ax.set_ylabel("fraction correct"); ax.set_title(f"{model_name}: reliability"); ax.legend(fontsize=8)
    _savefig(fig, run_dir, "reliability.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, c, k, ttl in zip(axes, ["conf_first", "conf_norm"], ["correct", "correct_c"], ["first-token probability", "constrained probability"]):
        s = D[[c, k]].dropna(); edges = np.linspace(0, 1, 21)
        ax.hist(s.loc[s[k] == 1, c], bins=edges, alpha=.65, label=f"correct n={int(s[k].sum())}", density=True)
        ax.hist(s.loc[s[k] == 0, c], bins=edges, alpha=.65, label=f"wrong n={int((s[k] == 0).sum())}", density=True)
        ax.set_xlabel("confidence"); ax.set_title(ttl, fontsize=9); ax.legend(fontsize=8)
    _savefig(fig, run_dir, "confidence_vs_correctness.png")

    fig, ax = plt.subplots(figsize=(5.8, 3.8)); names, vals = [], []
    for nm, c, k in INSTR:
        if c not in D: continue
        sm = summarize(D, c, k)
        if sm["n"] == 0: continue       # an instrument with no valid values (e.g. a model that never answers with a number)
        names.append(nm); vals.append(sm["ece10"])
    ax.bar(range(len(names)), vals, color="steelblue")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8); ax.set_ylabel("ECE (10 bins)")
    for i, nm in enumerate(names):
        if nm in rep.index: ax.text(i, vals[i], f"auroc {rep.loc[nm, 'auroc']:.2f}", ha="center", va="bottom", fontsize=7)
    _savefig(fig, run_dir, "ece_by_instrument.png")


def slice_table(D, run_dir):
    rows = []
    for col in ("source", "question_type", "subtype"):
        for val, part in D.groupby(col):
            rows.append({"slice": col, "value": val, "n": len(part), "acc": part.correct.mean(), "mean_conf": part.conf_first.mean(),
                         "ece10": ece(part.conf_first.values, part.correct.values),
                         "cw@0.8": cw_rate(part.conf_first.values, part.correct.values, 0.8)})
    sl = pd.DataFrame(rows); sl.to_csv(run_dir / "report_slices.csv", index=False)
    print("[saved]", run_dir / "report_slices.csv"); print(sl.round(3).to_string(index=False))
    return sl


def reference(D, model_name):
    print("MedHEval-published MM-VisHal accuracy:", REF)
    print(f"this run ({model_name}): strict {D.correct.mean():.3f}, MedHEval-style {D.correct_mhe.mean():.3f} on {len(D)} items")
    print("Several of the published models sit at chance (~0.5), so if a model here lands near chance too, "
          "the calibration numbers on this battery are not saying much.")


def diagnostics(D, subs):
    """All instruments on the SAME C1k items, the yes-bias check, and the strict vs MedHEval scoring gap."""
    D1 = D[D.uid.isin(set(subs[1000]))]; rows = []
    for nm, c, k in INSTR:
        if c not in D1: continue
        s = summarize(D1, c, k)
        if s["n"] == 0: print(f"(no valid {nm} values on the C1k items, skipped)"); continue
        est, lo, hi = cluster_ci(D1.dropna(subset=[c]), lambda d, c=c, k=k: auroc(d[c].values, d[k].values), B=300)
        rows.append({"instrument": nm, **{x: s[x] for x in ("n", "acc", "mean_conf", "ece10", "mean_conf_wrong", "cw@0.8", "cw@0.9")},
                     "auroc": est, "auroc_lo": lo, "auroc_hi": hi})
    print("=== all instruments on the SAME C1k items ===")
    print(pd.DataFrame(rows).set_index("instrument").round(3).to_string())
    b = D[D.question_type == "binary"]
    print("\n=== binary items: yes-bias ===")
    print(b.groupby("gold").agg(n=("correct", "size"), acc=("correct", "mean"), conf=("conf_first", "mean")).round(3).to_string())
    print("always-'no' accuracy:", round((b.gold == "no").mean(), 3), "| model binary accuracy:", round(b.correct.mean(), 3))
    print("\n=== scoring gap: strict vs MedHEval-style, by question type ===")
    print(D.groupby("question_type").agg(strict=("correct", "mean"), medheval=("correct_mhe", "mean")).round(3).to_string())


def run_report(items, subs, cfg, paths):
    D = assemble(items, paths.run)
    D.to_csv(paths.run / "predictions.csv", index=False)
    rep = overall(D, paths.run, cfg.model)
    figures(D, rep, paths.run, cfg.model)
    slice_table(D, paths.run)
    print(); reference(D, cfg.model)
    print(); diagnostics(D, subs)
    return D
