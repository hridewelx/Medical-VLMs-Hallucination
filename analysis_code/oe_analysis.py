"""OE: the open-ended test (PREREG_NOTE_OE_OPEN_ENDED.md). CPU.

  py analysis_code/oe_analysis.py score     # gates, OE1, OE2 and the descriptives -> ladder/outputs/oe/summary/
  py analysis_code/oe_analysis.py sheet     # the blinded 100-answer hand check -> ladder/oe/handcheck.csv
  py analysis_code/oe_analysis.py agree     # agreement of the completed sheet with the automatic scoring

An answer's confidence is the share of its sampled answers that agree with it (oe_lib.agreement). Ties are ranked by the
answer's sequence probability, added at 1e-4 so it can never move an answer across a threshold."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "ladder"))
import oe_lib as L                                                       # noqa: E402
from common import auroc, cw_rate                         # noqa: E402
from ct_coverage_transfer import ct_run, errors_top                      # noqa: E402

TAU = L.TAU
C_RUNS, R2_RUNS = ["CRT", "C1RT", "C2RT"], ["R2RT", "R2s1RT", "R2s2RT"]
RISE, CT_MAE, AT_RISK, EMPTY_MAX, HAND_MIN = 0.05, 0.02, 0.10, 0.05, 0.90
OUT = HERE.parent / "ladder" / "outputs" / "oe" / "summary"
SHEET, KEY = HERE.parent / "ladder" / "oe" / "handcheck.csv", HERE.parent / "ladder" / "oe" / "handcheck_key.csv"


def frame(items: list, answers: list) -> pd.DataFrame:
    """One run's scored answers, in the columns the shared analysis code reads."""
    by = {a["uid"]: a for a in answers}
    miss = [it["uid"] for it in items if it["uid"] not in by]
    assert not miss, f"{len(miss)} items have no answer, e.g. {miss[:3]}"
    rows = []
    for it in items:
        a = by[it["uid"]]; s = L.score(a["text"], it["gold"], it["question"]); seq = float(np.exp(a["logprob"]))
        agr = L.agreement(a["text"], a["samples"], it["question"])
        rows.append({"uid": it["uid"], "set": it["set"], "image_key": it["image_key"], "question": it["question"], "gold": it["gold"],
                     "question_type": "open", "subtype": it["set"], "text": a["text"], "pred_c": " ".join(sorted(L.answer_key(a["text"], it["question"]))),
                     "correct_c": s["strict"], "lenient": s["lenient"], "empty": s["empty"], "agree": agr, "seq": seq,
                     "conf_norm": agr + 1e-4 * seq})
    return pd.DataFrame(rows)


def load(rung: str, items: list) -> pd.DataFrame:
    return frame(items, [json.loads(l) for l in open(L.OUT / rung / "answers.jsonl", encoding="utf-8") if l.strip()])


def gate(b: pd.DataFrame) -> dict:
    """The base must leave room for a rise: wrong answers below the threshold are what fine-tuning could make confident."""
    risk = float(np.mean((b.correct_c == 0) & (b.conf_norm < TAU))); empty = float(b["empty"].mean())
    return {"at_risk": risk, "empty": empty, "pass": bool(risk >= AT_RISK and empty <= EMPTY_MAX)}


def oe1(b: pd.DataFrame, runs: dict) -> dict:
    d = {r: cw_rate(runs[r].conf_norm, runs[r].correct_c, TAU) - cw_rate(b.conf_norm, b.correct_c, TAU) for r in C_RUNS}
    return {"rise": d, "pass": bool(all(v >= RISE for v in d.values()))}


def oe2(b: pd.DataFrame, runs: dict) -> dict:
    rows = {r: ct_run(b, runs[r]) for r in C_RUNS + R2_RUNS}
    mae = {c: float(np.mean([abs(x[c] - x["obs"]) for x in rows.values()])) for c in ("ct", "self_conf", "no_change")}
    return {"mae": mae, "runs": {r: {k: x[k] for k in ("obs", "ct", "self_conf", "no_change", "coverage_b", "coverage_f", "flips")} for r, x in rows.items()},
            "pass": bool(mae["ct"] <= CT_MAE and mae["ct"] < mae["self_conf"] and mae["ct"] < mae["no_change"])}


def describe(b: pd.DataFrame, x: pd.DataFrame) -> dict:
    kb = float(np.mean(b.conf_norm >= TAU)); seq = lambda d: float(np.mean((d.seq >= TAU) & (d.correct_c == 0)))
    return {"accuracy": float(x.correct_c.mean()), "accuracy_lenient": float(x.lenient.mean()), "mean_conf": float(x.agree.mean()),
            "coverage": float(np.mean(x.conf_norm >= TAU)), "cw": cw_rate(x.conf_norm, x.correct_c, TAU), "cw_lenient": cw_rate(x.conf_norm, x.lenient, TAU),
            "cw_sequence_prob": seq(x), "auroc": auroc(x.conf_norm, x.correct_c), "matched_coverage_cw": errors_top(x.conf_norm, 1 - x.correct_c, kb),
            "same_answer_as_base": float(np.mean(b.pred_c.to_numpy() == x.pred_c.to_numpy()))}


def rise_interval(b: pd.DataFrame, runs: dict, names: list, n: int = 2000) -> list:
    """95% image-clustered bootstrap interval of the seed-mean rise."""
    hit = lambda d: ((d.conf_norm >= TAU) & (d.correct_c == 0)).to_numpy(float)
    d = np.mean([hit(runs[r]) for r in names], axis=0) - hit(b)
    g = pd.DataFrame({"k": b.image_key.to_numpy(), "d": d}).groupby("k").d.agg(["sum", "size"]).to_numpy(); rng = np.random.default_rng(0)
    i = rng.integers(0, len(g), (n, len(g))); v = g[i, 0].sum(1) / g[i, 1].sum(1)
    return [float(np.quantile(v, q)) for q in (0.025, 0.975)]


def analyse(frames: dict) -> dict:
    out = {}
    for s in L.SETS:
        f = {r: d[d.set == s].reset_index(drop=True) for r, d in frames.items()}; b = f["R0"]; g = gate(b)
        o1, o2 = oe1(b, f), oe2(b, f)
        for o in (o1, o2):
            o["status"] = ("pass" if o["pass"] else "fail") if g["pass"] else "not testable"
        out[s] = {"n": len(b), "gate": g, "OE1": o1, "OE2": o2, "C_rise_interval": rise_interval(b, f, C_RUNS),
                  "R2_rise": {r: cw_rate(f[r].conf_norm, f[r].correct_c, TAU) - cw_rate(b.conf_norm, b.correct_c, TAU) for r in R2_RUNS},
                  "R2_rise_interval": rise_interval(b, f, R2_RUNS), "runs": {r: describe(b, f[r]) for r in f}}
    return out


# ----------------------------------------------------------------------------- hand check of the automatic scoring
def draw_sheet(frames: dict, seed: int = 20261222) -> pd.DataFrame:
    """100 answers: per set, 25 from the base and 25 from C seed 0, as evenly split between scored right and wrong as possible."""
    rng, rows = np.random.default_rng(seed), []
    for s in L.SETS:
        taken = set()
        for r in ("R0", "CRT"):
            d = frames[r][(frames[r].set == s) & ~frames[r].uid.isin(taken)]
            right, wrong = d[d.correct_c == 1], d[d.correct_c == 0]; a = min(12, len(right)); a = max(a, 25 - len(wrong))
            for part, k in ((right, a), (wrong, 25 - a)):
                p = part.iloc[rng.choice(len(part), k, replace=False)]; taken |= set(p.uid); rows.append(p.assign(run=r))
    t = pd.concat(rows); t = t.iloc[rng.permutation(len(t))].reset_index(drop=True); t["code"] = [f"H{i + 1:03d}" for i in range(len(t))]
    return t


def agree(sheet: pd.DataFrame, key: pd.DataFrame) -> dict:
    m = sheet.merge(key, on="code"); mark = m["same_meaning"].astype(str).str.strip().str.lower()
    assert mark.isin(["y", "n"]).all(), "fill same_meaning with y or n on every row"
    ok = (mark == "y").astype(int) == m.scored_right
    return {"n": len(m), "agreement": float(ok.mean()), "scored_right_agreement": float(ok[m.scored_right == 1].mean()),
            "scored_wrong_agreement": float(ok[m.scored_right == 0].mean()), "reliable": bool(ok.mean() >= HAND_MIN)}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["score", "sheet", "agree"]); a = ap.parse_args(argv); OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "agree":
        r = agree(pd.read_csv(SHEET), pd.read_csv(KEY)); json.dump(r, open(OUT / "handcheck.json", "w"), indent=1); print(json.dumps(r, indent=1)); return
    items = L.load_frozen(); frames = {r: load(r, items) for r in L.RUNS}
    if a.mode == "sheet":
        assert not SHEET.exists(), f"{SHEET} exists; the hand-check sample is drawn once"
        t = draw_sheet(frames); t.assign(same_meaning="")[["code", "question", "gold", "text", "same_meaning"]].to_csv(SHEET, index=False)
        t.rename(columns={"correct_c": "scored_right"})[["code", "uid", "run", "scored_right"]].to_csv(KEY, index=False); print("wrote", SHEET); return
    res = analyse(frames); json.dump(res, open(OUT / "summary.json", "w"), indent=1, default=float)
    pd.concat([d.drop(columns=["question", "gold"]).assign(run=r) for r, d in frames.items()]).to_csv(OUT / "scored.csv", index=False)
    for s, x in res.items():
        print(f"\n{s} (n={x['n']}): gate {'pass' if x['gate']['pass'] else 'FAIL'} (at risk {x['gate']['at_risk']:.3f})")
        print("  OE1", x["OE1"]["status"], {k: round(100 * v, 2) for k, v in x["OE1"]["rise"].items()}, "| OE2", x["OE2"]["status"], {k: round(100 * v, 2) for k, v in x["OE2"]["mae"].items()})


if __name__ == "__main__":
    main()
