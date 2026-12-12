"""Confidence-transplant decomposition (proposal section 6.5, the primary endpoint). CPU only.

Hallucination here is the repo's own joint rate, cw@tau = mean(wrong & conf_norm >= tau), on the
constrained instrument (conf_norm / correct_c). For a fine-tuned run FT against the base R0 on the
same battery items:

    n   items                         w0, w1   number wrong (R0, FT)
    c0, c1  number wrong AND conf >= tau
    q0 = c0/w0, q1 = c1/w1            P(confident | wrong)

    observed   H1 = c1/n              base   H0 = c0/n
    transplant H_cf = (w1/n) * q0     FT's errors, R0's confidence behaviour on errors

    conf_inflation = H1 - H_cf  = (w1/n) (q1 - q0)     what disappears under the transplant
    acc_loss       = H_cf - H0  = q0 (w1 - w0) / n     what remains: more errors at R0's confidence
    total          = H1 - H0 = conf_inflation + acc_loss          (exact identity)
    fraction       = conf_inflation / total             (the proposal's "mediation fraction")

The split is order-dependent by an interaction term ((w1-w0)/n)*(q1-q0); `frac_alt` uses the other
ordering so the size of that ambiguity is visible. Image-cluster bootstrap (same resampled images
for R0 and FT), seed t-intervals per arm. H1's prediction and kill criteria from Table 2 are
evaluated at the end and printed; nothing is tuned.

    py transplant_decomp.py
    py transplant_decomp.py --taus 0.7 0.8 0.9 --ladder-arms R1 R2 R3 R4
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_primary import ece  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}   # two-sided 95%, df = n - 1


# ---------------------------------------------------------------- pure functions
def image_stats(img_idx, correct, conf, taus, n_img):
    """Per-image counts: [items, wrong, wrong & conf >= tau_1, ...]. Shape (n_img, 2 + len(taus))."""
    img_idx = np.asarray(img_idx)
    wrong = (np.asarray(correct) == 0)
    conf = np.asarray(conf, dtype=float)
    cols = [np.ones(len(img_idx)), wrong.astype(float)] + [(wrong & (conf >= t)).astype(float) for t in taus]
    return np.stack([np.bincount(img_idx, weights=c, minlength=n_img) for c in cols], axis=1)


def decompose(t0, t1, k):
    """t0, t1: totals [items, wrong, wrong&conf>=tau...] (any leading shape). k: index of tau. Returns dict of arrays."""
    t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
    n = t1[..., 0]
    w0, w1 = t0[..., 1], t1[..., 1]
    c0, c1 = t0[..., 2 + k], t1[..., 2 + k]
    with np.errstate(divide="ignore", invalid="ignore"):
        q0, q1 = c0 / w0, c1 / w1
        h0, h1 = c0 / n, c1 / n
        h_cf = (w1 / n) * q0
        infl = h1 - h_cf
        acc = h_cf - h0
        total = h1 - h0
        infl_alt = (w0 / n) * (q1 - q0)          # reverse ordering: confidence first at R0's error count
        frac = np.where(np.abs(total) > 0, infl / total, np.nan)
        frac_alt = np.where(np.abs(total) > 0, infl_alt / total, np.nan)
    return dict(acc0=1 - w0 / n, acc1=1 - w1 / n, h0=h0, h1=h1, h_cf=h_cf, total=total, infl=infl, acc_loss=acc,
                interaction=((w1 - w0) / n) * (q1 - q0), frac=frac, frac_alt=frac_alt)


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi))) if x.size else (float("nan"), float("nan"))


def seed_interval(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n < 2:
        return float("nan"), float("nan")
    half = T975.get(n - 1, 1.96) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean() - half), float(v.mean() + half)


# The arms this table covers, seeds 0-2 (the committed transplant_runs.csv / transplant_arms.csv). Run folders are found by
# glob, so without this list later folders join the table by accident: C3/C4 (seeds 3-4 of C, 30 Nov) parse as an arm "C3",
# and the Step T arms (EP1, DISTL4, M1, ...) parse as arms too. Adding an arm here is a deliberate change to the table.
TABLE_ARMS = {"R1", "R2", "R3", "R4", "C", "S500", "S1000", "RADB500", "RADC500", "LRA500", "LRB500",
              "DIST500", "DIST2000", "MIX500", "PATH500"}


def arm_of(rung):
    """R1/R1s1/R1s2 -> R1; C/C1/C2 -> C; S500s2 -> S500. Anything else (R2RT, SMOKE...) -> None."""
    if re.fullmatch(r"C[12]?", rung):
        return "C"
    m = re.fullmatch(r"([A-Z]+\d+)(s[12])?", rung)
    return m.group(1) if m else None


# ---------------------------------------------------------------- I/O
def load_preds(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {"uid": [r["uid"] for r in rows], "img": [r["image_key"] for r in rows]}
    for col in ("conf_norm", "correct_c"):
        vals = [float(r[col]) if r[col] != "" else float("nan") for r in rows]
        assert not np.isnan(vals).any(), f"{path}: NaN in {col}"
        out[col] = np.array(vals)
    out["correct_c"] = out["correct_c"].astype(int)
    return out


def aligned(run, r0):
    pos = {u: i for i, u in enumerate(run["uid"])}
    assert set(pos) == set(r0["uid"]), "item set differs from R0 (partial run or different battery)"
    order = [pos[u] for u in r0["uid"]]
    return run["conf_norm"][order], run["correct_c"][order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b"))
    ap.add_argument("--r0", default=str(REPO / "e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv"))
    ap.add_argument("--taus", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    ap.add_argument("--primary-tau", type=float, default=0.8)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--min-total", type=float, default=0.005, help="below this |H1-H0| the fraction is reported as n/a")
    ap.add_argument("--ladder-arms", nargs="+", default=["R1", "R2", "R3", "R4"], help="arms, in order of training size, for the H1 checks")
    ap.add_argument("--runs", nargs="*", help="restrict to these run names")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    assert a.primary_tau in a.taus
    kp = a.taus.index(a.primary_tau)
    out_dir = Path(a.out_dir or a.model_dir)

    r0 = load_preds(a.r0)
    imgs = sorted(set(r0["img"])); img_id = {k: i for i, k in enumerate(imgs)}
    idx = np.array([img_id[k] for k in r0["img"]]); n_img = len(imgs)
    S0 = image_stats(idx, r0["correct_c"], r0["conf_norm"], a.taus, n_img)
    rng = np.random.default_rng(0)
    W = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=a.reps)      # same image resample for R0 and FT
    B0 = W @ S0
    ece0 = ece(r0["conf_norm"], r0["correct_c"])

    runs = []
    for p in sorted(Path(a.model_dir).glob("*/eval/predictions.csv")):
        name = p.parent.parent.name
        info = p.parent / "run_info.json"
        if info.exists() and json.load(open(info)).get("partial"):
            continue
        if arm_of(name) not in TABLE_ARMS or (a.runs and name not in a.runs):
            continue
        runs.append((name, p))
    assert runs, f"no runs found under {a.model_dir}"

    rows = []
    for name, p in runs:
        conf, corr = aligned(load_preds(p), r0)
        S1 = image_stats(idx, corr, conf, a.taus, n_img)
        T1, B1 = S1.sum(0), W @ S1
        e1 = ece(conf, corr)
        for k, tau in enumerate(a.taus):
            pt = {key: float(v) for key, v in decompose(S0.sum(0), T1, k).items()}
            bs = decompose(B0, B1, k)
            tot_lo, tot_hi = ci(bs["total"])
            resolved = (tot_lo > 0 or tot_hi < 0) and abs(pt["total"]) >= a.min_total
            frac = pt["frac"] if abs(pt["total"]) >= a.min_total else float("nan")
            flo, fhi = ci(bs["frac"]) if resolved else (float("nan"), float("nan"))
            row = dict(run=name, arm=arm_of(name), tau=tau, n_items=int(T1[0]), acc0=pt["acc0"], acc1=pt["acc1"],
                       ece0=ece0, ece1=e1, d_ece=e1 - ece0, h0=pt["h0"], h1=pt["h1"], h_cf=pt["h_cf"], total=pt["total"],
                       total_lo=tot_lo, total_hi=tot_hi, infl=pt["infl"], acc_loss=pt["acc_loss"], interaction=pt["interaction"],
                       frac=frac, frac_alt=pt["frac_alt"] if abs(pt["total"]) >= a.min_total else float("nan"),
                       frac_lo=flo, frac_hi=fhi)
            for key in ("infl", "acc_loss"):
                row[key + "_lo"], row[key + "_hi"] = ci(bs[key])
            rows.append(row)

    def write(path, recs):
        keys = list(recs[0]); path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(recs)
        print("wrote", path)

    write(out_dir / "transplant_runs.csv", rows)

    arms = []
    for arm in sorted({r["arm"] for r in rows}):
        for tau in a.taus:
            rs = [r for r in rows if r["arm"] == arm and r["tau"] == tau]
            tot, infl, acc, de = (np.array([r[k] for r in rs]) for k in ("total", "infl", "acc_loss", "d_ece"))
            frac = float(infl.mean() / tot.mean()) if abs(tot.mean()) >= a.min_total else float("nan")
            arms.append(dict(arm=arm, tau=tau, n_seeds=len(rs), total=tot.mean(), total_seed_lo=seed_interval(tot)[0],
                             total_seed_hi=seed_interval(tot)[1], infl=infl.mean(), infl_seed_lo=seed_interval(infl)[0],
                             infl_seed_hi=seed_interval(infl)[1], acc_loss=acc.mean(), frac=frac, d_ece=de.mean(),
                             d_ece_seed_lo=seed_interval(de)[0], d_ece_seed_hi=seed_interval(de)[1]))
    write(out_dir / "transplant_arms.csv", arms)

    # ---- H1 (proposal Table 2), evaluated, not tuned
    print(f"\n=== H1 check at tau={a.primary_tau} (arm means over seeds; hallucination = cw@tau) ===")
    pr = {r["arm"]: r for r in arms if r["tau"] == a.primary_tau}
    print(f"{'arm':8s} seeds  d_ECE   total   infl   acc_loss  fraction")
    for arm, r in pr.items():
        frac_txt = "n/a" if np.isnan(r["frac"]) else "%.2f" % r["frac"]
        print(f"{arm:8s} {r['n_seeds']:>3d}   {r['d_ece']:+.3f}  {r['total']:+.4f} {r['infl']:+.4f} {r['acc_loss']:+.4f}   {frac_txt}")
    lad = [x for x in a.ladder_arms if x in pr]
    if len(lad) >= 2:
        ece_by_arm = [pr[x]["d_ece"] for x in lad]
        mono = all(b >= a_ for a_, b in zip(ece_by_arm, ece_by_arm[1:]))
        med = float(np.median(ece_by_arm)); rising = all(pr[x]["total"] > 0 for x in lad)
        print(f"\nladder arms present: {lad}")
        print(f"prediction  'ECE rises monotonically with scale': {'holds' if mono else 'FAILS'}")
        print(f"kill (a)    median d_ECE {med:+.3f} < 0.02 while hallucination rises: {'TRIGGERED' if med < 0.02 and rising else 'not triggered'}")
        fr_txt = ", ".join("%s=%.2f" % (x, pr[x]["frac"]) for x in lad if not np.isnan(pr[x]["frac"]))
        print("prediction  'fraction >= 0.5':  " + fr_txt)
        fracs = [pr[x]["frac"] for x in lad if not np.isnan(pr[x]["frac"])]
        med_infl = float(np.median([pr[x]["infl"] for x in lad]))
        med_frac = float(np.median(fracs)) if fracs else float("nan")
        hit = med_infl < 0.01 or (not np.isnan(med_frac) and med_frac < 0.2)
        print(f"kill (b)    median inflation {med_infl:+.4f} < 0.01 or median fraction {med_frac:.2f} < 0.2: "
              f"{'TRIGGERED' if hit else 'not triggered'}   (read across the ladder arms, like (a); confirm this reading at the gate)")
    else:
        print("\nfewer than two ladder arms present; scale checks wait for R3/R4")


if __name__ == "__main__":
    main()
