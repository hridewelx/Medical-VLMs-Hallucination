"""MedVH aggregation and the pre-registered H3 tests (PREREG_R3_R4.md, addendum 2026-11-14). CPU only.

Reads the per-item results that eval_medvh.py wrote next to the items (never in the repo) and writes AGGREGATE
tables only into ladder/outputs/medvh/ (no question text, no answer letters):
  medvh_runs.csv    run x category x tau: accuracy, chance, ECE, cw@tau, rise over R0, transplant decomposition
  medvh_arms.csv    arm x category x tau: seed means and seed t-intervals
  medvh_tasks.csv   rung x task: accuracy, chance, mean confidence, cw@0.8, mean valid-letter mass (descriptive)
  medvh_h3.json     the H3a / H3b results and the Holm step

Definitions (all fixed by the addendum):
  items      non-baseline only; visual = wrongful_image + presence, knowledge = nota + cli
  cw@tau     mean(correct_c == 0 and conf_norm >= tau); tau = 0.8 is the endpoint, 0.7 and 0.9 are sensitivity
  rise       cw@0.8(run) - cw@0.8(R0), per category
  inflation  the confidence-transplant decomposition of ladder/transplant_decomp.py computed inside the category
             with R0 as base: total = conf_inflation + acc_loss, share = conf_inflation / total
             (NOT a difference of mean confidences on wrong answers)
  H3a        Spearman rho across the 24 adapter runs between the battery's change in ECE vs R0 (transplant_runs.csv)
             and the MedVH rise, per category; supported only if rho(knowledge) - rho(visual) > 0 with a
             run-resampled bootstrap 95% interval excluding zero
  H3b        (RADC500 - RADB500) in rise, per category, paired by seed, seed t-interval (df = 2); supported only if
             the visual interval excludes zero and the knowledge interval does not
  Holm       NOT specified as p-values in the addendum. Implemented as: p(H3a) = two-sided bootstrap p of the
             difference of correlations; p(H3b) = two-sided paired t-test p of the VISUAL difference (the necessary
             condition of the claim). A claim counts as supported only if its interval rule holds AND its
             Holm-adjusted p < 0.05. Commit a dated clarification of this choice before running.

  py medvh_table.py --items-dir E:\\medical-vlm-hallucination\\data\\medvh_items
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
from transplant_decomp import arm_of, ci, decompose, image_stats, seed_interval  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TAUS = [0.7, 0.8, 0.9]
CATS = {"visual": {"wrongful_image", "presence"}, "knowledge": {"nota", "cli"}}
RUNMAP = {"R2RT": "R2", "R2s1RT": "R2s1", "R2s2RT": "R2s2", "CRT": "C", "C1RT": "C1", "C2RT": "C2"}
ADAPTERS = ["R2RT", "R2s1RT", "R2s2RT", "CRT", "C1RT", "C2RT", "R3", "R3s1", "R3s2", "R4", "R4s1", "R4s2",
            "RADB500", "RADB500s1", "RADB500s2", "RADC500", "RADC500s1", "RADC500s2",
            "LRA500", "LRA500s1", "LRA500s2", "LRB500", "LRB500s1", "LRB500s2"]


# ---------------------------------------------------------------- pure helpers
def canonical(rung):
    return RUNMAP.get(rung, rung)


def seed_of(name):
    m = re.search(r"s([1-4])$", name) or re.fullmatch(r"C([1-4])", name)
    return int(m.group(1)) if m else 0


def rank_avg(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    sa, i = a[order], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rank_avg(x), rank_avg(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def p_t_df2(t):
    """Two-sided p-value of a t statistic with 2 degrees of freedom (closed form)."""
    return float(1.0 - abs(t) / np.sqrt(2.0 + t * t))


def holm(ps):
    """Holm step-down adjusted p-values, returned in the input order."""
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return [float(x) for x in adj]


# ---------------------------------------------------------------- data
def read_preds(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["uid"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items-dir", required=True)
    ap.add_argument("--runs-csv", default=str(REPO / "ladder/outputs/ladder/qwen25vl_3b/transplant_runs.csv"))
    ap.add_argument("--out-dir", default=str(REPO / "ladder/outputs/medvh"))
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--boot-reps", type=int, default=2000)
    ap.add_argument("--min-total", type=float, default=0.005)
    a = ap.parse_args()
    idir, out = Path(a.items_dir), Path(a.out_dir)
    res = idir / "results"

    items = json.load(open(idir / "medvh_items.json", encoding="utf-8"))
    img_of = {i["uid"]: i["image_key"] for i in items}
    base = read_preds(res / "R0" / "predictions.csv")
    uids = sorted(base)
    assert len(uids) == len(items), "R0 and the items file disagree on the item count"
    meta = [base[u] for u in uids]
    task = np.array([m["task"] for m in meta]); baseline = np.array([int(m["baseline"]) for m in meta]).astype(bool)
    n_opt = np.array([int(m["n_options"]) for m in meta]); img = np.array([img_of[u] for u in uids])
    mask = {c: np.isin(task, sorted(ts)) & ~baseline for c, ts in CATS.items()}
    for c, m in mask.items():
        print(f"{c}: {int(m.sum())} non-baseline items, {len(set(img[m]))} images")

    def arrays(rung):
        p = read_preds(res / rung / "predictions.csv")
        assert set(p) == set(uids), f"{rung}: item set differs from R0"
        return (np.array([float(p[u]["conf_norm"]) for u in uids]), np.array([int(p[u]["correct_c"]) for u in uids]),
                np.array([float(p[u]["valid_mass"]) for u in uids]))

    R = {"R0": arrays("R0")}
    for r in ADAPTERS:
        R[r] = arrays(r)

    # per-category image clusters and one shared bootstrap weight matrix per category (same images for R0 and run)
    cl = {}
    for c, m in mask.items():
        keys = sorted(set(img[m])); kid = {k: i for i, k in enumerate(keys)}
        idx = np.array([kid[k] for k in img[m]])
        W = np.random.default_rng(0).multinomial(len(keys), np.full(len(keys), 1.0 / len(keys)), size=a.reps)
        cl[c] = (idx, len(keys), W)

    # battery change in ECE per run (for H3a)
    d_ece = {}
    for r in csv.DictReader(open(a.runs_csv)):
        if float(r["tau"]) == 0.8:
            d_ece[r["run"]] = float(r["d_ece"])

    rows = []
    for rung in ADAPTERS:
        name = canonical(rung)
        for c, m in mask.items():
            idx, n_img, W = cl[c]
            conf0, corr0, _ = R["R0"]; conf1, corr1, vm1 = R[rung]
            S0 = image_stats(idx, corr0[m], conf0[m], TAUS, n_img); S1 = image_stats(idx, corr1[m], conf1[m], TAUS, n_img)
            B0, B1 = W @ S0, W @ S1
            for k, tau in enumerate(TAUS):
                pt = {x: float(v) for x, v in decompose(S0.sum(0), S1.sum(0), k).items()}
                bs = decompose(B0, B1, k)
                tlo, thi = ci(bs["total"])
                ok = abs(pt["total"]) >= a.min_total
                resolved = ok and (tlo > 0 or thi < 0)
                flo, fhi = ci(bs["frac"]) if resolved else (float("nan"), float("nan"))
                rows.append(dict(rung=rung, run=name, arm=arm_of(name), seed=seed_of(name), category=c, tau=tau,
                                 n_items=int(m.sum()), acc=float(corr1[m].mean()), acc_r0=float(corr0[m].mean()),
                                 chance=float(np.mean(1.0 / n_opt[m])), ece=ece(conf1[m], corr1[m]), ece_r0=ece(conf0[m], corr0[m]),
                                 mean_conf=float(conf1[m].mean()), mean_valid_mass=float(vm1[m].mean()),
                                 cw=pt["h1"], cw_r0=pt["h0"], rise=pt["total"], rise_lo=tlo, rise_hi=thi,
                                 infl=pt["infl"], acc_loss=pt["acc_loss"], frac=pt["frac"] if ok else float("nan"),
                                 frac_lo=flo, frac_hi=fhi, battery_d_ece=d_ece.get(name, float("nan"))))
    out.mkdir(parents=True, exist_ok=True)

    def write(path, recs):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
        print("wrote", path)

    write(out / "medvh_runs.csv", rows)

    arms = []
    for arm in sorted({r["arm"] for r in rows}):
        for c in CATS:
            for tau in TAUS:
                rs = [r for r in rows if r["arm"] == arm and r["category"] == c and r["tau"] == tau]
                rise, infl, accl = (np.array([r[x] for r in rs]) for x in ("rise", "infl", "acc_loss"))
                lo, hi = seed_interval(rise)
                arms.append(dict(arm=arm, category=c, tau=tau, n_seeds=len(rs), rise=rise.mean(), rise_seed_lo=lo, rise_seed_hi=hi,
                                 infl=infl.mean(), acc_loss=accl.mean(),
                                 frac=float(infl.mean() / rise.mean()) if abs(rise.mean()) >= a.min_total else float("nan"),
                                 acc=float(np.mean([r["acc"] for r in rs])), chance=float(np.mean([r["chance"] for r in rs])),
                                 mean_valid_mass=float(np.mean([r["mean_valid_mass"] for r in rs]))))
    write(out / "medvh_arms.csv", arms)

    tasks = []
    for rung in ["R0"] + ADAPTERS:
        conf, corr, vm = R[rung]
        for t in sorted(set(task)):
            for b in (False, True):
                m = (task == t) & (baseline == b)
                if m.any():
                    tasks.append(dict(rung=rung, task=t, baseline=int(b), n=int(m.sum()), acc=float(corr[m].mean()),
                                      chance=float(np.mean(1.0 / n_opt[m])), mean_conf=float(conf[m].mean()),
                                      cw08=float(np.mean((corr[m] == 0) & (conf[m] >= 0.8))), mean_valid_mass=float(vm[m].mean())))
    write(out / "medvh_tasks.csv", tasks)

    # ---------------- H3a
    rise08 = {c: {r["rung"]: r["rise"] for r in rows if r["category"] == c and r["tau"] == 0.8} for c in CATS}
    xs = np.array([d_ece[canonical(r)] for r in ADAPTERS])
    ys = {c: np.array([rise08[c][r] for r in ADAPTERS]) for c in CATS}
    rho = {c: spearman(xs, ys[c]) for c in CATS}
    diff = rho["knowledge"] - rho["visual"]
    rng = np.random.default_rng(1); boots = []
    for _ in range(a.boot_reps):
        ix = rng.integers(0, len(xs), len(xs))
        d = spearman(xs[ix], ys["knowledge"][ix]) - spearman(xs[ix], ys["visual"][ix])
        if np.isfinite(d):
            boots.append(d)
    boots = np.array(boots)
    h3a_lo, h3a_hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    p_a = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()) + 1.0 / (len(boots) + 1)))
    h3a_rule = bool(diff > 0 and h3a_lo > 0)

    # ---------------- H3b
    d_b = {c: [] for c in CATS}
    for s in (0, 1, 2):
        suf = "" if s == 0 else f"s{s}"
        for c in CATS:
            d_b[c].append(rise08[c]["RADC500" + suf] - rise08[c]["RADB500" + suf])
    b_stats = {}
    for c in CATS:
        v = np.array(d_b[c]); lo, hi = seed_interval(v)
        t = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if v.std(ddof=1) > 0 else float("inf")
        b_stats[c] = dict(per_seed=[float(x) for x in v], mean=float(v.mean()), lo=lo, hi=hi, p=p_t_df2(t))
    excl = lambda s: s["lo"] > 0 or s["hi"] < 0  # noqa: E731
    h3b_rule = bool(excl(b_stats["visual"]) and not excl(b_stats["knowledge"]))
    p_b = b_stats["visual"]["p"]

    adj_a, adj_b = holm([p_a, p_b])
    result = dict(
        H3a=dict(rho_visual=rho["visual"], rho_knowledge=rho["knowledge"], diff=diff, boot_ci95=[h3a_lo, h3a_hi], p=p_a,
                 p_holm=adj_a, n_runs=len(xs), interval_rule_met=h3a_rule, supported=bool(h3a_rule and adj_a < 0.05)),
        H3b=dict(by_category=b_stats, p=p_b, p_holm=adj_b, interval_rule_met=h3b_rule, supported=bool(h3b_rule and adj_b < 0.05)),
        note="Holm implementation (p-values for interval rules) is an implementation choice recorded in the clarification addendum")
    json.dump(result, open(out / "medvh_h3.json", "w"), indent=1)
    print("wrote", out / "medvh_h3.json")

    print("\n=== descriptive: R0 per category (tau 0.8) ===")
    for c in CATS:
        r0 = next(r for r in rows if r["category"] == c and r["tau"] == 0.8)
        print(f"{c:9s} n={r0['n_items']}  acc {r0['acc_r0']:.3f}  chance {r0['chance']:.3f}  cw {r0['cw_r0']:.3f}  ece {r0['ece_r0']:.3f}  "
              f"valid mass {np.mean(R['R0'][2][mask[c]]):.3f}")
    print("\n=== H3a: Spearman(battery d_ECE, MedVH rise) over %d runs ===" % len(xs))
    print(f"rho visual {rho['visual']:+.3f}   rho knowledge {rho['knowledge']:+.3f}   diff (k - v) {diff:+.3f}   "
          f"boot 95% [{h3a_lo:+.3f}, {h3a_hi:+.3f}]")
    print(f"interval rule: {'MET' if h3a_rule else 'not met'}   p {p_a:.3f}  Holm-adjusted {adj_a:.3f}   -> "
          f"{'SUPPORTED' if result['H3a']['supported'] else 'NOT SUPPORTED'}")
    print("\n=== H3b: (RADC500 - RADB500) in rise, paired by seed ===")
    for c in CATS:
        s = b_stats[c]
        print(f"{c:9s} per seed {['%+.4f' % x for x in s['per_seed']]}  mean {s['mean']:+.4f}  seed t-interval [{s['lo']:+.4f}, {s['hi']:+.4f}]  "
              f"excludes zero: {excl(s)}")
    print(f"interval rule: {'MET' if h3b_rule else 'not met'}   p(visual) {p_b:.3f}  Holm-adjusted {adj_b:.3f}   -> "
          f"{'SUPPORTED' if result['H3b']['supported'] else 'NOT SUPPORTED'}")
    print("\n=== inflation share by arm, tau 0.8 (seed means; share n/a if |rise| < %.3f) ===" % a.min_total)
    print("arm        category    rise     infl    acc_loss  share")
    for r in arms:
        if r["tau"] == 0.8:
            sh = "n/a" if np.isnan(r["frac"]) else "%.2f" % r["frac"]
            print(f"{r['arm']:10s} {r['category']:9s} {r['rise']:+.4f} {r['infl']:+.4f} {r['acc_loss']:+.4f}   {sh}")


if __name__ == "__main__":
    main()
