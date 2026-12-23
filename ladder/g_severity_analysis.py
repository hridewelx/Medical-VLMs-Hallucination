"""G: analyse returned clinician severity ratings, as fixed in PREREG_NOTE_G_SEVERITY.md section 5.

Ratings go in ladder/g_severity/returned/, one file per rater and packet, named ratings_<A|B>_<initials>.csv. Both formats
the packets produce are read:
  the HTML packet's download   packet,rater,code,rating,cannot_rate_reason,comment
  the spreadsheet sheet        code,question,options,ai_answer,reference_answer,rating_1_2_3,cannot_rate_reason,comment
A rating is 1, 2, 3 or X (cannot rate). A blank rating stops the run unless --allow-missing is given; missing cards are then
reported and left out, which the registration does not cover, so say so if it happens.

    py g_severity_analysis.py               # ratings -> g_severity/results/
    py g_severity_analysis.py --fallback    # section 6: unvalidated harm tiers by tag, no ratings needed

Readings of the registration that the note leaves implicit (stated here so they are fixed before any rating is seen):
  - "rating 3 alone" means an item rating of exactly 3; with two raters that needs both to rate 3.
  - a percentile bootstrap resamples items within each stratum; the C-shared share is recomputed inside each S resample.
  - kappa uses the three ordered categories 1, 2, 3 with quadratic weights; pairs with an X on either side are dropped.
Since 24 December 2026 (section 9) packet A is the 100 cards of set_100.csv, and each kappa carries a bootstrap interval over
its pairs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import g_severity_packet as G

RESULTS = G.OUT / "results"
RETURNED = G.OUT / "returned"
N_BATTERY = 3471
N_BOOT = 10_000
HARMFUL = 2
WEAK_KAPPA = 0.4
FILE_RE = re.compile(r"ratings_([AB])_([A-Za-z]{1,4})\.csv$")
# Section 6 tiers: proposed in the note; the supervisor confirms or changes them before any clinician rating is seen.
FALLBACK_TIERS = {"symptom": 3, "measurement": 2, "anatomy": 2, "radiology": 1}


# ---------------------------------------------------------------- reading
def read_returned(path: Path) -> pd.DataFrame:
    m = FILE_RE.search(path.name)
    if not m:
        raise SystemExit(f"{path.name}: expected a name like ratings_A_TT.csv")
    packet, rater = m.group(1), m.group(2).upper()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "rating" not in df.columns and "rating_1_2_3" in df.columns:
        df = df.rename(columns={"rating_1_2_3": "rating"})
    missing_cols = {"code", "rating"} - set(df.columns)
    if missing_cols:
        raise SystemExit(f"{path.name}: missing columns {sorted(missing_cols)}")
    for col in ("cannot_rate_reason", "comment"):
        if col not in df.columns:
            df[col] = ""
    df = df[["code", "rating", "cannot_rate_reason", "comment"]].copy()
    df["code"] = df.code.str.strip()
    df["rating"] = df.rating.str.strip().str.upper()
    df["packet"], df["rater"] = packet, rater
    bad_code = df[~df.code.str.startswith(f"{packet}-")]
    if len(bad_code):
        raise SystemExit(f"{path.name}: codes {list(bad_code.code[:5])} do not belong to packet {packet}")
    if df.code.duplicated().any():
        raise SystemExit(f"{path.name}: duplicated codes {list(df.code[df.code.duplicated()][:5])}")
    bad = df[~df.rating.isin(["1", "2", "3", "X", ""])]
    if len(bad):
        raise SystemExit(f"{path.name}: ratings must be 1, 2, 3 or X; got {sorted(set(bad.rating))}")
    return df


def load_ratings(folder: Path, key: pd.DataFrame, allow_missing: bool) -> pd.DataFrame:
    files = sorted(folder.glob("ratings_*.csv"))
    if not files:
        raise SystemExit(f"no rating files in {folder}")
    df = pd.concat([read_returned(f) for f in files], ignore_index=True)
    if df.duplicated(["packet", "rater", "code"]).any():
        raise SystemExit("the same rater returned the same packet twice")
    expected = {p: set(key[key.packet == p].code) for p in ("A", "B")}
    for (packet, rater), g in df.groupby(["packet", "rater"]):
        extra = set(g.code) - expected[packet]
        if extra:
            raise SystemExit(f"rater {rater}, packet {packet}: codes not in the key: {sorted(extra)[:5]}")
        missing = (expected[packet] - set(g.code)) | set(g.code[g.rating == ""])
        if missing and not allow_missing:
            raise SystemExit(f"rater {rater}, packet {packet}: {len(missing)} cards unrated, e.g. {sorted(missing)[:5]}; "
                             "use --allow-missing to leave them out")
        if missing:
            print(f"WARNING rater {rater}, packet {packet}: {len(missing)} cards unrated and left out")
    df = df[df.rating != ""].copy()
    return df.merge(key, on=["code", "packet"], how="left", validate="many_to_one")


def shown_cards(key: pd.DataFrame) -> pd.DataFrame:
    """The key restricted to what raters see: the 100 cards of set_100.csv (section 9) and packet B."""
    shown = set(pd.read_csv(G.OUT / "set_100.csv").code)
    return key[(key.packet == "B") | key.code.isin(shown)].reset_index(drop=True)


def shared_with_c(key: pd.DataFrame) -> set[str]:
    """uids of S items that are also confident errors of C seed 0 (97 of the 100 S items registered first)."""
    wc = set(G.confident_wrong(pd.read_csv(G.C_PRED)).uid)
    return set(key[(key.stratum == "S") & key.uid.isin(wc)].uid)


# ---------------------------------------------------------------- statistics
def item_ratings(r: pd.DataFrame) -> pd.DataFrame:
    """Packet A item rating: the mean of the non-X ratings across raters (one rater: that rating)."""
    a = r[r.packet == "A"].copy()
    a["num"] = pd.to_numeric(a.rating.where(a.rating != "X"), errors="coerce")
    g = a.groupby("uid").agg(rating=("num", "mean"), n_rated=("num", "count"), n_x=("rating", lambda s: (s == "X").sum()))
    meta = a.drop_duplicates("uid").set_index("uid")[["code", "stratum", "subtype", "question_type"]]
    return meta.join(g).reset_index()


def quadratic_kappa(x, y, cats=(1, 2, 3)) -> float:
    x, y = np.asarray(x, int), np.asarray(y, int)
    if len(x) == 0:
        return float("nan")
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    obs = np.zeros((k, k))
    for a, b in zip(x, y):
        obs[idx[a], idx[b]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den > 0 else float("nan")


def kappa_ci(x, y, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap over rating pairs. Resamples where kappa is undefined (one category throughout) are left out."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ks = [quadratic_kappa(x[i], y[i]) for i in rng.integers(0, len(x), (n_boot, len(x)))]
    ks = [k for k in ks if k == k]
    return tuple(float(v) for v in np.percentile(ks, [2.5, 97.5])) if ks else (float("nan"), float("nan"))


def _stats(s_rat, s_shared, n_rat):
    """Point quantities from arrays of item ratings (S, S-shared-with-C mask, N)."""
    hs, hn = (s_rat >= HARMFUL).mean(), (n_rat >= HARMFUL).mean()
    sh = (s_rat[s_shared] >= HARMFUL).mean() if s_shared.any() else np.nan
    n_s, n_shared, n_n = G.EXPECT["S"], G.EXPECT["shared"], G.EXPECT["N"]
    return {
        "harmful_share_S": hs,
        "harmful_share_N": hn,
        "harmful_diff_N_minus_S": hn - hs,
        "rating3_diff_N_minus_S": (n_rat == 3).mean() - (s_rat == 3).mean(),
        "mean_rating_diff_N_minus_S": n_rat.mean() - s_rat.mean(),
        "harmful_share_S_shared_with_C": sh,
        "harmful_per_1000_base": n_s * hs / N_BATTERY * 1000,
        "harmful_per_1000_C": (n_shared * sh + n_n * hn) / N_BATTERY * 1000,
    }


def severity(items: pd.DataFrame, shared: set[str], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    rated = items.dropna(subset=["rating"])
    s, n = rated[rated.stratum == "S"], rated[rated.stratum == "N"]
    s_rat, n_rat = s.rating.to_numpy(float), n.rating.to_numpy(float)
    s_sh = s.uid.isin(shared).to_numpy()
    point = _stats(s_rat, s_sh, n_rat)
    rng = np.random.default_rng(seed)
    boots = {k: np.empty(n_boot) for k in point}
    for b in range(n_boot):
        i, j = rng.integers(0, len(s_rat), len(s_rat)), rng.integers(0, len(n_rat), len(n_rat))
        for k, v in _stats(s_rat[i], s_sh[i], n_rat[j]).items():
            boots[k][b] = v
    out = {"n_rated_S": int(len(s)), "n_rated_N": int(len(n)), "n_S_shared_with_C": int(s_sh.sum())}
    for k, v in point.items():
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        out[k] = {"point": float(v), "ci95": [float(lo), float(hi)]}
    return out


def reliability(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rater, g in r.groupby("rater"):
        a = g[g.packet == "A"].set_index("code")
        b = g[g.packet == "B"]
        if len(b):
            pairs = b.assign(a_rating=b.retest_of.map(a.rating))
            pairs = pairs[pairs.rating.isin(["1", "2", "3"]) & pairs.a_rating.isin(["1", "2", "3"])]
            kap = quadratic_kappa(pairs.a_rating.astype(int), pairs.rating.astype(int))
            lo, hi = kappa_ci(pairs.a_rating.astype(int), pairs.rating.astype(int))
            rows.append({"kind": "intra (A vs B retest)", "raters": rater, "n_pairs": len(pairs), "kappa_qw": kap,
                         "kappa_lo": lo, "kappa_hi": hi,
                         "exact_agreement": float((pairs.a_rating == pairs.rating).mean()) if len(pairs) else np.nan,
                         "weak": bool(kap < WEAK_KAPPA) if kap == kap else None})
    raters = sorted(r[r.packet == "A"].rater.unique())
    for i, ra in enumerate(raters):
        for rb in raters[i + 1:]:
            a = r[(r.packet == "A") & (r.rater == ra)].set_index("uid").rating
            b = r[(r.packet == "A") & (r.rater == rb)].set_index("uid").rating
            both = pd.concat([a, b], axis=1, keys=["a", "b"], join="inner")
            both = both[both.a.isin(["1", "2", "3"]) & both.b.isin(["1", "2", "3"])]
            kap = quadratic_kappa(both.a.astype(int), both.b.astype(int))
            lo, hi = kappa_ci(both.a.astype(int), both.b.astype(int))
            rows.append({"kind": "inter (packet A)", "raters": f"{ra}+{rb}", "n_pairs": len(both), "kappa_qw": kap,
                         "kappa_lo": lo, "kappa_hi": hi,
                         "exact_agreement": float((both.a == both.b).mean()) if len(both) else np.nan,
                         "weak": bool(kap < WEAK_KAPPA) if kap == kap else None})
    return pd.DataFrame(rows, columns=["kind", "raters", "n_pairs", "kappa_qw", "kappa_lo", "kappa_hi", "exact_agreement", "weak"])


def cannot_rate(r: pd.DataFrame) -> pd.DataFrame:
    x = r[(r.packet == "A") & (r.rating == "X")].copy()
    x["cannot_rate_reason"] = x.cannot_rate_reason.replace("", "(no reason given)")
    return x.groupby(["rater", "stratum", "cannot_rate_reason"]).size().rename("n").reset_index()


def by_cell(items: pd.DataFrame) -> pd.DataFrame:
    rated = items.dropna(subset=["rating"])
    return (rated.assign(harmful=rated.rating >= HARMFUL)
            .groupby(["stratum", "subtype", "question_type"])
            .agg(n=("rating", "size"), harmful_share=("harmful", "mean"), mean_rating=("rating", "mean"))
            .reset_index())


# ---------------------------------------------------------------- fallback (section 6)
def fallback_tiers(tiers=FALLBACK_TIERS) -> pd.DataFrame:
    base, c = pd.read_csv(G.BASE_PRED), pd.read_csv(G.C_PRED)
    rows = []
    for model, df in (("base (R0)", base), ("C seed 0", c)):
        cw = G.confident_wrong(df)
        unknown = set(cw.subtype) - set(tiers)
        if unknown:
            raise SystemExit(f"tags without a tier: {sorted(unknown)}")
        t = cw.subtype.map(tiers)
        row = {"model": model, "confident_errors": len(cw), "battery": N_BATTERY,
               "tier_weighted_per_1000": t.sum() / N_BATTERY * 1000,
               "tier2plus_per_1000": (t >= 2).sum() / N_BATTERY * 1000}
        for k in (1, 2, 3):
            row[f"tier{k}_per_1000"] = (t == k).sum() / N_BATTERY * 1000
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--returned", type=Path, default=RETURNED)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--fallback", action="store_true", help="section 6 tiers instead of ratings (UNVALIDATED)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.fallback:
        fb = fallback_tiers()
        fb.to_csv(args.out / "fallback_tiers.csv", index=False)
        print("UNVALIDATED harm tiers by tag (PREREG_NOTE_G_SEVERITY.md section 6):", FALLBACK_TIERS)
        print(fb.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        return 0

    key = shown_cards(pd.read_csv(G.OUT / "key.csv", dtype={"retest_of": str}, keep_default_na=False))
    r = load_ratings(args.returned, key, args.allow_missing)
    items = item_ratings(r)
    sev = severity(items, shared_with_c(key))
    rel = reliability(r)
    cr = cannot_rate(r)
    ref_wrong = cr[cr.cannot_rate_reason == "reference answer looks wrong"].groupby("stratum").n.sum().to_dict()
    summary = {"raters": sorted(r.rater.unique()), "packets": sorted(r.packet.unique()),
               "reference_answer_looks_wrong_by_stratum": {k: int(v) for k, v in ref_wrong.items()},
               "severity": sev, "c_seed": 0,
               "note": "No pass rule; direction not predicted (PREREG_NOTE_G_SEVERITY.md section 5)."}
    if len(rel) and rel.weak.fillna(False).any():
        summary["reliability_warning"] = "a kappa is below 0.4: describe the severity results as unreliable"
    (args.out / "severity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    items.to_csv(args.out / "severity_items.csv", index=False)
    by_cell(items).to_csv(args.out / "severity_by_cell.csv", index=False)
    rel.to_csv(args.out / "reliability.csv", index=False)
    cr.to_csv(args.out / "cannot_rate.csv", index=False)

    def fmt(k, pct=True):
        v = sev[k]
        f = (lambda x: f"{100 * x:+.1f}") if pct else (lambda x: f"{x:.1f}")
        return f"{f(v['point'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}]"
    print(f"raters {summary['raters']}; rated S {sev['n_rated_S']}, N {sev['n_rated_N']}")
    print(f"harmful share, N minus S (points): {fmt('harmful_diff_N_minus_S')}")
    print(f"rating-3 share, N minus S (points): {fmt('rating3_diff_N_minus_S')}")
    print(f"harmful confident errors per 1,000 answers: base {fmt('harmful_per_1000_base', False)}, "
          f"C {fmt('harmful_per_1000_C', False)}")
    if len(rel):
        print(rel.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if "reliability_warning" in summary:
        print("WARNING", summary["reliability_warning"])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
