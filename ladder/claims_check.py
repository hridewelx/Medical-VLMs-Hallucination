"""Drift guard for CLAIMS.md. CPU only, committed aggregate tables only, no network, no MedVH item data.

Every canonical number is recomputed from the tables named in its line and compared with the value written in EXPECTED.
Each check prints PASS or FAIL with the table and column it read. Exit code 1 on any FAIL, so the script fails when
  - a generator is re-run and a value moves (the table no longer matches EXPECTED), or
  - CLAIMS.md no longer contains the text it should (TEXT_CHECKS), i.e. the document drifted from the tables.
When a number legitimately changes, edit EXPECTED and CLAIMS.md in the same commit; that is the point.

  py claims_check.py
  py claims_check.py --no-text        # tables only
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transplant_decomp import seed_interval  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BATTERY = REPO / "ladder/outputs/ladder/qwen25vl_3b"
MEDVH = REPO / "ladder/outputs/medvh"
TOL = 5e-5          # tolerance for values stored to 4 decimals; looser entries state their own

# kind, args..., expected, tolerance
EXPECTED = [
    ("arm_cw_mean", "R2", 0.1045, TOL), ("arm_cw_mean", "R3", 0.0951, 1e-3), ("arm_cw_mean", "R4", 0.1081, 1e-3),
    ("arm_cw_mean", "S500", 0.0675, TOL), ("arm_cw_mean", "MIX500", 0.0882, TOL), ("arm_cw_mean", "PATH500", 0.1307, TOL),
    ("arm_cw_interval", "R2", (0.0943, 0.1146), 1e-4), ("arm_cw_interval", "R3", (0.0706, 0.1195), 1e-4),
    ("arm_cw_interval", "R4", (0.0597, 0.1564), 1e-4),
    ("contrast_raw", "PATH500", "S500", (0.0632, -0.0061, 0.1325, 0.059), 2e-4),
    ("contrast_raw", "DIST2000", "R3", (-0.0599, -0.0892, -0.0307, None), 2e-4),
    ("contrast_scaled", "DIST2000", "R3", (-0.0052, -0.0115, 0.0011, None), 2e-4),
    ("share_range", (0.972, 1.079), 1e-3),
    ("count", "arms", 15), ("count", "runs", 45), ("count", "temperature_rows", 46), ("count", "medvh_arms", 8),
    ("count", "battery_items", 3471),
    ("holm", "F3", 0.014, 1e-3),
]
# fragments CLAIMS.md must contain (best-effort wording anchors; adjust together with the document)
TEXT_CHECKS = ["0.014", "9.5%", "10.8%", "2.46%", "[-8.9, -3.1]", "[-0.6, +13.3]"]
SHARE_EXCLUDE = {"R1", "LRA500"}      # rises unresolved at three seeds; their shares exceed 1 and are quoted separately


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def suffix(s):
    return "" if s == 0 else f"s{s}"


def p_t_df2(t):
    return float(1.0 - abs(t) / np.sqrt(2.0 + t * t))


def load_tables(battery=BATTERY, medvh=MEDVH):
    t = dict(arms=read(Path(battery) / "transplant_arms.csv"), runs=read(Path(battery) / "transplant_runs.csv"),
             temp=read(Path(battery) / "temperature_xfit_table.csv"), holm=read(Path(battery) / "claims_holm.csv"),
             medvh=read(Path(medvh) / "medvh_arms.csv"))
    t["base"] = float(next(r["h0"] for r in t["runs"] if abs(float(r["tau"]) - 0.8) < 1e-9))
    return t


def arm08(t, arm):
    return next(r for r in t["arms"] if r["arm"] == arm and abs(float(r["tau"]) - 0.8) < 1e-9)


def run_cw(t, name):
    return float(next(r["h1"] for r in t["runs"] if r["run"] == name and abs(float(r["tau"]) - 0.8) < 1e-9))


def run_scaled(t, name):
    return float(next(r["cw08_scaled"] for r in t["temp"] if r["rung"] == name))


def paired(t, a, b, fn):
    d = np.array([fn(t, a + suffix(s)) - fn(t, b + suffix(s)) for s in (0, 1, 2)])
    lo, hi = seed_interval(d)
    sd = d.std(ddof=1)
    p = p_t_df2(float(d.mean() / (sd / np.sqrt(3)))) if sd > 0 else 0.0
    return float(d.mean()), lo, hi, p


def evaluate(t, check):
    """-> (ok, description of what was read, observed)"""
    kind = check[0]
    if kind == "arm_cw_mean":
        _, arm, exp, tol = check
        obs = t["base"] + float(arm08(t, arm)["total"])
        return abs(obs - exp) <= tol, f"transplant_arms.csv total (tau 0.8) + base h0, arm {arm}", obs
    if kind == "arm_cw_interval":
        _, arm, (elo, ehi), tol = check
        r = arm08(t, arm)
        obs = (t["base"] + float(r["total_seed_lo"]), t["base"] + float(r["total_seed_hi"]))
        return abs(obs[0] - elo) <= tol and abs(obs[1] - ehi) <= tol, f"transplant_arms.csv total_seed_lo/hi + base, arm {arm}", obs
    if kind in ("contrast_raw", "contrast_scaled"):
        _, a, b, (em, elo, ehi, ep), tol = check
        fn = run_cw if kind == "contrast_raw" else run_scaled
        src = "transplant_runs.csv h1" if kind == "contrast_raw" else "temperature_xfit_table.csv cw08_scaled"
        m, lo, hi, p = paired(t, a, b, fn)
        ok = abs(m - em) <= tol and abs(lo - elo) <= tol and abs(hi - ehi) <= tol and (ep is None or abs(p - ep) <= 2e-3)
        return ok, f"{src}, paired by seed {a} - {b}", (m, lo, hi, p)
    if kind == "share_range":
        _, (emin, emax), tol = check
        vals = []
        for r in t["arms"]:
            if abs(float(r["tau"]) - 0.8) < 1e-9 and float(r["total"]) > 0 and r["arm"] not in SHARE_EXCLUDE:
                try:
                    vals.append(float(r["frac"]))
                except ValueError:
                    pass
        obs = (min(vals), max(vals))
        return abs(obs[0] - emin) <= tol and abs(obs[1] - emax) <= tol, "transplant_arms.csv frac, arms with a positive rise", obs
    if kind == "count":
        _, what, exp = check
        if what == "battery_items":
            obs = sorted({int(r["n_items"]) for r in t["runs"]})
            return obs == [exp], "transplant_runs.csv n_items (every row)", obs
        obs, src = {"arms": (len({r["arm"] for r in t["arms"]}), "transplant_arms.csv distinct arm"),
                    "runs": (len({r["run"] for r in t["runs"]}), "transplant_runs.csv distinct run"),
                    "temperature_rows": (len(t["temp"]), "temperature_xfit_table.csv rows"),
                    "medvh_arms": (len({r["arm"] for r in t["medvh"]}), "medvh_arms.csv distinct arm")}[what]
        return obs == exp, src, obs
    if kind == "holm":
        _, prefix, exp, tol = check
        obs = float(next(r["p_holm"] for r in t["holm"] if r["claim"].startswith(prefix)))
        return abs(obs - exp) <= tol, f"claims_holm.csv p_holm, claim {prefix}", obs
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claims", default=str(REPO / "ladder/CLAIMS.md"))
    ap.add_argument("--no-text", action="store_true")
    a = ap.parse_args()
    t = load_tables()
    bad = 0
    for check in EXPECTED:
        ok, src, obs = evaluate(t, check)
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {check[0]:16s} {str(check[1:-1] if check[0] != 'share_range' else check[1:2]):44s} read {src}; got {obs}")
    if not a.no_text:
        text = Path(a.claims).read_text(encoding="utf-8")
        for frag in TEXT_CHECKS:
            ok = frag in text
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'}  text             {frag!r} {'present' if ok else 'NOT FOUND'} in {Path(a.claims).name}")
    print(f"\n{'all checks pass' if not bad else str(bad) + ' check(s) FAILED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
