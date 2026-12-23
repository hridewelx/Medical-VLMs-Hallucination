"""E1M: apply ladder/PREREG_NOTE_E1M_OTHER_MODELS.md to the unexposed-set runs of the three added models. CPU.

  py analysis_code/e1m_analysis.py        # -> ladder/outputs/e1/e1m_summary.json and e1m_runs.csv

Every quantity reuses a registered function unchanged: E1's contrast and verdict (e1_lib), CT from ct_coverage_transfer.ct_run,
coverage matching from cm_coverage_match.cm_fix, and D3's rules for both (d3_qwen7b.d32, d33). A rule whose runs are not all
present is "not completed"; a rule on a model that fails its gate is "not testable"."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "ladder"))
import e1_lib as E                                                       # noqa: E402
from cm_coverage_match import cm_fix                                     # noqa: E402
from common import auroc, cw_rate                                        # noqa: E402
from ct_coverage_transfer import ct_run                                  # noqa: E402
from d3_qwen7b import d32, d33                                           # noqa: E402
from run_e1m import MODELS, queue                                               # noqa: E402

TAU, N_ITEMS = 0.8, 1225
GATE = {"at_risk_min": 0.10, "mean_conf_max": 0.90, "format_fail_max": 0.05}


def load(root: Path, run: str, n: int = N_ITEMS, sha: str | None = None):
    d = Path(root) / run
    if not (d / "predictions.csv").exists():
        return None
    assert json.load(open(d / "run_info.json"))["items_sha256"] == (sha or E.EXPECT_ITEMS_SHA256), f"{d}: not the frozen set"
    x = pd.read_csv(d / "predictions.csv").sort_values("uid").reset_index(drop=True)
    assert len(x) == n and x.uid.is_unique, f"{d}: {len(x)} rows, expected {n}"
    return x


def gate(b: pd.DataFrame) -> dict:
    risk = float(np.mean((b.correct_c == 0) & (b.conf_norm < TAU))); conf = float(b.conf_norm.mean()); ff = float(b.format_fail.astype(float).mean())
    return {"at_risk": risk, "mean_conf": conf, "format_fail": ff,
            "pass": bool(risk >= GATE["at_risk_min"] and conf <= GATE["mean_conf_max"] and ff <= GATE["format_fail_max"])}


def effect(b: pd.DataFrame, runs: list, n_boot: int = E.N_BOOT) -> dict:
    """E1's rule: seed-mean confident-wrong indicator minus the base's, item bootstrap, and the sign in each modality."""
    hit = lambda d: E.cw(d.conf_norm, d.correct_c)                       # noqa: E731
    d = np.mean([hit(r) for r in runs], axis=0) - hit(b); m, lo, hi = (100 * v for v in E.bootstrap_mean_ci(d, n_boot=n_boot))
    mod = (100 * pd.Series(d).groupby(b.subtype.to_numpy()).mean()).reindex(list(E.MODALITIES)); pos = int((mod > 0).sum())
    return {"points": m, "lo": lo, "hi": hi, "per_seed": [100 * float(np.mean(hit(r) - hit(b))) for r in runs], "per_modality": mod.to_dict(),
            "positive_modalities": pos, "verdict": E.verdict(m, lo, hi, pos)}


def analyse_model(root: Path, arms: dict, base: str = "R0", n: int = N_ITEMS, sha: str | None = None, n_boot: int = E.N_BOOT):
    b = load(root, base, n, sha); got = {a: [load(root, r, n, sha) for r in rs] for a, rs in arms.items()}
    missing = ([base] if b is None else []) + [r for a, rs in arms.items() for r, x in zip(rs, got[a]) if x is None]
    if b is None:
        return {"missing": missing, "status": "not completed"}, pd.DataFrame()
    rows = []
    for a, rs in arms.items():
        for s, (r, x) in enumerate(zip(rs, got[a])):
            if x is not None:
                assert (x.uid.to_numpy() == b.uid.to_numpy()).all()
                rows.append({"arm": a, "seed": s, "run": r, **ct_run(b, x, TAU), **{k: v for k, v in cm_fix(b, x, TAU).items() if k in ("cw_ft", "cw_cm", "floor", "coverage_cm")},
                             "acc": float(x.correct_c.mean()), "mean_conf": float(x.conf_norm.mean()), "auroc": auroc(x.conf_norm, x.correct_c)})
    t, cwb, g = pd.DataFrame(rows), cw_rate(b.conf_norm, b.correct_c, TAU), gate(b)
    out = {"missing": missing, "gate": g, "R0": {"cw": cwb, "acc": float(b.correct_c.mean()), "mean_conf": float(b.conf_norm.mean()),
                                                 "auroc": auroc(b.conf_norm, b.correct_c), "coverage": float(np.mean(b.conf_norm >= TAU))}}
    done = {a: all(x is not None for x in xs) for a, xs in got.items()}
    out["effect"] = {a: effect(b, got[a], n_boot) for a in arms if done[a]}
    out["M1"] = out["effect"]["C"]["verdict"] if done["C"] else "not completed"
    if len(t):
        out["M2"], out["M3"] = d32(t, sum(map(len, arms.values()))), d33(t, cwb)
    if not g["pass"]:
        out["M1"] = "not testable"
        for k in ("M2", "M3"):
            if k in out:
                out[k]["status"] = "not testable"
    return out, t


def main():
    missing = [f"{m}/{r}" for m, r in queue() if not (E.OUT_ROOT / m / r / "predictions.csv").exists()]
    if missing:
        sys.exit(f"{len(missing)} of {len(queue())} runs are not finished, and no result is read before all are (note, section 7): {', '.join(missing)}")
    summary, frames = {}, []
    for m, spec in MODELS.items():
        summary[m], t = analyse_model(E.OUT_ROOT / m, spec["arms"]); frames.append(t.assign(model=m)); s = summary[m]; c = s["effect"]["C"]
        print(f"{m}: gate {'pass' if s['gate']['pass'] else 'FAIL'} | M1 {s['M1']} {c['points']:+.2f} [{c['lo']:.2f}, {c['hi']:.2f}], {c['positive_modalities']}/7 modalities",
              "|", "; ".join(f"{k} {s[k]['status']}" for k in ("M2", "M3")))
    json.dump(summary, open(E.OUT_ROOT / "e1m_summary.json", "w"), indent=1, default=float); pd.concat(frames).to_csv(E.OUT_ROOT / "e1m_runs.csv", index=False)


if __name__ == "__main__":
    main()
