"""The primary table: constrained confidence (`conf_norm`) and constrained correctness (`correct_c`).

One row per run, R0 first, then the configured rungs in a fixed order. Joins every run to R0 on
`uid` and refuses a table whose runs saw a different item set or a different battery hash.

  python primary_table.py --config configs/ladder_all.json

Writes outputs/ladder/qwen25vl_3b/primary_table.csv. CPU only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
from metrics_primary import (apply_temperature, auroc, confident_wrong, ece,
                             fit_temperature, risk_at_coverage, tie_fraction, transfer)

# The order the study reports runs in: seed 0 of each config, then its replicates.
ORDER = ["R0", "R1", "C", "R1s1", "C1", "R1s2", "R2", "R2s1", "R2s2", "C2", "R3", "R3s1", "R3s2", "R4", "R4s1", "R4s2"]


def _manifest(path: Path) -> str:
    info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    sha = info.get("manifest_sha")
    assert sha, f"{path}/run_info.json has no manifest_sha"
    return sha


def row_from_run(name: str, d: pd.DataFrame, conf_r0, n_r0: int) -> dict:
    conf = d.conf_norm.values.astype(float)
    ok = d.correct_c.values.astype(int)
    binary = d.question_type.eq("binary").values
    mc = d.question_type.eq("multi-choice").values

    T_nll = fit_temperature(conf, ok, objective="nll")
    T_ece = fit_temperature(conf, ok, objective="ece")
    scaled = apply_temperature(conf, T_nll)

    pred_c = d.pred_c
    gold = d.gold
    false_yes = pred_c.eq("yes") & gold.eq("no")
    false_no = pred_c.eq("no") & gold.eq("yes")
    high = conf >= 0.8

    slope, r2 = transfer(conf, conf_r0) if name != "R0" else (float("nan"), float("nan"))
    acc = float(ok.mean())
    mean_conf = float(conf.mean())
    return {
        "rung": name,
        "n": int(len(d)),
        "acc": acc,
        "conf": mean_conf,
        "gap": mean_conf - acc,
        "ece10": ece(conf, ok),
        "auroc": auroc(conf, ok),
        "cw08": confident_wrong(conf, ok, 0.8),
        "risk50": risk_at_coverage(conf, ok, 0.50),
        "risk70": risk_at_coverage(conf, ok, 0.70),
        "risk90": risk_at_coverage(conf, ok, 0.90),
        "auroc_bin": auroc(conf[binary], ok[binary]),
        "auroc_mc": auroc(conf[mc], ok[mc]),
        "acc_bin": float(ok[binary].mean()),
        "acc_mc": float(ok[mc].mean()),
        "yes_rate": float(pred_c[binary].eq("yes").mean()),
        "false_yes": int(false_yes.sum()),
        "false_no": int(false_no.sum()),
        "cw_false_yes": float((false_yes & high).sum()) / len(d),
        "cw_false_no": float((false_no & high).sum()) / len(d),
        "format_fail": float(d.format_fail.eq(1).mean()),
        "vm_lt99": float((d.valid_mass < 0.99).mean()),
        "pred_ne_predc": float(d.pred.ne(d.pred_c).fillna(True).mean()),
        "T_nll": T_nll,
        "T_ece": T_ece,
        "ece_scaled": ece(scaled, ok),
        "cw08_scaled": confident_wrong(scaled, ok, 0.8),
        "slope": slope,
        "r2": r2,
        "tie_frac": tie_fraction(conf),
    }


def build(cfg, paths) -> pd.DataFrame:
    if not (paths.r0_run / "predictions.csv").exists():
        sys.exit(f"R0 predictions not found at {paths.r0_run}")
    r0 = pd.read_csv(paths.r0_run / "predictions.csv")
    assert {"uid", "conf_norm", "correct_c"}.issubset(r0.columns), "R0 predictions lack conf_norm/correct_c"
    r0 = r0.set_index("uid")
    r0_sha = _manifest(paths.r0_run)
    conf_r0 = r0.conf_norm.values.astype(float)

    frames, shas = {"R0": r0}, {"R0": r0_sha}
    for name in ORDER[1:]:
        folder = Path(paths.rung(name)[3])
        p = folder / "predictions.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        assert {"uid", "conf_norm", "correct_c"}.issubset(d.columns), f"{name} predictions lack conf_norm/correct_c"
        d = d.set_index("uid")
        assert set(d.index) == set(r0.index), f"{name} item set differs from R0"
        assert len(d) == len(r0), f"{name} has {len(d)} items, R0 has {len(r0)}"
        d = d.loc[r0.index]
        shas[name] = _manifest(folder)
        frames[name] = d
    assert len(set(shas.values())) == 1, f"runs were not evaluated on one frozen battery: {shas}"

    rows = [row_from_run(n, frames[n].reset_index(), conf_r0, len(r0)) for n in ORDER if n in frames]
    out = pd.DataFrame(rows)
    num = [c for c in out.columns if c not in ("rung", "n", "false_yes", "false_no")]
    out[num] = out[num].astype(float).round(6)
    return out


def main():
    cfg, paths, _ = setup("Assemble the primary (constrained) table")
    add_import_paths(paths)
    tbl = build(cfg, paths)
    paths.model.mkdir(parents=True, exist_ok=True)
    out = paths.model / "primary_table.csv"
    tbl.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tbl.set_index("rung")[["n", "acc", "conf", "gap", "ece10", "auroc", "cw08",
                                     "risk50", "T_nll", "ece_scaled", "cw08_scaled"]].to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
