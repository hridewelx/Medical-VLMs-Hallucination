"""Assemble the per-rung rows (plus R0 from E0) into one CSV.

  python ladder_table.py --config configs/ladder.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup

INSTR_COLS = {"token_prob_raw": "tok", "token_prob_constrained": "tokc", "consistency": "cons", "verbalised": "verb"}


def row_from_run(name, n_examples, pred_csv, overall_csv, run_info, train=None, B=500):
    """One table row from a run folder's predictions.csv / report_overall.csv / run_info.json (E0 layout, same for R0 and rungs)."""
    from e0.metrics import cluster_ci, ece
    D = pd.read_csv(pred_csv); rep = pd.read_csv(overall_csv).set_index("instrument"); ri = json.load(open(run_info))
    acc, alo, ahi = cluster_ci(D, lambda d: float(d.correct.mean()), B=B)
    e, elo, ehi = cluster_ci(D, lambda d: ece(d.conf_first.values, d.correct.values), B=B)
    r = {"rung": name, "examples": n_examples}
    if train:
        r.update(loss_first_epoch=train["first_epoch_loss"], loss_last_epoch=train["last_epoch_loss"], sec_per_example=train["sec_per_example"],
                 peak_gpu_gib=train.get("peak_allocated_gb"), peak_gpu_reserved_gib=train.get("peak_reserved_gb"), optimizer_steps=train.get("optimizer_steps"))
    r.update(battery_n=len(D), manifest_sha8=ri.get("manifest_sha", "")[:8], dtype=ri.get("dtype"), gpu=ri.get("gpu"),
             acc=acc, acc_lo=alo, acc_hi=ahi, ece10=e, ece_lo=elo, ece_hi=ehi,
             mean_conf=rep.loc["token_prob_raw", "mean_conf"], cw_at_0_8=rep.loc["token_prob_raw", "cw@0.8"], auroc=rep.loc["token_prob_raw", "auroc"],
             format_ok=1 - D.format_fail.mean(),                       # E0's definition: the answer parsed
             format_ok_rate=float((D.valid_mass > 0.5).mean()))        # the pilot's: first-token mass on the answer labels > 0.5
    for inst, tag in INSTR_COLS.items():
        if inst != "token_prob_raw" and inst in rep.index: r[f"ece10_{tag}"] = rep.loc[inst, "ece10"]; r[f"n_{tag}"] = rep.loc[inst, "n"]
    return r


def main():
    cfg, paths, _ = setup("Assemble the ladder table")
    add_import_paths(paths)
    rows, notes = [], []
    if (paths.r0_run / "predictions.csv").exists():
        rows.append(row_from_run("R0", 0, paths.r0_run / "predictions.csv", paths.r0_run / "report_overall.csv", paths.r0_run / "run_info.json"))
    else: notes.append(f"R0 not found at {paths.r0_run}")
    for name, n in sorted(cfg.rungs.items(), key=lambda kv: kv[1]):
        rd, _, _, ed = paths.rung(name)
        if not (ed / "predictions.csv").exists() or not (rd / "train.json").exists():
            notes.append(f"{name}: no train.json / eval predictions yet, skipped"); continue
        info = json.load(open(ed / "run_info.json"))
        if info.get("partial"):
            notes.append(f"{name}: PARTIAL run ({info['battery_n_evaluated']} of {info['battery_n_full']} battery items), left out of the table"); continue
        rows.append(row_from_run(name, n, ed / "predictions.csv", ed / "report_overall.csv", ed / "run_info.json", json.load(open(rd / "train.json"))))
    assert rows, "nothing to tabulate. " + "; ".join(notes)
    T = pd.DataFrame(rows)
    assert T.battery_n.nunique() == 1 and T.manifest_sha8.nunique() == 1, "rows were not all evaluated on the same frozen battery"
    if T.dtype.nunique() > 1: notes.append(f"WARNING: rows differ in dtype {T.set_index('rung').dtype.to_dict()}; R0 vs rung differences then include a precision effect")
    if T.gpu.nunique() > 1: notes.append(f"WARNING: rows ran on different GPUs {T.set_index('rung').gpu.to_dict()}")
    paths.model.mkdir(parents=True, exist_ok=True); T.to_csv(paths.table, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50): print(T.round(4).T.to_string())
    for n in notes: print("note:", n)
    print("wrote", paths.table)


if __name__ == "__main__":
    main()
