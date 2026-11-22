"""The MedVH task-level table for the appendix, from the committed aggregates only.

Reads `outputs/medvh/medvh_tasks.csv` (one row per rung x task x baseline) and prints a LaTeX
tabular body: the base model's accuracy and confident-wrong rate per task, beside the 24-adapter
mean. Never reads item text -- the data use agreement forbids redistributing it, and every number
here is an aggregate over 500 items per cell.

  py medvh_appendix_table.py            # prints the tabular
  py medvh_appendix_table.py --rows     # prints the underlying numbers as CSV
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TASKS = [("wrongful_image", "visual"), ("presence", "visual"),
         ("nota", "knowledge"), ("cli", "knowledge")]
VERSIONS = [("0", "task"), ("1", "baseline")]
# The 24 evaluated adapters, as committed in medvh_arms.csv (8 arms x 3 seeds). Retrain suffixes
# (RT) appear in the rung column for the adapters whose weights had been dropped.
ARMS = ("R2", "R3", "R4", "C", "LRA500", "LRB500", "RADB500", "RADC500")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks-csv", default=str(REPO / "ladder/outputs/medvh/medvh_tasks.csv"))
    ap.add_argument("--rows", action="store_true", help="print the numbers instead of LaTeX")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.tasks_csv, encoding="utf-8")))
    base = {(r["task"], r["baseline"]): r for r in rows if r["rung"] == "R0"}
    adapters = [r for r in rows if r["rung"].startswith(ARMS) and r["rung"] != "R0"]
    seen = collections.Counter((r["task"], r["baseline"]) for r in adapters)
    for key, n in seen.items():
        if n != 24:
            raise SystemExit(f"{key}: expected 24 adapter runs, found {n}")

    out = []
    for task, category in TASKS:
        for version, label in VERSIONS:
            b = base[(task, version)]
            cell = [r for r in adapters if r["task"] == task and r["baseline"] == version]
            acc = sum(float(r["acc"]) for r in cell) / len(cell)
            cw = sum(float(r["cw08"]) for r in cell) / len(cell)
            out.append(dict(task=task, category=category, version=label, n=int(b["n"]),
                            chance=float(b["chance"]), base_acc=float(b["acc"]), base_cw=float(b["cw08"]),
                            arm_acc=acc, arm_cw=cw))
    if a.rows:
        print("task,category,version,n,chance,base_acc,base_cw,arm_acc,arm_cw")
        for o in out:
            print(f"{o['task']},{o['category']},{o['version']},{o['n']},{o['chance']:.3f},"
                  f"{o['base_acc']:.3f},{o['base_cw']:.3f},{o['arm_acc']:.3f},{o['arm_cw']:.3f}")
        return

    print("\\midrule")
    last = None
    for o in out:
        name = o["task"].replace("_", " ")
        lead = f"\\texttt{{{name}}}" + (f" ({o['category']})" if o["version"] == "task" else "")
        print(f"{lead:38s} & {o['version']:8s} & {o['chance']:.3f} & {o['base_acc']:.3f} & "
              f"{o['base_cw']:.3f} & {o['arm_acc']:.3f} & {o['arm_cw']:.3f} \\\\")
        last = o["task"]
    print("\\bottomrule")


if __name__ == "__main__":
    main()
