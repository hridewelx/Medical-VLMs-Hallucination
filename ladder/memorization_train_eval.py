"""Evaluate ANY rung's adapter on the memorisation items, per split. GPU.

memorization_r2.py's eval step only knows R0 and R2RT. T3-0 needs the DIST500 (lambda = 1) training-item
predictions, and the p_bar that make_t_configs.py consumes comes from those rows. This script is that
generalisation: it reuses the same items.csv, the same e0_config, the same greedy pass and the same output
directory, and writes predictions_<tag>.csv next to the existing files without touching them.

  py memorization_train_eval.py --config configs/ladder_all.json --rung DIST500 --split train
  py memorization_train_eval.py --config configs/ladder_all.json --rung DIST500 --split train --adapter-off
  py memorization_train_eval.py --config configs/ladder_all.json --rung R2RT --split heldout --tag R2RT_ho

--adapter-off evaluates the stock model under the same items (no adapter): that is the p_base pass for the
cap check. It is not redundant with the committed R0 run: R0 was produced by memorization_r2.py eval, and
running both is the cheapest check that this script reproduces the existing numbers before trusting the new
DIST500 rows. Expect predictions_R0.csv and the --adapter-off output to agree item-for-item.

Order of work:
  1. py memorization_train_eval.py --config configs/ladder_all.json --rung DIST500 --split train --adapter-off
  2. py memorization_train_eval.py --config configs/ladder_all.json --rung DIST500 --split train
  3. py t3_cap_check.py --base .../predictions_DIST500_train_base.csv --plain .../predictions_R2RT.csv \
         --anchored .../predictions_DIST500_train.csv --lam 1.0
  4. py make_t_configs.py --p-bar <the P_BAR line>   (regenerates configs and queue_T4.json)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import add_import_paths, setup  # noqa: E402
from memorization_r2 import OUT  # noqa: E402  the same output directory


def extra(p):
    p.add_argument("--rung", required=True, help="rung whose adapter is evaluated, e.g. DIST500")
    p.add_argument("--split", choices=["train", "heldout", "all"], default="all")
    p.add_argument("--tag", help="output suffix; defaults to <rung>[_<split>]")
    p.add_argument("--adapter-off", action="store_true", help="stock model, no adapter (the p_base pass)")


def main():
    cfg, paths, args = setup("Memorisation items for any rung", extra)
    add_import_paths(paths)
    import torch
    from e0.model import Runner
    from e0.passes import run_pass
    from run_memorization_eval import e0_config

    mem = paths.model / OUT
    items = pd.read_csv(mem / "items.csv").to_dict("records")
    if args.split != "all":
        items = [r for r in items if str(r["split"]).strip() == args.split]
    if not items:
        raise SystemExit(f"no items with split == {args.split} in {mem / 'items.csv'}")

    img_paths = {r["image_key"]: str(paths.pool / r["image_path"]) for r in items}
    for p in img_paths.values():
        if not Path(p).exists():
            raise SystemExit(f"missing image {p}")
    e0_items = [{"uid": r["uid"], "source": r["source"], "qid": r["qid"],
                 "img_name": Path(r["image_path"]).name, "image_key": r["image_key"],
                 "question": r["question"], "question_type": "binary", "gold": r["gold"],
                 "options": None, "chance": 0.5, "cause": "memorization_check",
                 "subtype": "closed_binary", "modality": None, "location": None} for r in items]

    tag = args.tag or (args.rung if args.split == "all" else f"{args.rung}_{args.split}")
    if args.adapter_off:
        tag = tag + "_base"

    ecfg = e0_config(cfg)
    adapter = None
    if args.adapter_off:
        runner = Runner(ecfg, img_paths)
    else:
        from adapter_runner import AdapterRunner
        adapter = paths.rung(args.rung)[2]
        if not (adapter / "adapter_model.safetensors").exists():
            raise SystemExit(f"{adapter} has no adapter_model.safetensors; nothing to evaluate")
        runner = AdapterRunner(ecfg, img_paths, adapter)
    runner.load()

    pred_csv = mem / f"predictions_{tag}.csv"
    G = run_pass(mem / f"greedy_{tag}.jsonl", e0_items, runner.greedy_item)
    d = pd.DataFrame(items).set_index("uid").join(pd.DataFrame(G.values()).set_index("uid"), how="inner")
    if len(d) != len(items):
        raise SystemExit(f"{len(d)} predictions for {len(items)} items")
    d["correct_c"] = (d.pred_c == d.gold).astype(int)
    d["format_fail"] = d.pred.isna().astype(int)
    d["model"] = tag
    d = d.reset_index()
    d.to_csv(pred_csv, index=False)

    info = {"tag": tag, "rung": args.rung, "split": args.split, "adapter_off": bool(args.adapter_off),
            "n": len(d), "adapter": str(adapter) if adapter else None, "dtype": str(runner.dtype),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "acc": round(float(d.correct_c.mean()), 4), "conf": round(float(d.conf_norm.mean()), 4)}
    (mem / f"run_info_{tag}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(d.groupby("split").agg(n=("uid", "size"), acc=("correct_c", "mean"),
                                 conf=("conf_norm", "mean")).round(4).to_string())
    print("wrote", pred_csv)


if __name__ == "__main__":
    main()
