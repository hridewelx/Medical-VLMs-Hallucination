"""Evaluate R0 and the S1000 adapter on the memorization sets. GPU.

The two sets are built by `build_memorization_sets.py`: 476 PathVQA closed items the S1000 adapter
was trained on, and 476 class-matched PathVQA closed items whose images are absent from every
training draw. Only the greedy pass is run; the consistency and verbalised passes are irrelevant to
the train-vs-held-out question and would triple the cost.

Run each model in its own process so the base weights are freed before the adapter is loaded:

  python run_memorization_eval.py --config configs/scale_1000x1.json --run R0
  python run_memorization_eval.py --config configs/scale_1000x1.json --run S1000

Writes outputs/ladder/qwen25vl_3b/memorization/{greedy_<run>.jsonl,predictions_<run>.csv,
run_info_<run>.json}. The JSONL is resume-safe.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup


def extra(ap):
    ap.add_argument("--run", required=True, choices=["R0", "S1000"],
                    help="R0 = stock model; S1000 = its saved adapter")


def e0_config(cfg):
    from e0.config import Config
    return Config(model=cfg.model, seed=0, max_visual_tokens=cfg.max_visual_tokens,
                  max_new_tokens=cfg.max_new_tokens, dtype=cfg.dtype, attn=cfg.attn,
                  run_consistency=False, run_verbalised=False,
                  require_full_images=False).validate()


def main():
    cfg, paths, args = setup("Evaluate the memorization sets", extra)
    add_import_paths(paths)
    import torch
    from e0.model import Runner
    from e0.passes import run_pass

    mem = paths.model / "memorization"
    items_csv = mem / "items.csv"
    assert items_csv.exists(), f"{items_csv} not found; run build_memorization_sets.py first"
    items = pd.read_csv(items_csv).to_dict("records")
    assert len(items) == 952, f"expected 952 items, found {len(items)}"
    assert {r["split"] for r in items} == {"train", "heldout"}, "unexpected split labels"

    img_paths = {r["image_key"]: str(paths.pool / r["image_path"]) for r in items}
    for p in img_paths.values():
        assert Path(p).exists(), f"missing image {p}"
    e0_items = [{"uid": r["uid"], "source": r["source"], "qid": r["qid"],
                 "img_name": Path(r["image_path"]).name, "image_key": r["image_key"],
                 "question": r["question"], "question_type": "binary", "gold": r["gold"],
                 "options": None, "chance": 0.5, "cause": "memorization_check",
                 "subtype": "closed_binary", "modality": None, "location": None}
                for r in items]

    ecfg = e0_config(cfg)
    adapter = None
    if args.run == "R0":
        runner = Runner(ecfg, img_paths)
    else:
        from adapter_runner import AdapterRunner
        adapter = paths.rung("S1000")[2]
        assert adapter.exists(), f"{adapter} not found; run the S1000 arm first"
        runner = AdapterRunner(ecfg, img_paths, adapter)
    runner.load()

    out = mem / f"greedy_{args.run}.jsonl"
    G = run_pass(out, e0_items, runner.greedy_item)
    d = pd.DataFrame(items).set_index("uid").join(
        pd.DataFrame(G.values()).set_index("uid"), how="inner")
    assert len(d) == len(items), f"{len(d)} predictions for {len(items)} items"
    d["correct_c"] = (d.pred_c == d.gold).astype(int)
    d["format_fail"] = d.pred.isna().astype(int)
    d["model"] = args.run
    d = d.reset_index()
    d.to_csv(mem / f"predictions_{args.run}.csv", index=False)

    info = {"run": args.run, "model": cfg.model, "seed": 0, "n": len(d),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": str(runner.dtype),
            "adapter": str(adapter) if adapter is not None else None,
            "split_counts": {k: int(v) for k, v in d.split.value_counts().items()},
            "acc": round(float(d.correct_c.mean()), 4),
            "conf": round(float(d.conf_norm.mean()), 4)}
    (mem / f"run_info_{args.run}.json").write_text(json.dumps(info, indent=2) + "\n",
                                                   encoding="utf-8")
    print(d.groupby("split").agg(n=("uid", "size"), acc=("correct_c", "mean"),
                                 conf=("conf_norm", "mean")).round(4).to_string())
    print("wrote", mem / f"predictions_{args.run}.csv")


if __name__ == "__main__":
    main()
