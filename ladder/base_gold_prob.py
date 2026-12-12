"""Base-model gold probability on a rung's own training items: the p_bar that sets the matched-cap smoothing cap. GPU.

  py base_gold_prob.py --config configs/d2_internvl35_lsa.json --rung LSA --seed 0            # base pass + cap.json
  py base_gold_prob.py --config configs/d2_internvl35_lsa.json --rung LSA --seed 0 --compare-eval-labels
  py base_gold_prob.py --config configs/d2_internvl35_r2.json --rung R2 --seed 0 --adapter-dir outputs/ladder/internvl35_2b/R2/adapter --tag R2

The cap is per model: c = (1 + lam * p_bar) / (1 + lam), where p_bar is that model's BASE mean gold probability at the
answer position on the rung's binary training items. This script measures p_bar with E0's own instrument (Runner.greedy_item,
so conf_norm/valid_mass mean exactly what they mean in evaluation) and reuses analysis_code/t3_cap_check.py's loaders, so the
P_BAR it prints is the number t3_cap_check.py would compute from the same file.

Items are the rung's exact training draw: pool_lib.select_rung with the same n, seed and composition train_rung.py used
(selection does not depend on the rung name), so no items.csv has to exist for this model. Only yes/no items are kept,
because t3_cap_check.py measures the gold mass on binary items.
Writes <rung>/base_gold_prob/{greedy_<tag>.jsonl,predictions_<tag>_train.csv,run_info_<tag>.json,cap.json}.
The cap itself is NOT written into any config or MODEL_CAPS; paste it yourself after reading the printed line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pool_lib as PL                                   # noqa: E402
from config import SUPPORTED_SEEDS, add_import_paths, setup   # noqa: E402
from train_rung import load_pool                        # noqa: E402  same pool/battery hash checks as training

# analysis_code holds the cap formula and the p_bar loader; append (not insert) so nothing in ladder/ is shadowed
sys.path.append(str(ROOT.parent / "analysis_code"))
import cap as cap_mod                                   # noqa: E402
import t3_cap_check as t3                               # noqa: E402
assert Path(cap_mod.__file__).resolve().parent == (ROOT.parent / "analysis_code").resolve(), "a different `cap` module was imported"


def rung_rows(cfg, paths, rung):
    """The exact training draw of `rung`: same pool, n, seed and composition as train_rung.py, verified against the pool report."""
    pool, rep = load_pool(paths)
    from e0.config import EXPECT_ITEMS_SHA256
    assert rep["battery_items_sha256"] == EXPECT_ITEMS_SHA256, "the pool was deduped against a different battery than the frozen v1"
    n = cfg.rungs[rung]
    rows = PL.select_rung(pool, n, cfg.seed, cfg.effective_composition() or None)
    assert sum(PL.composition(rows).values()) == n, f"{rung}: draw has {len(rows)} items, wanted {n}"
    return rows, rep


def binary_rows(rows):
    """(kept, dropped): only yes/no answers, gold normalised the way t3_cap_check.py normalises it."""
    kept, dropped = [], []
    for r in rows:
        gold = str(r["answer"]).strip().lower()
        (kept if gold in ("yes", "no") else dropped).append({**r, "gold": gold})
    return kept, dropped


def e0_items(rows):
    return [{"uid": r["pool_id"], "source": r["source"], "qid": str(r["qid"]),
             "img_name": Path(r["image_path"]).name, "image_key": r["pool_id"],
             "question": r["question"], "question_type": "binary", "gold": r["gold"],
             "options": None, "chance": 0.5, "cause": "base_gold_prob",
             "subtype": "closed_binary", "modality": None, "location": None} for r in rows]


def main():
    def extra(p):
        p.add_argument("--rung", required=True)
        p.add_argument("--seed", type=int, help="override cfg.seed; must be in cfg.seeds when that is set")
        p.add_argument("--adapter-dir", help="evaluate this adapter instead of the base model (plain / anchored files later)")
        p.add_argument("--tag", help="output suffix; default 'base' for the base pass, required with --adapter-dir")
        p.add_argument("--lam", type=float, default=1.0)
        p.add_argument("--mc-letters", default="ABCD", help="letters for the smoothing valid-set comparison")
        p.add_argument("--compare-eval-labels", action="store_true",
                       help="print the smoothing valid sets next to E0's conf_norm label ids and their differences")

    cfg, paths, args = setup("Base gold probability on a rung's training items", extra)
    if args.seed is not None:
        if cfg.seeds is not None and args.seed not in cfg.seeds:
            raise SystemExit(f"--seed {args.seed} is not in the config's seeds {cfg.seeds}")
        if args.seed not in SUPPORTED_SEEDS:
            raise SystemExit(f"--seed must be one of {SUPPORTED_SEEDS}")
        cfg.seed = args.seed
    if args.rung not in cfg.rungs:
        raise SystemExit(f"unknown rung {args.rung}; config has {cfg.rungs}")
    if args.adapter_dir and not args.tag:
        raise SystemExit("--adapter-dir needs --tag (for example --tag R2 for the plain arm, --tag LSA for the anchored arm)")
    tag = args.tag or "base"
    add_import_paths(paths)

    import pandas as pd
    import torch
    from e0.config import MODEL_REGISTRY
    from e0.model import Runner
    from e0.passes import run_pass
    from run_memorization_eval import e0_config

    rows, rep = rung_rows(cfg, paths, args.rung)
    kept, dropped = binary_rows(rows)
    if not kept:
        raise SystemExit(f"{args.rung}: none of the {len(rows)} training items has a yes/no answer; nothing to measure")
    out = Path(paths.rung(args.rung)[0]) / "base_gold_prob"
    out.mkdir(parents=True, exist_ok=True)
    img_paths = {r["pool_id"]: str(paths.pool / r["image_path"]) for r in kept}
    missing = [p for p in img_paths.values() if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing pool image(s), first: {missing[0]}")
    print(f"{args.rung}: {len(rows)} training items, {len(kept)} binary, {len(dropped)} dropped | composition {PL.composition(rows)}")

    ecfg = e0_config(cfg)
    adapter = Path(args.adapter_dir) if args.adapter_dir else None
    if adapter is None:
        runner = Runner(ecfg, img_paths)
    else:
        from adapter_runner import AdapterRunner
        if not (adapter / "adapter_model.safetensors").exists():
            raise SystemExit(f"{adapter} has no adapter_model.safetensors; nothing to evaluate")
        runner = AdapterRunner(ecfg, img_paths, adapter)
    runner.load()

    if args.compare_eval_labels:
        import train_labelsmooth as tls
        yes, no, letters = tls.build_valid_sets(runner.tok, args.mc_letters)
        lbl = runner._label_ids(["yes", "no", "A", "B", "C", "D", "E", "F"])
        e0_sets = {"yes": set(lbl["yes"]), "no": set(lbl["no"]),
                   "letters": set().union(*(set(lbl[c]) for c in "ABCDEF" if c in lbl))}
        dec = lambda ids: [runner.tok.decode([int(i)]) for i in sorted(ids)]      # noqa: E731
        print("\nvalid answer tokens: smoothing sets | E0 conf_norm labels | only in smoothing | only in E0")
        for name, sm in (("yes", yes), ("no", no), ("letters", letters)):
            ev = e0_sets[name]
            print(f"  {name:8s} smoothing {sorted(sm)} {dec(sm)}")
            print(f"           E0        {sorted(ev)} {dec(ev)}")
            print(f"           only smoothing {sorted(sm - ev)} | only E0 {sorted(ev - sm)}")
        print("  (a mismatch silently puts the leftover 1-cap mass on the wrong tokens; check before running LSA)\n")

    G = run_pass(out / f"greedy_{tag}.jsonl", e0_items(kept), runner.greedy_item)
    d = pd.DataFrame([{"uid": r["pool_id"], "source": r["source"], "qid": str(r["qid"]), "split": "train",
                       "gold": r["gold"], "question_type": "binary", "subtype": "closed_binary"} for r in kept]).set_index("uid")
    d = d.join(pd.DataFrame(G.values()).set_index("uid"), how="inner")
    if len(d) != len(kept):
        raise SystemExit(f"{len(d)} predictions for {len(kept)} items")
    d["correct_c"] = (d.pred_c.astype(str).str.strip().str.lower() == d.gold).astype(int)
    d["format_fail"] = d.pred.isna().astype(int)
    d["model"] = tag
    d = d.reset_index()
    pred_csv = out / f"predictions_{tag}_train.csv"
    d.to_csv(pred_csv, index=False)

    info = {"tag": tag, "model": cfg.model, "rung": args.rung, "seed": cfg.seed, "n": len(d), "n_dropped_non_binary": len(dropped),
            "adapter": str(adapter) if adapter else None, "dtype": str(runner.dtype),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "acc": round(float(d.correct_c.mean()), 4), "conf": round(float(d.conf_norm.mean()), 4)}
    (out / f"run_info_{tag}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    if adapter is not None:
        print(f"wrote {pred_csv} (adapter pass; p_bar and the cap come from the base pass, not from this file)")
        return

    # read the file back through t3_cap_check.py's own loader, so the printed P_BAR is what t3_cap_check.py computes
    loaded = t3.load_train_predictions(pred_csv, "train")
    p_bar = float(t3.gold_prob(loaded, True).mean())
    cap_value = float(cap_mod.cap(args.lam, p_bar))
    print(f"binary training items: {len(loaded)}")
    print(f"  base     n={len(loaded):4d} acc={loaded['correct_c'].mean():.4f} mean_conf={loaded['conf_norm'].mean():.4f} "
          f"wrong_items={int((loaded['correct_c'] == 0).sum())}")
    if "valid_mass" in loaded.columns:
        print(f"           mass outside the valid answer tokens: {1 - loaded['valid_mass'].mean():.4f}")
    print(f"mean base gold probability p_bar : {p_bar:.4f}")
    print(f"cap at lam={args.lam}: (1+lam*p_bar)/(1+lam): {cap_value:.4f}")
    cap_json = {"model": cfg.model, "model_hf": MODEL_REGISTRY[cfg.model]["hf"], "rung": args.rung, "seed": cfg.seed,
                "lam": args.lam, "p_bar": p_bar, "cap": cap_value, "n_items": int(len(loaded)),
                "predictions": str(pred_csv), "pool_sha256": rep["pool_sha256"],
                "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
                "note": "p_bar is the base model's mean gold probability at the answer position on this rung's binary "
                        "training items; exact on correct items only (see analysis_code/t3_cap_check.py)"}
    (out / "cap.json").write_text(json.dumps(cap_json, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {pred_csv} and {out / 'cap.json'}")
    print(f'paste into ladder/train_labelsmooth.py MODEL_CAPS: "{cfg.model}": dict(hf="{MODEL_REGISTRY[cfg.model]["hf"]}", cap={cap_value:.4f}),')
    print(f"P_BAR={p_bar:.6f}")


if __name__ == "__main__":
    main()
