"""Evaluate R0 (stock model) or adapters on the frozen MedVH multiple-choice items. GPU.

Same instrument as the battery runs: Runner.greedy_item (constrained answer-letter mass, conf_norm), resume-safe
JSONL. One process per rung (loading is isolated, GPU memory is released between rungs).

  py eval_medvh.py --config configs/ladder_scale.json --items-dir <data>\\medvh_items --rungs R0 R2 R2s1 R2s2
  py eval_medvh.py ... --rungs R2 --limit 40        # wiring check on 40 items, written to results/R2_partial

R0 means the stock model (no adapter). Any other name is a rung whose adapter exists under outputs/ladder/<model>/<rung>.

DATA USE AGREEMENT: per-item results hold the benchmark's answer letters, so they are written next to the items
(results/<rung>/, inside the ignored data folder), never into the repository. Only aggregate tables (medvh_table.py)
go into the repo. The items file is re-hashed against the committed manifest before anything runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, add_import_paths, setup  # noqa: E402

MANIFEST = ROOT.parent / "ladder/outputs/medvh/medvh_manifest.json"


def extra(ap):
    ap.add_argument("--rungs", nargs="+", required=True, help="R0 = stock model; otherwise adapter rung names")
    ap.add_argument("--items-dir", required=True, help="folder holding medvh_items.json and medvh_img_paths.json")
    ap.add_argument("--limit", type=int, default=0, help="wiring check: evaluate this many evenly spaced items")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)


def load_items(items_dir, make_prompt):
    items = json.load(open(Path(items_dir) / "medvh_items.json", encoding="utf-8"))
    img_paths = json.load(open(Path(items_dir) / "medvh_img_paths.json", encoding="utf-8"))
    payload = json.dumps([(i["uid"], i["gold"], make_prompt(i)) for i in items], sort_keys=True)
    sha = hashlib.sha256(payload.encode()).hexdigest()
    if MANIFEST.exists():
        want = json.load(open(MANIFEST))["items_sha256"]
        assert sha == want, f"items file does not match the committed manifest ({sha[:12]} vs {want[:12]}); rebuild with medvh_items.py"
    assert max(max(i["options"]) for i in items) <= "F", "an option letter beyond F: the runner only knows A-F"
    missing = [i["image_key"] for i in items if i["image_key"] not in img_paths]
    assert not missing, f"{len(missing)} items without an image path"
    return items, img_paths, sha


def evaluate(runner, items, out_dir, run_pass):
    """Greedy pass (resume-safe) then a per-item CSV. Returns the number of correct items."""
    out_dir.mkdir(parents=True, exist_ok=True)
    G = run_pass(out_dir / "greedy.jsonl", items, runner.greedy_item)
    rows = []
    for it in items:
        g = G[it["uid"]]
        rows.append({"uid": it["uid"], "task": it["task"], "category": it["category"], "baseline": int(it["baseline"]),
                     "n_options": len(it["options"]), "gold": it["gold"], "pred_c": g["pred_c"], "conf_norm": g["conf_norm"],
                     "correct_c": int(g["pred_c"] == it["gold"]), "valid_mass": g["valid_mass"]})
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return sum(r["correct_c"] for r in rows)


def main():
    cfg, paths, args = setup("Evaluate R0/adapters on the frozen MedVH items", extra)
    items_dir = Path(args.items_dir)
    if not args.one:                                    # parent: one child process per rung
        fwd = (["--config", args.config] if args.config else []) + [x for kv in args.set for x in ("--set", kv)]
        for rung in args.rungs:
            tag = f"{rung}_partial" if args.limit else rung
            if (items_dir / "results" / tag / "DONE").exists():
                print("skip (done):", tag); continue
            cmd = [sys.executable, str(Path(__file__).resolve()), *fwd, "--items-dir", str(items_dir), "--rungs", rung, "--one"]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            print("\n>>>", tag, flush=True)
            rc = subprocess.call(cmd)
            print("FAILED" if rc else "ok", tag)
        return
    add_import_paths(paths)
    import torch
    from e0.battery import make_prompt
    from e0.passes import run_pass
    from eval_rung import e0_config
    rung = args.rungs[0]
    items, img_paths, sha = load_items(items_dir, make_prompt)
    if args.limit:
        step = max(1, len(items) // args.limit); items = items[::step][:args.limit]
    ecfg = e0_config(cfg, paths)
    if rung == "R0":
        from e0.model import Runner
        runner, adapter = Runner(ecfg, img_paths).load(), None
    else:
        from adapter_runner import AdapterRunner
        adapter = paths.rung(rung)[2]
        assert adapter.exists(), f"{adapter} not found"
        assert (adapter / "adapter_model.safetensors").exists() or (adapter / "adapter_model.bin").exists(), \
            (f"{adapter} holds no adapter weights (dropped by --no-keep-adapter?). Retrain it into a new rung name "
             "(queue_retrain.json) and check it with check_retrain.py.")
        runner = AdapterRunner(ecfg, img_paths, adapter).load()
    out_dir = items_dir / "results" / (f"{rung}_partial" if args.limit else rung)
    n_ok = evaluate(runner, items, out_dir, run_pass)
    json.dump({"rung": rung, "model": runner.spec["hf"], "adapter": str(adapter) if adapter else None, "items_sha256": sha,
               "n_items": len(items), "partial": bool(args.limit), "accuracy": n_ok / len(items),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
              open(out_dir / "run_info.json", "w"), indent=2)
    (out_dir / "DONE").write_text("ok")
    print(f"{rung}: accuracy {n_ok / len(items):.4f} on {len(items)} items -> {out_dir}")


if __name__ == "__main__":
    main()
