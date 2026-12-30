"""E1: evaluate one run on the unexposed set, greedy pass only. GPU. Normally started by run_e1.py.

  py eval_e1.py --config configs/ladder_all.json --rung R0     # base model
  py eval_e1.py --config configs/ladder_all.json --rung CRT    # an adapter

Writes outputs/e1/<model>/<rung>/ and resumes from greedy.jsonl.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
import e1_lib as E


def extra(ap):
    ap.add_argument("--rung", required=True, help="R0 for the base model, otherwise a run folder with an adapter")


def out_dir_for(model: str, rung: str) -> Path:
    return E.OUT_ROOT / model / rung


def make_runner(rung, ecfg, img_paths, paths):
    if rung == "R0":
        from e0.model import Runner
        return Runner(ecfg, img_paths).load(), None
    _, _, adapter, _ = paths.rung(rung)
    assert (adapter / "adapter_model.safetensors").exists(), f"{adapter} has no weights"
    from adapter_runner import AdapterRunner
    return AdapterRunner(ecfg, img_paths, adapter).load(), adapter


def run_eval(rung, ecfg, runner, adapter, items, subs, sha, out_dir):
    import torch
    from e0.passes import run_all_passes
    from e0.report import run_report
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"rung": rung, "set": "OM7", "items_sha256": sha, "n_items": len(items), "partial": len(items) != 1225,
               "cfg": ecfg.to_dict(), "dtype": str(runner.dtype), "model": runner.spec["hf"],
               "adapter": str(adapter) if adapter else None,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
              open(out_dir / "run_info.json", "w"), indent=2)
    p = SimpleNamespace(run=out_dir)
    run_all_passes(runner, items, subs, ecfg, p)
    return run_report(items, subs, ecfg, p)


def main(argv=None):
    cfg, paths, args = setup("Evaluate one run on OM7", extra, argv)
    cfg.run_consistency = False; cfg.run_verbalised = False  # greedy only
    add_import_paths(paths)
    from eval_rung import e0_config
    ecfg = e0_config(cfg, paths)
    items, subs, sha = E.load_frozen()
    img_paths = E.image_paths(items)
    print(f"OM7 as loaded: {len(items)} items, items_sha256 {sha}")
    runner, adapter = make_runner(args.rung, ecfg, img_paths, paths)
    out = out_dir_for(cfg.model, args.rung)
    run_eval(args.rung, ecfg, runner, adapter, items, subs, sha, out)
    print("E1 eval done ->", out)


if __name__ == "__main__":
    main()
