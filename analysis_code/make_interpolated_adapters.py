"""A3: build adapters interpolated toward the base model. Scaling lora_B by alpha gives W + alpha * (B A), exactly.

    py analysis_code/make_interpolated_adapters.py --ladder-dir ladder

reads the adapters under ladder/outputs/ladder/qwen25vl_3b and writes <run>_a050 / _a025 / _a075 next to them, plus
ladder/configs/A3_interp.json and ladder/queue_A3.json in the repository's queue format.

Default sources: the R2 and C retrains (R2RT, R2s1RT, R2s2RT, CRT, C1RT, C2RT) and DIST500 seeds 0-2. The original
R2 and C seed 0-2 folders have no weights on disk; the retrains reproduce them (check_retrain.py: same draws and
losses, and R2RT matched R2's battery metrics to every digit), so alpha = 1 is the existing R2 / C / DIST500 evaluation.
alpha = 0 is the base model (E0's R0).

Each new folder gets the source's adapter_config.json and a train.json copied from the source with an added
"interpolation" block (source run, alpha, source weights hash), so a later reader can tell it was never trained.
The queue is alpha-major with 0.5 first: if it is stopped early, alpha = 0.5 exists for every source.

Evaluate the new folders, greedy pass only (the primary instrument), from ladder/:

    py run_queue.py --jobs queue_A3.json --greedy-only

Do not add --eval-only: with it, run_queue re-evaluates every job on each call, including finished ones. Without it
each folder (adapter + train.json present) resumes at evaluation and is skipped once evaluated, so a power cut costs
only the job in progress.

Requires torch/safetensors. A missing source adapter is skipped with a message (see step0_audit.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

DEFAULT_RUNS = ["R2RT", "R2s1RT", "R2s2RT", "CRT", "C1RT", "C2RT", "DIST500", "DIST500s1", "DIST500s2"]
DEFAULT_ALPHAS = [0.5, 0.25, 0.75]


def scale_lora_B(tensors: dict, alpha: float) -> dict:
    """Return a copy with every lora_B tensor multiplied by alpha. Works on numpy arrays or torch tensors."""
    out = {}
    n = 0
    for k, v in tensors.items():
        if "lora_B" in k:
            out[k] = v * alpha
            n += 1
        else:
            out[k] = v
    if n == 0:
        raise ValueError("no lora_B tensors found")
    return out


def tag_of(run: str, alpha: float) -> str:
    """R2RT, 0.5 -> R2RT_a050."""
    return f"{run}_a{int(round(alpha * 100)):03d}"


def job_order(runs, alphas):
    """(run, alpha, tag) in queue order: alpha-major in the order given, then runs in the order given."""
    return [(r, al, tag_of(r, al)) for al in alphas for r in runs]


def interp_train_json(src_train: dict, run: str, alpha: float, weights_sha256: str) -> dict:
    """The source's train.json plus a block saying this adapter was scaled, not trained."""
    out = dict(src_train)
    out["interpolation"] = {"source_run": run, "alpha": alpha, "method": "lora_B scaled by alpha (W + alpha * B A)",
                            "source_weights_sha256": weights_sha256}
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ladder-dir", default="ladder")
    ap.add_argument("--model", default="qwen25vl_3b")
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--alphas", nargs="+", type=float, default=DEFAULT_ALPHAS)
    a = ap.parse_args()
    from safetensors.torch import load_file, save_file

    ladder = Path(a.ladder_dir)
    root = ladder / "outputs" / "ladder" / a.model
    cdir = ladder / "configs"
    cdir.mkdir(parents=True, exist_ok=True)

    sources = {}
    for run in a.runs:
        w = root / run / "adapter" / "adapter_model.safetensors"
        tj = root / run / "train.json"
        if not w.exists() or not tj.exists():
            print(f"skip {run}: {w if not w.exists() else tj} not found (see step0_audit.py)")
            continue
        sources[run] = (w, json.loads(tj.read_text()), sha256_file(w))
    if not sources:
        raise SystemExit("no source adapters found; nothing to interpolate")

    rungs, jobs = {}, []
    for run, al, tag in job_order([r for r in a.runs if r in sources], a.alphas):
        w, src_train, sha = sources[run]
        d = root / tag / "adapter"
        d.mkdir(parents=True, exist_ok=True)
        t = load_file(str(w))
        save_file({k: v.contiguous() for k, v in scale_lora_B(t, al).items()}, str(d / "adapter_model.safetensors"))
        shutil.copy(w.parent / "adapter_config.json", d / "adapter_config.json")
        (root / tag / "train.json").write_text(json.dumps(interp_train_json(src_train, run, al, sha), indent=2) + "\n")
        rungs[tag] = int(src_train.get("n_train") or 500)
        jobs.append({"config": "configs/A3_interp.json", "rung": tag})
        print("wrote", d)

    (cdir / "A3_interp.json").write_text(json.dumps({"model": a.model, "seeds": [0], "rungs": rungs}, indent=2) + "\n")
    qp = ladder / "queue_A3.json"
    qp.write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"wrote {cdir / 'A3_interp.json'} and {len(jobs)} jobs to {qp}")
    print("run, from ladder/: py run_queue.py --jobs queue_A3.json --greedy-only")


if __name__ == "__main__":
    main()
