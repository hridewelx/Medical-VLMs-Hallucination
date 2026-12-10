"""Run rung jobs back to back, unattended, so the GPU does not wait for you.

  py run_queue.py --jobs queue_scale.json                  # train + eval every job not yet evaluated
  py run_queue.py --jobs queue_scale.json --greedy-only    # greedy conf_norm pass only (the primary instrument)
  py run_queue.py --jobs queue_scale.json --eval-only      # re-evaluate existing adapters (e.g. add the sampling passes later)
  py run_queue.py --jobs queue_scale.json --dry-run

Jobs file: a JSON list. kind "rung" (default) calls run_rung.py; kind "draw" calls train_draw.py; kind "distill" calls train_distill.py; kind "margin" calls train_margin.py; kind "labelsmooth" calls train_labelsmooth.py.
A job may carry "extra": ["--skip-eval"] to train only (it is then skipped once its adapter weights exist).
A "rung" job may carry "extra": ["--save-epochs", "1,2,5"] to keep checkpoints of that run (needs run_rung.py/train_rung.py that accept it).
  {"config": "configs/ladder_scale.json", "rung": "R3", "seed": 0}
  {"kind": "draw", "config": "configs/ladder_scale.json", "rung": "RADC500", "draw": "draws/RADC500.json", "seed": 0}
A job with "checkpoint_epoch": N evaluates the checkpoint that train_rung.py --save-epochs wrote after epoch N of that rung
(<rung>/checkpoints/ep<N>/adapter -> <rung>/checkpoints/ep<N>/eval). It never trains; it is skipped while that checkpoint is missing.
  {"config": "configs/T2_ep10_ckpt.json", "rung": "EP10K", "seed": 0, "checkpoint_epoch": 2}

Power cuts: just run the same command again. Finished jobs are skipped; a job that was trained but not
fully evaluated resumes at evaluation only (no retraining); a job that was cut during training starts
that job's training again (the pilot trainer writes no mid-run checkpoint, so that run is lost).

A job that fails is logged and the queue moves on. Create a file named STOP next to this script to stop
cleanly between jobs. Every outcome is appended to queue_log.jsonl.

--greedy-only then a later --eval-only (without --greedy-only) relies on E0's passes being resume-safe
(E0 README, stage 5). Try that on one rung before trusting it for all of them.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import LPaths, load_config  # noqa: E402


def rung_paths(job):
    cfg = load_config(ROOT / job["config"])
    _, _, adapter, ev = LPaths(cfg).rung(job["rung"])
    if "checkpoint_epoch" in job:
        ck = Path(adapter).parent / "checkpoints" / f"ep{job['checkpoint_epoch']}"
        return ck / "adapter", ck / "eval"
    return Path(adapter), Path(ev)


def evaluated(job):
    _, ev = rung_paths(job)
    info = ev / "run_info.json"
    if not (ev / "predictions.csv").exists() or not info.exists():
        return False
    return not json.load(open(info)).get("partial", False)


def trained(job):
    """Training finished: train.json is written last, after the adapter is copied into place."""
    adapter, _ = rung_paths(job)
    return (adapter.parent / "train.json").exists() and (adapter / "adapter_model.safetensors").exists()


def train_only(job):
    """A job marked --skip-eval trains only: it is skipped once its adapter weights exist."""
    return "--skip-eval" in job.get("extra", [])


def command(job, a, eval_only=False):
    cfg = ["--config", str(ROOT / job["config"])]
    for kv in (["run_consistency=false", "run_verbalised=false"] if a.greedy_only else []):
        cfg += ["--set", kv]
    seed = ["--seed", str(job["seed"])] if "seed" in job else []
    if eval_only:
        ckpt = ["--checkpoint-epoch", str(job["checkpoint_epoch"])] if "checkpoint_epoch" in job else []
        return [sys.executable, str(ROOT / "eval_rung.py"), *cfg, "--rung", job["rung"], *seed, *ckpt, "--skip-smoke"]
    if job.get("kind", "rung") == "draw":
        return [sys.executable, str(ROOT / "train_draw.py"), *cfg, "--rung", job["rung"], "--draw", str(ROOT / job["draw"]), *seed]
    if job.get("kind", "rung") == "distill":
        return [sys.executable, str(ROOT / "train_distill.py"), *cfg, "--rung", job["rung"], *seed, *job.get("extra", [])]
    if job.get("kind", "rung") == "margin":
        return [sys.executable, str(ROOT / "train_margin.py"), *cfg, "--rung", job["rung"], *seed, *job.get("extra", [])]
    if job.get("kind", "rung") == "labelsmooth":
        return [sys.executable, str(ROOT / "train_labelsmooth.py"), *cfg, "--rung", job["rung"], *seed, *job.get("extra", [])]
    return [sys.executable, str(ROOT / "run_rung.py"), *cfg, "--rung", job["rung"], *seed, *job.get("extra", [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--greedy-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    jobs = json.load(open(ROOT / a.jobs))
    failed = []
    for job in jobs:
        ckpt = "checkpoint_epoch" in job        # evaluates an intermediate-epoch checkpoint; never trains
        tag = f"{job['rung']}{'@ep' + str(job['checkpoint_epoch']) if ckpt else ''} (seed {job.get('seed', '-')})"
        if (ROOT / "STOP").exists():
            print("STOP file found; stopping before", tag); break
        adapter, _ = rung_paths(job)
        if ckpt and not adapter.exists():
            print("skip (no checkpoint adapter):", tag); continue
        if a.eval_only:
            if not adapter.exists():
                print("skip (no adapter):", tag); continue
        elif train_only(job):
            if (adapter / "adapter_model.safetensors").exists():
                print("skip (adapter weights already present):", tag); continue
        elif evaluated(job):
            print("skip (already evaluated):", tag); continue
        resume_eval = ckpt or ((not a.eval_only) and trained(job))
        if resume_eval and not ckpt:
            print("trained but not fully evaluated: resuming at evaluation only (no retraining):", tag)
        cmd = command(job, a, eval_only=a.eval_only or resume_eval)
        print("\n>>>", tag, "\n   ", " ".join(cmd), flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=str(ROOT))
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job, "rc": rc, "minutes": round((time.time() - t0) / 60, 1),
               "greedy_only": a.greedy_only, "eval_only": a.eval_only or resume_eval}
        with open(ROOT / "queue_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if rc != 0:
            failed.append(tag); print("FAILED:", tag, "(exit %d); continuing" % rc)
    print("\nqueue finished;", "failures: " + ", ".join(failed) if failed else "no failures")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
