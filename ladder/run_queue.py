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

Train and evaluate in separate processes. train_distill.py, train_margin.py and train_labelsmooth.py train inside
their own process and, left alone, start eval_rung.py from it while the trained model is still on the GPU (the KL
patch even keeps it alive through a reference cycle). On a 16 GiB card the evaluation then failed to load once
(DISTL4s3, 14 December: CUDA out of memory). So for those kinds the queue passes --skip-eval to the trainer and starts
eval_rung.py itself after the trainer has exited, which frees all of its GPU memory. run_rung.py already runs
train_rung.py and eval_rung.py as separate processes. The trainers are unchanged, so their recorded script hashes stay
valid; run directly, they still evaluate in-process.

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


IN_PROCESS_TRAINERS = {"distill": "train_distill.py", "margin": "train_margin.py", "labelsmooth": "train_labelsmooth.py"}


def split_eval(job):
    """True when the queue must run this job's evaluation itself, in a new process, after training exits."""
    return job.get("kind", "rung") in IN_PROCESS_TRAINERS and not train_only(job) and "checkpoint_epoch" not in job


def command(job, a, eval_only=False, skip_smoke=True):
    cfg = ["--config", str(ROOT / job["config"])]
    for kv in (["run_consistency=false", "run_verbalised=false"] if a.greedy_only else []):
        cfg += ["--set", kv]
    seed = ["--seed", str(job["seed"])] if "seed" in job else []
    if eval_only:
        ckpt = ["--checkpoint-epoch", str(job["checkpoint_epoch"])] if "checkpoint_epoch" in job else []
        return [sys.executable, str(ROOT / "eval_rung.py"), *cfg, "--rung", job["rung"], *seed, *ckpt,
                *(["--skip-smoke"] if skip_smoke else [])]
    kind = job.get("kind", "rung")
    if kind == "draw":
        return [sys.executable, str(ROOT / "train_draw.py"), *cfg, "--rung", job["rung"], "--draw", str(ROOT / job["draw"]), *seed]
    if kind in IN_PROCESS_TRAINERS:
        extra = job.get("extra", [])
        skip = [] if "--skip-eval" in extra else ["--skip-eval"]      # evaluation runs after the trainer exits (main)
        return [sys.executable, str(ROOT / IN_PROCESS_TRAINERS[kind]), *cfg, "--rung", job["rung"], *seed, *skip, *extra]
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
        eval_only = a.eval_only or resume_eval
        cmd = command(job, a, eval_only=eval_only)
        # in-process trainers: train with --skip-eval, then evaluate in a new process once the trainer has exited
        then_eval = command(job, a, eval_only=True, skip_smoke=False) if (not eval_only and split_eval(job)) else None
        print("\n>>>", tag, "\n   ", " ".join(cmd), flush=True)
        if then_eval:
            print("    then, after training exits:\n   ", " ".join(then_eval), flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=str(ROOT))
        split = {}
        if then_eval:
            split = {"split_eval": True, "train_rc": rc}
            if rc == 0:
                rc = subprocess.call(then_eval, cwd=str(ROOT))
                split["eval_rc"] = rc
                if rc != 0:
                    print("evaluation failed; the trained adapter is kept. Run the same queue command again to "
                          "resume at evaluation only.", flush=True)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job, "rc": rc, "minutes": round((time.time() - t0) / 60, 1),
               "greedy_only": a.greedy_only, "eval_only": eval_only, **split}
        with open(ROOT / "queue_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if rc != 0:
            failed.append(tag); print("FAILED:", tag, "(exit %d); continuing" % rc)
    print("\nqueue finished;", "failures: " + ", ".join(failed) if failed else "no failures")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
