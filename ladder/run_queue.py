"""Run a list of jobs back to back.

  py run_queue.py --jobs queue_scale.json                  # train and evaluate
  py run_queue.py --jobs queue_scale.json --greedy-only    # greedy pass only
  py run_queue.py --jobs queue_scale.json --eval-only      # re-evaluate existing adapters
  py run_queue.py --jobs queue_scale.json --dry-run

A jobs file is a JSON list. `kind` picks the script: rung (default), draw, distill, margin or labelsmooth.
  {"config": "configs/ladder_scale.json", "rung": "R3", "seed": 0}
  {"kind": "draw", "config": "configs/ladder_scale.json", "rung": "RADC500", "draw": "draws/RADC500.json", "seed": 0}
  {"config": "configs/T2_ep10_ckpt.json", "rung": "EP10K", "seed": 0, "checkpoint_epoch": 2}    # evaluates a checkpoint
`extra` passes flags on, e.g. ["--skip-eval"].

Rerun the same command after a crash: finished jobs are skipped and trained ones resume at evaluation. A file named STOP in
ladder/ stops between jobs. Outcomes go to queue_log.jsonl. Evaluation always runs in its own process, which frees the
trainer's GPU memory.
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
    """train.json is written last, so it marks finished training."""
    adapter, _ = rung_paths(job)
    return (adapter.parent / "train.json").exists() and (adapter / "adapter_model.safetensors").exists()


def train_only(job):
    """A --skip-eval job is done once its weights exist."""
    return "--skip-eval" in job.get("extra", [])


IN_PROCESS_TRAINERS = {"distill": "train_distill.py", "margin": "train_margin.py", "labelsmooth": "train_labelsmooth.py"}


def split_eval(job):
    """True when the queue must evaluate this job itself after training exits."""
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
        skip = [] if "--skip-eval" in extra else ["--skip-eval"]  # main() evaluates after the trainer exits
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
        ckpt = "checkpoint_epoch" in job  # evaluates a checkpoint, never trains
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
        # in-process trainers: evaluate in a new process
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
