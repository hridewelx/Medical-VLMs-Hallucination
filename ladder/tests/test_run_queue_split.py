"""run_queue: in-process trainers (distill, margin, labelsmooth) train with --skip-eval, and the queue evaluates them in a
new process after training exits (DISTL4s3 ran out of GPU memory when the trainer started the evaluation itself)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_queue  # noqa: E402


class A:
    greedy_only = True


def test_in_process_trainers_get_skip_eval_once():
    base = {"config": "configs/x.json", "seed": 3, "rung": "DISTL4s3"}
    for kind, script in run_queue.IN_PROCESS_TRAINERS.items():
        cmd = run_queue.command({**base, "kind": kind, "extra": ["--kl-weight", "4"]}, A)
        assert Path(cmd[1]).name == script and cmd.count("--skip-eval") == 1 and cmd[-2:] == ["--kl-weight", "4"]
        cmd = run_queue.command({**base, "kind": kind, "extra": ["--skip-eval"]}, A)
        assert cmd.count("--skip-eval") == 1
    for job in ({**base}, {**base, "kind": "draw", "draw": "draws/x.json"}):
        assert "--skip-eval" not in run_queue.command(job, A)


def test_split_eval_rules():
    assert run_queue.split_eval({"kind": "distill", "rung": "D"})
    assert not run_queue.split_eval({"kind": "distill", "rung": "D", "extra": ["--skip-eval"]})   # train-only job
    assert not run_queue.split_eval({"rung": "R2"})                                               # run_rung.py splits itself
    assert not run_queue.split_eval({"kind": "draw", "rung": "X"})


def test_eval_command_keeps_smoke_only_when_asked():
    job = {"config": "configs/x.json", "seed": 3, "rung": "DISTL4s3", "kind": "distill"}
    ev = run_queue.command(job, A, eval_only=True, skip_smoke=False)
    assert Path(ev[1]).name == "eval_rung.py" and "--skip-smoke" not in ev and ev[ev.index("--seed") + 1] == "3"
    assert "--skip-smoke" in run_queue.command(job, A, eval_only=True)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """A fake ladder root: run_queue.main() reads the jobs file and writes queue_log.jsonl here; subprocess.call is faked."""
    def rung(name):
        d = tmp_path / "out" / name
        return d, d / "pilot_work", d / "adapter", d / "eval"
    monkeypatch.setattr(run_queue, "ROOT", tmp_path)
    monkeypatch.setattr(run_queue, "load_config", lambda p: object())
    monkeypatch.setattr(run_queue, "LPaths", lambda cfg: type("P", (), {"rung": staticmethod(rung)})())
    calls = []

    def run(jobs, codes, argv=("--greedy-only",)):
        (tmp_path / "q.json").write_text(json.dumps(jobs))
        it = iter(codes)
        monkeypatch.setattr(run_queue.subprocess, "call", lambda cmd, cwd=None: (calls.append(cmd), next(it))[1])
        monkeypatch.setattr(sys, "argv", ["run_queue.py", "--jobs", "q.json", *argv])
        with pytest.raises(SystemExit):
            run_queue.main()
        log = [json.loads(x) for x in (tmp_path / "queue_log.jsonl").read_text().splitlines()]
        return calls, log
    return run, rung


JOB = {"kind": "distill", "config": "configs/x.json", "rung": "DISTL4s3", "seed": 3, "extra": ["--kl-weight", "4"]}


def test_main_trains_then_evaluates_in_a_new_process(queue):
    run, _ = queue
    calls, log = run([JOB], [0, 0])
    assert [Path(c[1]).name for c in calls] == ["train_distill.py", "eval_rung.py"]
    assert "--skip-eval" in calls[0] and "--skip-smoke" not in calls[1]
    assert log[-1]["rc"] == 0 and log[-1]["split_eval"] and log[-1]["train_rc"] == 0 and log[-1]["eval_rc"] == 0


def test_main_skips_eval_when_training_fails_and_logs_eval_failure(queue):
    run, _ = queue
    calls, log = run([JOB], [1])
    assert [Path(c[1]).name for c in calls] == ["train_distill.py"] and log[-1]["rc"] == 1 and "eval_rc" not in log[-1]
    calls.clear()
    calls, log = run([JOB], [0, 1])
    assert [Path(c[1]).name for c in calls] == ["train_distill.py", "eval_rung.py"]
    assert log[-1]["rc"] == 1 and log[-1]["train_rc"] == 0 and log[-1]["eval_rc"] == 1


def test_main_resumes_a_trained_job_at_evaluation_only(queue):
    run, rung = queue
    d, _, adapter, _ = rung("DISTL4s3")
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"x")
    (d / "train.json").write_text("{}")
    calls, log = run([JOB], [0])
    assert [Path(c[1]).name for c in calls] == ["eval_rung.py"] and "--skip-smoke" in calls[0]
    assert log[-1]["eval_only"] and "split_eval" not in log[-1]
