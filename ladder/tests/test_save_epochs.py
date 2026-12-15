"""Tests for the per-epoch checkpoint option (--save-epochs), the checkpoint evaluation (--checkpoint-epoch) and the queue jobs
that use them.

The tests that train use the tiny random Qwen2.5-VL on CPU through test_end_to_end_cpu.py's fixtures, so they need the same
E0_OUT setup and are skipped without it. The last two tests need nothing but the ladder scripts.
"""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import test_end_to_end_cpu as T
from test_end_to_end_cpu import env  # noqa: F401  (pytest fixture reused from the end-to-end tests)

SETS = ['rungs={"CK0": 12, "CK1": 12}', "epochs=3"]       # 12 examples, accum 4 (from argv()) -> 3 optimizer steps per epoch, no partial step


def train(env, monkeypatch, rung, *more):
    T.patch_pilot(monkeypatch)
    monkeypatch.setattr(sys, "argv", T.argv(env, *more, rung=rung, sets=SETS))
    import train_rung
    train_rung.main()
    return env["out"] / f"ladder/qwen25vl_3b/{rung}"


@T.pytestmark
def test_checkpoints_are_written_and_the_final_adapter_is_unchanged(env, monkeypatch):
    plain = train(env, monkeypatch, "CK0")
    ck = train(env, monkeypatch, "CK1", "--save-epochs", "1,2,3")
    t0, t1 = json.load(open(plain / "train.json")), json.load(open(ck / "train.json"))
    # default path: nothing new appears
    assert "checkpoints" not in t0 and not (plain / "checkpoints").exists()
    # option path: ep1 and ep2 are copied, the last epoch is the rung's own adapter
    got = {c["epoch"]: c for c in t1["checkpoints"]}
    assert sorted(got) == [1, 2, 3]
    assert (ck / "checkpoints/ep1/adapter/adapter_model.safetensors").exists() and (ck / "checkpoints/ep2/adapter/adapter_model.safetensors").exists()
    assert not (ck / "checkpoints/ep3").exists() and got[3]["final"] and got[3]["path"] == "adapter"
    assert (got[1]["optimizer_steps"], got[1]["pending_microbatches"]) == (3, 0) and got[2]["optimizer_steps"] == 6
    # the option must not change the training run: same losses, same final weights
    assert t0["first_epoch_loss"] == t1["first_epoch_loss"] and t0["last_epoch_loss"] == t1["last_epoch_loss"]
    w0, w1 = load_file(plain / "adapter/adapter_model.safetensors"), load_file(ck / "adapter/adapter_model.safetensors")
    assert w0.keys() == w1.keys() and all(torch.equal(w0[k], w1[k]) for k in w0), "--save-epochs changed the trained weights"
    # and the checkpoint really is an earlier state
    e1 = load_file(ck / "checkpoints/ep1/adapter/adapter_model.safetensors")
    assert any(not torch.equal(e1[k], w1[k]) for k in w1)


@T.pytestmark
def test_eval_of_a_checkpoint_writes_to_its_own_folder(env, monkeypatch):
    ck = env["out"] / "ladder/qwen25vl_3b/CK1"
    if not (ck / "checkpoints/ep1/adapter").exists():
        ck = train(env, monkeypatch, "CK1", "--save-epochs", "1,2,3")
    T.patch_runner(monkeypatch)
    monkeypatch.setattr(sys, "argv", T.argv(env, "--skip-smoke", "--checkpoint-epoch", "1", rung="CK1", sets=SETS))
    import eval_rung
    eval_rung.main()
    info = json.load(open(ck / "checkpoints/ep1/eval/run_info.json"))
    assert info["checkpoint_epoch"] == 1 and info["adapter"].replace("\\", "/").endswith("CK1/checkpoints/ep1/adapter")
    assert not (ck / "eval").exists(), "a checkpoint evaluation must not write the rung's own eval folder"
    monkeypatch.setattr(sys, "argv", T.argv(env, "--skip-smoke", "--checkpoint-epoch", "2", rung="CK0", sets=SETS))
    with pytest.raises(AssertionError, match="--save-epochs"):
        eval_rung.main()                                  # CK0 was trained without checkpoints


def test_parse_save_epochs():
    import train_rung
    assert train_rung.parse_save_epochs("", 10) is None and train_rung.parse_save_epochs(None, 10) is None
    assert train_rung.parse_save_epochs("5,1,2,5,10", 10) == [1, 2, 5, 10]
    for bad in ("0,1", "1,11", "x"):
        with pytest.raises((AssertionError, ValueError)):
            train_rung.parse_save_epochs(bad, 10)


def test_run_queue_checkpoint_and_labelsmooth_jobs(monkeypatch, tmp_path):
    import run_queue

    class A:
        greedy_only = True
    base = {"config": "configs/x.json", "seed": 1}
    cmd = run_queue.command({**base, "rung": "EP10K", "checkpoint_epoch": 2}, A, eval_only=True)
    assert Path(cmd[1]).name == "eval_rung.py" and cmd[cmd.index("--checkpoint-epoch") + 1] == "2" and "--skip-smoke" in cmd
    assert "--checkpoint-epoch" not in run_queue.command({**base, "rung": "EP10K"}, A, eval_only=True)
    cmd = run_queue.command({**base, "rung": "LSB", "kind": "labelsmooth", "extra": ["--cap", "0.7007"]}, A)
    assert Path(cmd[1]).name == "train_labelsmooth.py" and cmd[-2:] == ["--cap", "0.7007"] and "--rung" in cmd
    cmd = run_queue.command({**base, "rung": "EP10K", "extra": ["--save-epochs", "1,2,5"]}, A)
    assert Path(cmd[1]).name == "run_rung.py" and cmd[-2:] == ["--save-epochs", "1,2,5"]

    def rung(name):
        d = tmp_path / name
        return d, d / "pilot_work", d / "adapter", d / "eval"
    monkeypatch.setattr(run_queue, "load_config", lambda p: object())
    monkeypatch.setattr(run_queue, "LPaths", lambda cfg: type("P", (), {"rung": staticmethod(rung)})())
    ad, ev = run_queue.rung_paths({"config": "c", "rung": "EP10K", "checkpoint_epoch": 5})
    assert ad == tmp_path / "EP10K/checkpoints/ep5/adapter" and ev == tmp_path / "EP10K/checkpoints/ep5/eval"
    ad, ev = run_queue.rung_paths({"config": "c", "rung": "EP10K"})
    assert ad == tmp_path / "EP10K/adapter" and ev == tmp_path / "EP10K/eval"


def test_labelsmooth_wrapper_accepts_every_flag_its_queue_jobs_send(monkeypatch):
    """K's LSG jobs failed at argument parsing (14 Dec): the wrapper's own parser did not know --save-epochs, which
    train_rung.py accepts. Build each labelsmooth job's real command and run the wrapper up to its config.setup call."""
    import config
    import run_queue
    import train_labelsmooth as tls

    class A:
        greedy_only = True

    class Parsed(Exception):
        pass

    real_setup = config.setup

    def stop_after_parsing(description, extra=None, argv=None):
        raise Parsed(real_setup(description, extra, argv)[2])

    monkeypatch.setattr(config, "load_config", lambda path, sets: None)
    monkeypatch.setattr(config, "LPaths", lambda cfg: None)
    monkeypatch.setattr(config, "setup", stop_after_parsing)
    ladder = Path(__file__).resolve().parents[1]
    jobs = [j for q in sorted(ladder.glob("queue*.json")) for j in json.load(open(q)) if j.get("kind") == "labelsmooth"]
    assert any("--save-epochs" in j.get("extra", []) for j in jobs), "expected the K LSG jobs among the queues"
    for job in jobs:
        cmd = run_queue.command(job, A)
        monkeypatch.setattr(sys, "argv", cmd[1:])
        with pytest.raises(Parsed) as got:
            tls.main()
        args = got.value.args[0]
        assert args.rung == job["rung"]
        extra = job.get("extra", [])
        if "--save-epochs" in extra:
            assert args.save_epochs == extra[extra.index("--save-epochs") + 1]
        own, rest = tls.split_args(cmd[2:])
        if "--cap" in extra:
            assert own.cap == float(extra[extra.index("--cap") + 1]) and "--cap" not in rest
