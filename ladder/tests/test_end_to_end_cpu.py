"""train_rung -> eval_rung -> ladder_table, run in-process on a tiny random Qwen2.5-VL on CPU (no GPU, no download).

What is real here: the pilot's own cmd_train / wrap_lora / build_inputs / lm_lora_targets, PEFT save + reload, E0's Runner
instruments, E0's frozen-battery loader and hash check (3,471 real battery items), E0's report, and the ladder scripts.
What is faked: the weights (tiny, random), the tokenizer (toy vocab), the images (generated grey/pattern PNGs), CUDA calls.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

E0_OUT = os.environ.get("E0_OUT")
PILOT = Path(__file__).resolve().parents[2] / "pilot"
pytestmark = pytest.mark.skipif(not (E0_OUT and (Path(E0_OUT) / "e0/battery_items.json").exists() and PILOT.exists()),
                                reason="needs E0_OUT (outputs folder with e0/battery_items.json + battery_subsets.json) and a sibling pilot/")

from tiny_qwen import make_tiny


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("ladder")
    e0_out = root / "e0_out"; (e0_out / "e0").mkdir(parents=True)
    for f in ("battery_items.json", "battery_subsets.json"): shutil.copy(Path(E0_OUT) / "e0" / f, e0_out / "e0" / f)
    items = json.load(open(e0_out / "e0/battery_items.json")); (root / "imgs").mkdir()
    paths = {}
    for k, key in enumerate(sorted({i["image_key"] for i in items})):       # every battery image gets a small generated file
        p = root / "imgs" / f"{k}.png"; Image.fromarray(np.full((56, 56, 3), (k * 7) % 255, np.uint8)).save(p); paths[key] = str(p)
    json.dump(paths, open(e0_out / "e0/image_paths.json", "w"))
    # a pool (as train_pool.py would write it)
    import hashlib, pool_lib as PL
    from e0.config import EXPECT_ITEMS_SHA256
    pool = root / "out/ladder/pool"; (pool / "images").mkdir(parents=True)
    with open(pool / "train_pool.jsonl", "w") as f:
        for i in range(60):
            rel = f"images/{i}.png"; Image.fromarray(np.full((56, 56, 3), (i * 13) % 255, np.uint8)).save(pool / rel)
            f.write(json.dumps({"pool_id": f"{['VQA-RAD', 'SLAKE', 'PathVQA'][i % 3]}|{i}", "source": ["VQA-RAD", "SLAKE", "PathVQA"][i % 3], "qid": str(i),
                                "question": "is there a fracture" if i % 2 else "what organ is shown", "answer": "yes" if i % 2 else "liver",
                                "image_sha": str(i), "image_dhash": "0x0", "image_path": rel}) + "\n")
    json.dump({"pool_sha256": PL.file_sha256(pool / "train_pool.jsonl"), "battery_items_sha256": EXPECT_ITEMS_SHA256}, open(pool / "pool_report.json", "w"))
    return {"root": root, "e0_out": e0_out, "out": root / "out"}


def argv(env, *more, rung="SMOKE", sets=()):
    base = ["x", "--config", str(Path(__file__).resolve().parents[1] / "configs/smoke.json"),
            "--set", f'out_dir="{env["root"] / "out"}"', "--set", f'e0_out="{env["e0_out"]}"', "--set", f'pilot_dir="{PILOT}"',
            "--set", "epochs=1", "--set", "accum=4", "--set", 'dtype="fp16"']
    for s in sets: base += ["--set", s]
    return base + ["--rung", rung, *more]


def patch_pilot(monkeypatch):
    sys.path.insert(0, str(PILOT))
    import src.cli as pc
    monkeypatch.setattr(pc, "load_base", lambda mvt: (*make_tiny(), torch.float32))
    monkeypatch.setattr(pc, "peak_gb", lambda: {"peak_allocated_gb": 0.0, "peak_reserved_gb": 0.0})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    return pc


def patch_runner(monkeypatch):
    from e0.model import Runner

    def fake_load(self):
        self.model, self.proc = make_tiny(); self.tok = self.proc.tokenizer; self.dtype = torch.float32
        self.eos = {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self.lbl = self._label_ids(["yes", "no", "A", "B", "C", "D", "E", "F"]); return self
    monkeypatch.setattr(Runner, "load", fake_load)


def test_train_rung_uses_pilot_cmd_train_and_leaves_pilot_state_alone(env, monkeypatch, capsys):
    pc = patch_pilot(monkeypatch); orig_loader, cwd = pc.load_vqarad, os.getcwd()
    monkeypatch.setattr(sys, "argv", argv(env))
    import train_rung
    train_rung.main()
    out = capsys.readouterr().out
    rd = env["out"] / "ladder/qwen25vl_3b/SMOKE"
    t = json.load(open(rd / "train.json"))
    assert "[lora] trainable params" in out and "[epoch 0] mean loss" in out, "the pilot's cmd_train did not run"   # printed by the pilot's code
    assert t["n_train"] == 12 and sum(t["composition"].values()) == 12 and t["optimizer_steps"] == 3
    assert (rd / "adapter/adapter_config.json").exists() and (rd / "adapter/adapter_model.safetensors").exists()
    assert (rd / "pilot_work/results/pilot/train_s0.json").exists()
    assert pc.load_vqarad is orig_loader and os.getcwd() == cwd, "pilot module or working directory left modified"
    assert not Path("results").exists() and not Path("runs").exists(), "pilot outputs leaked into the working directory"
    import torch as T
    assert np.isfinite(t["first_epoch_loss"]) and np.isfinite(t["last_epoch_loss"])


def test_eval_rung_partial_on_frozen_battery(env, monkeypatch, capsys):
    patch_runner(monkeypatch)
    monkeypatch.setattr(sys, "argv", argv(env, "--skip-smoke"))
    import eval_rung
    eval_rung.main()
    out = capsys.readouterr().out
    from e0.config import EXPECT_ITEMS_SHA256
    assert f"battery as loaded: 3471 items, 493 images, items_sha256 {EXPECT_ITEMS_SHA256}" in out
    assert "PARTIAL RUN: evaluating 8 of the 3471" in out and "adapter" in out and "attached" in out
    ed = env["out"] / "ladder/qwen25vl_3b/SMOKE/eval"
    ri = json.load(open(ed / "run_info.json"))
    assert ri["partial"] and ri["battery_n_full"] == 3471 and ri["battery_n_evaluated"] == 8 and ri["manifest_sha"] == EXPECT_ITEMS_SHA256
    import pandas as pd
    D = pd.read_csv(ed / "predictions.csv")
    assert len(D) == 8 and {"conf_first", "conf_norm", "valid_mass", "pred_mhe"} <= set(D.columns)
    assert (ed / "greedy.jsonl").exists() and (ed / "consistency.jsonl").exists() and (ed / "verbalised.jsonl").exists()


def test_untrained_adapter_is_refused(env, monkeypatch, tmp_path):
    """An adapter whose lora_B is all zero equals the stock model; AdapterRunner must refuse it."""
    from peft import LoraConfig, get_peft_model
    from adapter_runner import AdapterRunner
    from e0.config import Config
    model, proc = make_tiny()
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj"], task_type="CAUSAL_LM")); peft_model.save_pretrained(tmp_path / "ad")
    r = AdapterRunner.__new__(AdapterRunner); r.model = make_tiny()[0]; r.adapter_dir = tmp_path / "ad"
    with pytest.raises(AssertionError, match="lora_B"):
        r.attach_adapter()


def test_adapter_changes_outputs_relative_to_stock(env, monkeypatch):
    """The trained adapter, loaded the way eval does it, must move the logits vs the stock tiny model (else eval measures R0 again)."""
    from adapter_runner import AdapterRunner
    from e0.config import Config
    from e0.model import Runner
    patch_runner(monkeypatch)
    cfg = Config(model="qwen25vl_3b")
    items = json.load(open(env["e0_out"] / "e0/battery_items.json")); paths = json.load(open(env["e0_out"] / "e0/image_paths.json"))
    stock = Runner(cfg, paths).load(); ad = AdapterRunner(cfg, paths, env["out"] / "ladder/qwen25vl_3b/SMOKE/adapter").load()
    it = next(i for i in items if i["question_type"] == "binary")
    a, b = stock.greedy_item(it), ad.greedy_item(it)
    assert a["conf_first"] != b["conf_first"] or a["valid_mass"] != b["valid_mass"], "adapter had no effect on the output"


def test_full_battery_eval_and_table(env, monkeypatch, capsys):
    """Whole frozen battery (3,471 items, greedy only for speed), then the table with a stand-in R0 row."""
    sets = ['rungs={"SMOKE": 12, "FULL": 12}', "eval_limit=0", "run_consistency=false", "run_verbalised=false"]
    patch_pilot(monkeypatch); monkeypatch.setattr(sys, "argv", argv(env, rung="FULL", sets=sets))
    import train_rung; train_rung.main()
    patch_runner(monkeypatch); monkeypatch.setattr(sys, "argv", argv(env, "--skip-smoke", rung="FULL", sets=sets))
    import eval_rung; eval_rung.main()
    out = capsys.readouterr().out
    ed = env["out"] / "ladder/qwen25vl_3b/FULL/eval"
    ri = json.load(open(ed / "run_info.json"))
    assert not ri["partial"] and ri["battery_n_evaluated"] == 3471 and "PARTIAL" not in out
    import pandas as pd
    assert len(pd.read_csv(ed / "predictions.csv")) == 3471
    # stand-in for E0's R0 run, same layout (a real R0 comes from e0_medvlm)
    r0 = env["e0_out"] / "e0/qwen25vl_3b"; shutil.copytree(ed, r0, dirs_exist_ok=True)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(Path(__file__).resolve().parents[1] / "configs/smoke.json"), "--set", f'out_dir="{env["root"] / "out"}"',
                                      "--set", f'e0_out="{env["e0_out"]}"', "--set", f'pilot_dir="{PILOT}"', "--set", 'rungs={"SMOKE": 12, "FULL": 12}'])
    import ladder_table; ladder_table.main()
    out = capsys.readouterr().out
    T = pd.read_csv(env["out"] / "ladder/qwen25vl_3b/ladder_table.csv").set_index("rung")
    assert list(T.index) == ["R0", "FULL"], "the partial SMOKE run must be left out"
    assert "SMOKE: PARTIAL run" in out
    for c in ("examples", "loss_first_epoch", "loss_last_epoch", "sec_per_example", "peak_gpu_gib", "battery_n", "acc", "ece10", "cw_at_0_8", "format_ok", "format_ok_rate"):
        assert c in T.columns, c
    assert T.loc["FULL", "battery_n"] == 3471 and T.loc["R0", "examples"] == 0 and T.loc["FULL", "examples"] == 12


def test_run_rung_forwards_args_and_stops_on_failure(env, monkeypatch):
    import run_rung
    calls = []
    monkeypatch.setattr(run_rung.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    monkeypatch.setattr(sys, "argv", argv(env, "--skip-smoke"))
    run_rung.main()
    assert [Path(c[1]).name for c in calls] == ["train_rung.py", "eval_rung.py"]
    assert all("--rung" in c and "SMOKE" in c and "--config" in c for c in calls) and "--skip-smoke" in calls[1] and "--skip-smoke" not in calls[0]
    monkeypatch.setattr(run_rung.subprocess, "call", lambda cmd: 3)
    with pytest.raises(SystemExit):
        run_rung.main()
