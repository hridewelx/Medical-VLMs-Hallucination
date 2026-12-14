"""E1 evaluation path: run_e1 skip logic, e1_analysis on synthetic predictions, and eval_e1 on real OM7 items with the tiny
random Qwen2.5-VL on CPU (E0's greedy pass and report on multiple-choice-only items)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import e1_lib as E

SHA = "f" * 64
MODS = list(E.MODALITIES)


# ----------------------------------------------------------------------------- run_e1
def test_finished_requires_all_items(tmp_path, monkeypatch):
    import run_e1
    monkeypatch.setattr(E, "OUT_ROOT", tmp_path)
    d = tmp_path / "qwen25vl_3b" / "CRT"; d.mkdir(parents=True)
    assert not run_e1.finished("CRT", n=3)
    (d / "predictions.csv").write_text("x"); (d / "run_info.json").write_text("{}")
    (d / "greedy.jsonl").write_text('{"uid": 1}\n{"uid": 2}\n')
    assert not run_e1.finished("CRT", n=3)
    (d / "greedy.jsonl").write_text('{"uid": 1}\n{"uid": 2}\n{"uid": 3}\n')
    assert run_e1.finished("CRT", n=3)


def test_run_e1_dry_run_and_unknown_run(tmp_path, monkeypatch, capsys):
    import run_e1
    monkeypatch.setattr(E, "OUT_ROOT", tmp_path)
    assert run_e1.main(["--dry-run", "--only", "R0", "CRT"]) == 0
    out = capsys.readouterr().out
    assert "eval_e1.py" in out and "--rung R0" in out and "--rung CRT" in out and "--rung R2RT" not in out
    with pytest.raises(AssertionError):
        run_e1.main(["--dry-run", "--only", "R2"])            # arms are run by folder name; R2's folders are R2RT...


# ----------------------------------------------------------------------------- e1_analysis on synthetic runs
def write_run(root, run, cw, correct, subtype, sha=SHA):
    d = root / run; d.mkdir(parents=True)
    n = len(cw)
    conf = np.where(cw == 1, 0.9, 0.5)
    pd.DataFrame({"uid": [f"OM7|{i:04d}" for i in range(n)], "subtype": subtype, "conf_norm": conf,
                  "correct_c": correct}).to_csv(d / "predictions.csv", index=False)
    json.dump({"items_sha256": sha}, open(d / "run_info.json", "w"))
    pd.DataFrame([{"instrument": "token_prob_raw", "acc": 0, "mean_conf": 0, "ece10": 0, "cw@0.8": 0, "auroc": 0.5},
                  {"instrument": "token_prob_constrained", "acc": correct.mean(), "mean_conf": conf.mean(), "ece10": 0.1,
                   "cw@0.8": float(cw.mean()), "auroc": 0.7}]).to_csv(d / "report_overall.csv", index=False)


def synthetic(tmp_path, c_rate, r0_rate=0.04, drop=(), shift_mods=None):
    n = 700
    subtype = np.repeat(MODS, n // len(MODS))
    rng = np.random.default_rng(5)
    for run in E.RUN_ORDER:
        if run in drop:
            continue
        rate = c_rate if run in E.ARMS["C"] else r0_rate
        cw = (rng.random(n) < rate).astype(int)
        if shift_mods is not None and run in E.ARMS["C"]:
            cw[np.isin(subtype, shift_mods)] = 0                # C lower than R0 in these modalities
        correct = np.where(cw == 1, 0, (rng.random(n) < 0.6).astype(int))
        write_run(tmp_path, run, cw, correct, subtype)
    return n


def test_analysis_pass_when_c_rises_everywhere(tmp_path):
    import e1_analysis as A
    n = synthetic(tmp_path, c_rate=0.20)
    runs, con, by_mod, verdict, missing = A.analyse(tmp_path, SHA, n, n_boot=500)
    c = con.set_index("contrast").loc["C - R0"]
    assert verdict == "pass" and not missing and len(runs) == 19
    assert 12 < c.pooled_pts < 20 and c.lo_pts > 0 and c.positive_modalities == 7
    assert set(con.contrast) == {f"{a} - {b}" for a, b in E.CONTRASTS}
    assert list(by_mod.index) == MODS and "cw08_pct C" in by_mod and "diff_pts C - R0" in by_mod


def test_analysis_fail_and_partial(tmp_path):
    import e1_analysis as A
    n = synthetic(tmp_path / "f", c_rate=0.05)
    assert A.analyse(tmp_path / "f", SHA, n, n_boot=500)[3] == "fail"
    n = synthetic(tmp_path / "p", c_rate=0.25, shift_mods=MODS[:3])          # big rise in 4 modalities, none in 3
    _, con, _, verdict, _ = A.analyse(tmp_path / "p", SHA, n, n_boot=500)
    assert con.set_index("contrast").loc["C - R0"].positive_modalities == 4 and verdict == "partial"


def test_analysis_without_a_c_run_gives_no_verdict(tmp_path):
    import e1_analysis as A
    n = synthetic(tmp_path, c_rate=0.2, drop=("C2RT", "LSAs2"))
    runs, con, _, verdict, missing = A.analyse(tmp_path, SHA, n, n_boot=200)
    assert verdict is None and set(missing) == {"C2RT", "LSAs2"}
    assert "C - R0" not in set(con.contrast) and "R2 - R0" in set(con.contrast)


def test_analysis_refuses_other_item_sets(tmp_path):
    import e1_analysis as A
    n = synthetic(tmp_path, c_rate=0.2)
    json.dump({"items_sha256": "0" * 64}, open(tmp_path / "R0" / "run_info.json", "w"))
    with pytest.raises(AssertionError, match="frozen set"):
        A.analyse(tmp_path, SHA, n, n_boot=200)


# ----------------------------------------------------------------------------- eval_e1 on CPU
def test_eval_e1_on_real_om7_items_with_tiny_model(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import torch
    from PIL import Image
    from tiny_qwen import make_tiny
    from e0.config import Config
    from e0.model import Runner
    import eval_e1

    def fake_load(self):
        self.model, self.proc = make_tiny(); self.tok = self.proc.tokenizer; self.dtype = torch.float32
        self.eos = {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self.lbl = self._label_ids(["yes", "no", "A", "B", "C", "D", "E", "F"]); return self
    monkeypatch.setattr(Runner, "load", fake_load)

    items_all = json.load(open(E.ITEMS_JSON, encoding="utf-8"))
    assert E.items_sha256(items_all) == E.EXPECT_ITEMS_SHA256
    picks = []
    for m in MODS:                                   # one item per modality, plus a two-option item
        picks.append(next(i for i in items_all if i["subtype"] == m))
    picks.append(next(i for i in items_all if len(i["options"]) == 2))
    paths = {}
    for k, it in enumerate(picks):
        p = tmp_path / f"{k}.png"; Image.fromarray(np.full((56, 56, 3), 20 * k, np.uint8)).save(p); paths[it["image_key"]] = str(p)
    subs = {1000: [i["uid"] for i in picks]}
    cfg = Config(model="qwen25vl_3b", run_consistency=False, run_verbalised=False)
    runner = Runner(cfg, paths).load()
    out = tmp_path / "out"
    D = eval_e1.run_eval("R0", cfg, runner, None, picks, subs, E.EXPECT_ITEMS_SHA256, out)
    assert len(D) == len(picks) and set(D.question_type) == {"multi-choice"}
    assert D.pred_c.isin(["A", "B", "C", "D"]).all() and D.conf_norm.between(0, 1).all()
    two = D[D.uid == picks[-1]["uid"]].iloc[0]
    assert two.pred_c in ("A", "B")                  # constrained over the item's own options only
    info = json.load(open(out / "run_info.json"))
    assert info["partial"] and info["items_sha256"] == E.EXPECT_ITEMS_SHA256 and info["adapter"] is None
    rep = pd.read_csv(out / "report_overall.csv")
    assert "token_prob_constrained" in set(rep.instrument)
    sl = pd.read_csv(out / "report_slices.csv")
    assert set(sl[sl.slice == "subtype"].value) == set(MODS)
