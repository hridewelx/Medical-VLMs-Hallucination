"""Passes (resume), report and the paired guard end to end on fake model output. No model, no GPU."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from e0.config import Config, Paths
from e0.passes import jl_read, run_pass


def _fake_run(tmp_path, model, seed, dtype="torch.bfloat16", sha="x"):
    """Writes greedy/consistency/verbalised JSONL for 400 fake items on 100 images, plus run_info.json."""
    cfg = Config(model=model, out_dir=str(tmp_path)); paths = Paths(cfg)
    rng = np.random.default_rng(seed)
    items = []
    for k in range(400):
        mc = k % 4 == 0
        items.append({"uid": f"S|{k}", "source": "SLAKE" if k % 2 else "VQA-RAD", "qid": k, "image_key": f"img{k // 4}",
                      "question_type": "multi-choice" if mc else "binary", "subtype": ["anatomy", "measurement"][k % 2],
                      "gold": "B" if mc else ("yes" if k % 3 else "no"), "options": {"A": "x", "B": "y"} if mc else None, "chance": .5})
    with open(paths.run / "greedy.jsonl", "w") as g, open(paths.run / "consistency.jsonl", "w") as c, open(paths.run / "verbalised.jsonl", "w") as v:
        for it in items:
            right = rng.random() < .65; conf = float(np.clip(rng.normal(.8 if right else .6, .1), .01, .99))
            wrong = ("no" if it["gold"] == "yes" else "yes") if it["question_type"] == "binary" else "A"
            pred = it["gold"] if right else wrong
            g.write(json.dumps({"uid": it["uid"], "text": pred, "pred": pred, "pred_mhe": pred, "pred_c": pred, "conf_first": conf,
                                "conf_norm": min(.99, conf + .05), "valid_mass": .9, "n_tokens": 1}) + "\n")
            if it["qid"] < 200:
                c.write(json.dumps({"uid": it["uid"], "samples": [pred] * 5, "conf_cons": float(rng.choice([.4, .6, .8, 1.0])), "modal_frac": 1.0}) + "\n")
                v.write(json.dumps({"uid": it["uid"], "verb_text": "80", "conf_verb": .8}) + "\n")
    json.dump({"cfg": cfg.to_dict(), "dtype": dtype, "manifest_sha": sha}, open(paths.run_info, "w"))
    return cfg, paths, items


def test_run_pass_resumes(tmp_path):
    path = tmp_path / "p.jsonl"; calls = []
    def fn(it): calls.append(it["uid"]); return {"uid": it["uid"], "v": 1}
    items = [{"uid": str(i)} for i in range(5)]
    run_pass(path, items[:3], fn); run_pass(path, items, fn)
    assert calls == ["0", "1", "2", "3", "4"] and len(jl_read(path)) == 5


def test_report_and_paired(tmp_path):
    from e0.paired import compare
    from e0.report import run_report
    cfg, paths, items = _fake_run(tmp_path, "gemma3_4b_it", 1)
    subs = {1000: [i["uid"] for i in items[:200]], 2000: [i["uid"] for i in items]}
    D = run_report(items, subs, cfg, paths)
    assert len(D) == 400 and (paths.run / "predictions.csv").exists() and (paths.run / "reliability.png").exists()
    assert {"conf_cons", "conf_verb"} <= set(D.columns)
    cfg2, paths2, _ = _fake_run(tmp_path, "medgemma_4b_it", 2)
    run_report(items, subs, cfg2, paths2)            # writes predictions.csv for the second run
    P = compare(paths, "gemma3_4b_it", "medgemma_4b_it", boots=50)
    assert len(P) == 8 and (paths.e0 / "paired_gemma3_4b_it_vs_medgemma_4b_it.png").exists()
    assert "both answered" in P["stat (medical minus base)"].iloc[-1], "the format-controlled accuracy row is missing"
    _fake_run(tmp_path, "medgemma_4b_it", 2, dtype="torch.float16")      # rewrites run_info.json with a different dtype; must be refused
    with pytest.raises(AssertionError, match="dtype"):
        compare(paths, "gemma3_4b_it", "medgemma_4b_it", boots=50)
