"""Parsers, choice parsing, metrics. The same checks the notebook ran in cell 3, plus a few more."""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from e0.battery import build_items, make_prompt, nested_subsets, parse_choices
from e0.metrics import cluster_ci, ece
from e0.parsers import parse_binary, parse_conf, parse_mc


def test_parse_choices():
    assert parse_choices("A: Liver, B: Heart, C: Lung and Spinal Cord") == {"A": "Liver", "B": "Heart", "C": "Lung and Spinal Cord"}
    assert parse_choices("A. MRI, B. Ultrasound, C. CT, D. X-ray")["C"] == "CT"
    assert parse_choices("A) x, B) y") == {"A": "x", "B": "y"}
    assert parse_choices("A, B, C, D") is None


def test_parsers():
    assert parse_binary("Yes, it is") == "yes" and parse_binary("No.") == "no" and parse_binary("Maybe") is None
    assert parse_binary("Not clearly.") == "no" and parse_binary("") is None
    opts = {"A": "Liver", "C": "Kidneys"}
    assert parse_mc("C. Kidneys", opts) == "C" and parse_mc("kidneys", opts) == "C" and parse_mc("zzz", opts) is None
    assert math.isnan(parse_conf("unsure")) and parse_conf("85") == 0.85 and math.isnan(parse_conf("250"))


def test_metrics():
    rng = np.random.default_rng(0); n = 20000
    c = rng.uniform(0.5, 1, n); y = (rng.uniform(size=n) < c).astype(int)
    assert ece(c, y) < 0.02 and 0.30 < ece(np.full(n, .95), (rng.uniform(size=n) < .6).astype(int)) < 0.40
    demo = pd.DataFrame({"image_key": np.repeat(np.arange(50), 4), "c": rng.uniform(.5, 1, 200)})
    demo["y"] = (rng.uniform(size=200) < demo.c).astype(int)
    est, lo, hi = cluster_ci(demo, lambda d: float(d.y.mean()), B=200)
    assert lo <= est <= hi


def _raw(qid, src="SLAKE", qt="binary", answer="yes", choices=None, img="a.jpg"):
    return {"source": src, "qid": qid, "img_name": img, "question": "Q?", "hallucination_type": "type_1",
            "question_type": qt, "answer": answer, "choices": choices}


def test_build_items_rules_and_subsets():
    raw = [_raw(1), _raw(2, answer="maybe"), _raw(3, qt="multi-choice", answer="C. Kidneys", choices="A. Liver, B. Heart, C. Kidneys"),
           _raw(4, qt="multi-choice", answer="Z", choices="A: x, B: y"), _raw(5, qt="multi-choice", answer="A", choices="nonsense")]
    items, drops = build_items(raw)
    assert [i["qid"] for i in items] == [1, 3]
    assert items[1]["gold"] == "C" and abs(items[1]["chance"] - 1 / 3) < 1e-9
    assert drops == {"binary_label_not_yes_no": 1, "mc_label_not_in_choices": 1, "choices_unparsable": 1}
    assert "Options:" in make_prompt(items[1]) and make_prompt(items[0]).endswith("short phrase.")
    many = [{**i, "uid": f"u{k}", "image_key": f"img{k // 3}"} for k, i in enumerate([items[0]] * 3000)]
    s = nested_subsets(many, (1000, 2000), seed=0)
    assert set(s[1000]) <= set(s[2000]) and len(s[1000]) >= 1000 and len(s[2000]) >= 2000


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
