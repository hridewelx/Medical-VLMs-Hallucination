"""Offline CPU tests for the open-ended test (oe_lib.py, eval_oe.py). No GPU, no download, no real model output."""
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import eval_oe as V
import oe_lib as L
from tiny_qwen import make_tiny

Q = "What is shown?"


@pytest.mark.parametrize("a,b,q", [
    ("X-Ray", "The image is a radiograph.", Q), ("CT", "computed tomography", Q), ("Transverse Plane", "axial", Q), ("2", "Two", "How many kidneys?"),
    ("Right Lung, Left", "left and right lung", Q), ("Gray", "grey.", Q), ("Large Bowel", "colon", Q), ("Lungs", "lung", Q), ("Cardiomega", "Cardiomegaly", Q),
    ("right upper lobe", "RUL", Q), ("r frontal lobe", "right frontal lobe", Q), ("both", "bilateral", Q), ("4th ventricle", "fourth ventricle", Q),
    ("Right", "The liver is on the right side", "Where is the liver?"), ("Brain Edema, Brain Tumor", "tumor and edema", "What brain diseases?")])
def test_same_meaning_scores_right(a, b, q):
    assert L.score(b, a, q)["strict"] == 1 and L.score(a, b, q)["strict"] == 1


@pytest.mark.parametrize("a,b,q", [
    ("Left Lung, Lower Right", "Right Lung, Lower Left", Q), ("Left Lung", "Right Lung", Q), ("Upper Left Lobe", "Lower Left Lobe", Q), ("2", "1", Q),
    ("CT", "MRI", Q), ("Large Bowel", "Small Bowel", Q), ("Lung", "", Q), ("normal", "decreased", "Is it normal or decreased?"),
    ("Heart", "heart and lung", "Which is abnormal, heart or lung?"), ("Non-enhancing tumor", "Enhancing tumor", Q)])
def test_different_meaning_scores_wrong(a, b, q):
    assert L.score(b, a, q)["strict"] == 0


def test_lenient_accepts_partial_answers_but_not_lists_of_guesses():
    assert L.score("lung", "lower left lung", Q)["lenient"] == 1 and L.score("lung", "lower left lung", Q)["strict"] == 0
    assert L.score("lung heart liver spleen kidney brain", "lung", Q)["lenient"] == 0
    assert L.score("right lung", "left lung", Q)["lenient"] == 0


def test_agreement_ignores_wording_but_not_meaning():
    assert L.agreement("Chest", ["chest.", "The chest", "thorax", "Abdomen"], Q) == 0.75
    assert L.agreement("...", ["..."], Q) == 0.0 and L.agreement("Chest", ["chest"] * 8 + ["Head"] * 2, Q) >= L.TAU


def test_reference_filter():
    assert L.keep_reference("right upper lobe") and not any(L.keep_reference(x) for x in ("Yes", "not sure", "Maybe", "", "a b c d"))


def test_registered_items_rebuild_from_ids():
    if not (L.ID_FILE.exists() and L.SLAKE.exists()):
        pytest.skip("item list or SLAKE copy not available")
    reg = json.load(open(L.ID_FILE)); assert reg["n"] == len(reg["uids"]) == len(set(reg["uids"]))
    slake = L.build_slake(); assert [i["uid"] for i in slake] == [u for u in reg["uids"] if u.startswith("slake|")]
    assert all(L.answer_key(i["gold"], i["question"]) and L.score("The " + i["gold"] + ".", i["gold"], i["question"])["strict"] for i in slake)


@pytest.fixture(scope="module")
def runner():
    from e0.model import Runner
    model, proc = make_tiny(0); r = Runner.__new__(Runner)
    r.model, r.proc, r.tok, r.spec, r.dtype = model, proc, proc.tokenizer, {"call_kw": {}}, torch.float32
    r.eos = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    return r


def test_answers_sampling_and_resume(runner, tmp_path):
    img = tmp_path / "a.png"; Image.new("RGB", (64, 64), "gray").save(img)
    items = [{"uid": f"slake|x|{i}", "path": str(img), "question": q} for i, q in enumerate(["what organ is shown", "is there a fracture"])]
    a, b = V.answer_item(runner, items[0], n=6), V.answer_item(runner, items[0], n=6)
    assert a == b and len(a["samples"]) == 6 and a["logprob"] <= 0 and len(set(a["samples"])) > 1         # seeded per item; samples differ
    assert V.sample_seed("u1") != V.sample_seed("u2")
    # the sequence probability equals an independent teacher-forced pass over the same answer
    from e0.battery import PROMPT_BINARY
    enc = runner.prep([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_BINARY.format(q=items[0]["question"])}]}], Image.open(img).convert("RGB"))
    with torch.no_grad():
        out = runner.model.generate(**enc, max_new_tokens=L.MAX_NEW_TOKENS, do_sample=False); k = enc["input_ids"].shape[1]; n = min(a["n_tokens"] + 1, out.shape[1] - k)
        full = dict(enc, input_ids=out[:, : k + n], attention_mask=torch.ones_like(out[:, : k + n]))
        if "mm_token_type_ids" in full:
            full["mm_token_type_ids"] = torch.nn.functional.pad(full["mm_token_type_ids"], (0, n))
        lp = torch.log_softmax(runner.model(**full).logits[0].float(), -1); ref = sum(float(lp[k - 1 + t, out[0, k + t]]) for t in range(n))
    assert abs(ref - a["logprob"]) < 1e-2
    assert V.run(runner, items[:1], tmp_path / "R0") == 1 and V.run(runner, items, tmp_path / "R0") == 1 and V.run(runner, items, tmp_path / "R0") == 0
    assert [json.loads(l)["uid"] for l in open(tmp_path / "R0" / "answers.jsonl", encoding="utf-8")] == [i["uid"] for i in items]
