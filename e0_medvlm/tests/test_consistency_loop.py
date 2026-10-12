"""cons_item draws n_samples separate samples, with different seeds, using real transformers sampling on a tiny random model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from e0.config import Config
from e0.model import Runner


class _Tok:
    def decode(self, ids, skip_special_tokens=True): return " ".join(f"t{i}" for i in ids)


def _runner(n_samples):
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    r = Runner.__new__(Runner)
    r.cfg = Config(n_samples=n_samples, max_new_tokens=6, temperature=1.0)
    r.model = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=32, n_layer=2, n_head=2, n_positions=64)).eval()
    r.model.generation_config.pad_token_id = 0
    r.tok = _Tok(); r.eos = set(); r.dtype = torch.float32
    r.prep = lambda msgs, img: {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    r.load_img = lambda it: None
    return r


ITEM = {"uid": "S|1", "question_type": "multi-choice", "question": "q", "options": {"A": "t1", "B": "t2"}, "image_key": "k"}


def _texts(r, monkeypatch):
    seen = []
    orig = r.model.generate
    def spy(**kw):
        assert kw["num_return_sequences"] == 1
        out = orig(**kw); seen.append(tuple(out.sequences[0, 3:].tolist())); return out
    monkeypatch.setattr(r.model, "generate", spy)
    res = r.cons_item(ITEM, {"S|1": {"pred": "A"}})
    return res, seen


def test_five_separate_calls_with_different_samples(monkeypatch):
    r = _runner(5)
    res, seen = _texts(r, monkeypatch)
    assert len(seen) == 5 and len(set(seen)) > 1, f"samples are all identical: {seen}"
    assert set(res) == {"uid", "samples", "conf_cons", "modal_frac"} and len(res["samples"]) == 5


def test_deterministic_for_same_seed(monkeypatch):
    a = _texts(_runner(5), monkeypatch)[1]; b = _texts(_runner(5), monkeypatch)[1]
    assert a == b


def test_n_samples_respected(monkeypatch):
    assert len(_texts(_runner(3), monkeypatch)[1]) == 3
