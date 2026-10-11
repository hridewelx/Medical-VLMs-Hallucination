"""choose_dtype and the NaN locator, on a toy model. Needs torch, not a GPU."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

torch = pytest.importorskip("torch")
from e0.model import Runner, choose_dtype


def test_choose_dtype():
    assert choose_dtype("auto", 7, False) == torch.bfloat16     # Gemma on a T4 -> bf16
    assert choose_dtype("auto", 7, True) == torch.float16       # Qwen on a T4 -> fp16
    assert choose_dtype("auto", 8, False) == torch.bfloat16
    assert choose_dtype("auto", 8, True) == torch.bfloat16
    assert choose_dtype("fp16", 8, False) == torch.float16 and choose_dtype("bf16", 7, True) == torch.bfloat16


class _Layer(torch.nn.Module):
    def __init__(self, k): super().__init__(); self.l = torch.nn.Linear(4, 4); self.k = k
    def forward(self, x): return self.l(x) * self.k
_Layer.__name__ = "ToyDecoderLayer"


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.a = _Layer(1.0); self.b = _Layer(float("inf")); self.c = _Layer(1.0); self.lm_head = torch.nn.Linear(4, 2)
    def forward(self, **kw): return self.lm_head(self.c(self.b(self.a(kw["x"]))))


def test_locate_nonfinite_finds_first_bad_layer():
    r = Runner.__new__(Runner)          # skip load(): no GPU or download needed
    r.model = _Toy()
    r.prep = lambda msgs, img: {"x": torch.randn(1, 4)}
    r.load_img = lambda it: None
    hits = r.locate_nonfinite({"image_key": "k", "question_type": "binary", "question": "q"})
    assert hits[0][0] == "b" and all(h[1] == "non-finite" for h in hits)
