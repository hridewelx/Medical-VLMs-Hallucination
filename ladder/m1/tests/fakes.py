"""Shared fakes for the m1 tests: tokenizer, PEFT-like model, small batches. Imported by every test file."""
import contextlib
import types

import torch
import torch.nn.functional as F

from m1.classes import build_answer_space
from m1.hook import make_forward, new_stats

V, END = 100, 99
YES, NO, LETTER_A = [1, 2, 3, 4, 7], [10, 11, 12, 13, 14, 16], [20, 21, 22, 23]


class FakeTok:
    """"YES" is two tokens (Y, ES), so the first-token rule excludes it; " YES" is one token and is included."""
    ENC = {"yes": [1], " yes": [2], "Yes": [3], " Yes": [4], "YES": [5, 6], " YES": [7],
           "no": [10], " no": [11], "No": [12], " No": [13], "NO": [14], " NO": [16],
           "A": [20], " A": [21], "a": [22], " a": [23], "B": [24], " B": [25], "b": [26], " b": [27],
           "C": [28], " C": [29], "c": [30], " c": [31], "D": [32], " D": [33], "d": [34], " d": [35]}
    DEC = {1: "yes", 2: " yes", 3: "Yes", 4: " Yes", 5: "Y", 6: "ES", 7: " YES", 10: "no", 11: " no", 12: "No",
           13: " No", 14: "NO", 16: " NO", 20: "A", 21: " A", 22: "a", 23: " a", 24: "B", 25: " B", 26: "b", 27: " b",
           28: "C", 29: " C", 30: "c", 31: " c", 32: "D", 33: " D", 34: "d", 35: " d", 50: "Lung", 60: " nodule",
           END: "<|im_end|>"}

    def encode(self, s, add_special_tokens=False):
        return list(self.ENC.get(s, [998]))

    def decode(self, ids):
        return "".join(self.DEC.get(int(i), f"<{int(i)}>") for i in ids)

    def convert_tokens_to_ids(self, t):
        return END if t == "<|im_end|>" else -1

    def convert_ids_to_tokens(self, i):
        return "<|im_end|>" if i == END else None

    @classmethod
    def from_pretrained(cls, name, **kw):
        return cls()


class FakeVLM(torch.nn.Module):
    """logits = base(h) + bias. disable_adapter() drops the bias, as PEFT drops the LoRA branch."""

    def __init__(self, dropout=0.0):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.base = torch.nn.Embedding(V, 6), torch.nn.Linear(6, V, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(V))
        self.drop, self.lora_dropout = torch.nn.Dropout(dropout), torch.nn.Dropout(0.05)
        self.adapter_on, self.teacher_grad_flags, self.teacher_outputs = True, [], []

    @contextlib.contextmanager
    def disable_adapter(self):
        self.adapter_on = False
        try:
            yield
        finally:
            self.adapter_on = True

    def forward(self, input_ids=None, labels=None):
        z = self.base(self.drop(self.emb(input_ids)))
        if self.adapter_on:
            z = z + self.bias
        else:
            self.teacher_grad_flags.append(torch.is_grad_enabled())
            self.teacher_outputs.append(z.detach().clone())
        out = types.SimpleNamespace(logits=z, loss=None)
        if labels is not None:
            out.loss = F.cross_entropy(z[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
        return out


def space(letters="ABCD"):
    return build_answer_space(FakeTok(), letters)


def batch4():
    """yes row, open-ended 3-token answer, one-token open answer with no class, no row."""
    ids = torch.tensor([[0, 8, 9, 3, END]] * 4)
    labels = torch.tensor([[-100, -100, -100, 3, END], [-100, -100, 50, 60, END],
                           [-100, -100, -100, 50, END], [-100, -100, -100, 12, END]])
    return ids, labels


def hooked(weight, model=None, eval_teacher=False):
    pm, sp = model or FakeVLM(), space()
    stats = new_stats(sp)
    return pm, make_forward(pm, pm.forward, weight, sp, stats, eval_teacher), stats


def sharpen_yes(pm, delta=2.0):
    with torch.no_grad():
        pm.bias[YES] += delta


def plain_loss(pm, ids, labels):
    return FakeVLM.forward(pm, input_ids=ids, labels=labels).loss
