import sys
import types
from collections import Counter

import pytest
import torch

from m1 import hook as H
from m1.tests.fakes import YES, FakeTok, FakeVLM, batch4, hooked, plain_loss, sharpen_yes


def test_hook_adds_weight_times_row_sum_over_tokens_and_counts_rows():
    ids, labels = batch4()
    pm, fwd, stats = hooked(0.7)
    sharpen_yes(pm, 2.0)                      # yes margin +2 over the base; the no row loses 2, so its hinge is 0
    plain, out = plain_loss(pm, ids, labels), fwd(input_ids=ids, labels=labels)
    assert out.loss.item() - plain.item() == pytest.approx(0.7 * 4.0 / (2 + 3 + 2 + 2), abs=1e-5)
    assert (stats["answer_rows"], stats["first_rows"], stats["rows"], stats["micro_steps"]) == (2, 4, 9, 1)
    assert stats["by_label"] == Counter({"yes": 1, "no": 1})
    assert stats["skipped"] == Counter({"not_single_token_answer": 1, "not_in_class": 1})
    assert stats["skipped_tokens"] == Counter({"Lung": 1})
    assert stats["penalty_sum"] == pytest.approx(4.0, abs=1e-5) and stats["gap_sum"] == pytest.approx(0.0, abs=1e-5)


def test_weight_zero_is_the_plain_loss_and_gradient():
    ids, labels = batch4()
    pm, fwd, _ = hooked(0.0)
    sharpen_yes(pm)
    plain = plain_loss(pm, ids, labels)
    g_plain = torch.autograd.grad(plain, list(pm.parameters()), allow_unused=True)
    out = fwd(input_ids=ids, labels=labels)
    g_hook = torch.autograd.grad(out.loss, list(pm.parameters()), allow_unused=True)
    assert torch.equal(out.loss, plain)
    assert all((a is None and b is None) or torch.equal(a, b) for a, b in zip(g_plain, g_hook))


def test_untouched_cases_and_teacher_is_no_grad():
    ids, labels = batch4()
    pm, fwd, stats = hooked(5.0)
    sharpen_yes(pm)
    pm.eval()
    assert torch.equal(fwd(input_ids=ids, labels=labels).loss, plain_loss(pm, ids, labels))      # eval mode
    pm.train()
    assert fwd(input_ids=ids).loss is None and stats["answer_rows"] == 0                          # no labels
    open_only = torch.tensor([[-100, -100, 50, 60, 99]])
    assert torch.equal(fwd(input_ids=ids[:1], labels=open_only).loss, plain_loss(pm, ids[:1], open_only))  # no answer row
    pm.teacher_grad_flags.clear()
    out = fwd(input_ids=ids, labels=labels)
    assert pm.teacher_grad_flags == [False]
    out.loss.backward()
    assert pm.bias.grad.abs().sum() > 0


def test_dropout_guard_and_eval_teacher_with_exact_flag_restore():
    assert H.active_base_dropout(FakeVLM(0.0)) == []                         # LoRA dropout is not reported
    pm = FakeVLM(0.5)
    assert H.active_base_dropout(pm) == [["drop", 0.5]]
    ids, labels = batch4()
    pm.train()
    pm.emb.eval()                                                            # a submodule deliberately kept in eval
    _, fwd, _ = hooked(1.0, pm, eval_teacher=True)
    fwd(input_ids=ids, labels=labels)
    fwd(input_ids=ids, labels=labels)
    assert torch.equal(pm.teacher_outputs[0], pm.teacher_outputs[1])         # dropout off in the teacher
    assert pm.training and pm.drop.training and not pm.emb.training          # flags restored exactly
    pm2 = FakeVLM(0.5)
    pm2.train()
    _, fwd2, _ = hooked(1.0, pm2, eval_teacher=False)
    fwd2(input_ids=ids, labels=labels)
    fwd2(input_ids=ids, labels=labels)
    assert not torch.equal(pm2.teacher_outputs[0], pm2.teacher_outputs[1])   # without the switch the teacher is noisy


def test_install_margin_patches_wrap_lora_end_to_end(tmp_path, monkeypatch, capsys):
    pilot = tmp_path / "pilot"
    (pilot / "src").mkdir(parents=True)
    (pilot / "src" / "__init__.py").write_text("")
    (pilot / "src" / "cli.py").write_text("def wrap_lora(model, rank):\n    return model\n")
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = FakeTok
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
        monkeypatch.delitem(sys.modules, k)
    monkeypatch.setattr(sys, "path", list(sys.path))
    stats = H.install_margin(pilot, 0.5, "fake/tokenizer", "ABCD")
    from src import cli as pilot_cli
    model = pilot_cli.wrap_lora(FakeVLM(), 16)                     # what the pilot's cmd_train does
    model.train()
    sharpen_yes(model, 2.0)
    ids, labels = batch4()
    plain, out = plain_loss(model, ids, labels), model(input_ids=ids, labels=labels)
    assert out.loss.item() - plain.item() == pytest.approx(0.5 * 4.0 / 9, abs=1e-5)
    assert stats["answer_rows"] == 2 and stats["class_sizes"]["yes"] == len(YES) and stats["teacher_dropout"] == []
    assert "answer classes" in capsys.readouterr().out


def test_install_margin_switches_to_eval_teacher_when_base_dropout_exists(tmp_path, monkeypatch, capsys):
    pilot = tmp_path / "pilot"
    (pilot / "src").mkdir(parents=True)
    (pilot / "src" / "__init__.py").write_text("")
    (pilot / "src" / "cli.py").write_text("def wrap_lora(model, rank):\n    return model\n")
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = FakeTok
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
        monkeypatch.delitem(sys.modules, k)
    monkeypatch.setattr(sys, "path", list(sys.path))
    stats = H.install_margin(pilot, 0.5, "fake/tokenizer", "ABCD")
    from src import cli as pilot_cli
    model = pilot_cli.wrap_lora(FakeVLM(0.5), 16)
    model.train()
    ids, labels = batch4()
    model(input_ids=ids, labels=labels)
    model(input_ids=ids, labels=labels)
    assert stats["teacher_dropout"] == [["drop", 0.5]] and "WARNING" in capsys.readouterr().out
    assert torch.equal(model.teacher_outputs[0], model.teacher_outputs[1])
