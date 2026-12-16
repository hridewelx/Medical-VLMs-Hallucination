"""Offline CPU tests for the D2 model-aware pilot patch and the label-smoothing wiring. No GPU, no downloads.

Covers lm_lora_targets (language-tower-only selection, layout variants, the 28x7=196 / 36x7=252 arithmetic),
_template_inputs (supervised span = answer + end-of-turn, and the guards against template/tokenizer divergence),
build_inputs dispatch (legacy Qwen path, d2_kind path with call_kw, refusal of unmarked non-Qwen processors),
the quantization rule of both loaders (NF4 path and refusal of anything else), early model-key validation in ladder/config.py, and train_labelsmooth's
resolve_smoothing plus target_masses agreement with the analysis_code copy that produced the committed Qwen LSA runs.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from PIL import Image

from src import common as pilot_common          # conftest.py puts pilot/ on sys.path
import train_labelsmooth as tls                 # ladder/ copy (the model-aware one)


# ---------- synthetic models for lm_lora_targets ----------

def _add(root, path):
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        children = dict(cur.named_children())
        if p not in children:
            cur.add_module(p, nn.Module())
            children = dict(cur.named_children())
        cur = children[p]
    cur.add_module(parts[-1], nn.Linear(2, 2))


def make_fake_vlm(n_layers, layout="model.language_model."):
    """Language tower under `layout` + a vision tower with the same projection names but a non-LM prefix."""
    root = nn.Module()
    for i in range(n_layers):
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _add(root, f"{layout}layers.{i}.self_attn.{s}")
            _add(root, f"model.visual.blocks.{i}.attn.{s}")
            _add(root, f"model.vision_tower.blocks.{i}.attn.{s}")
        for s in ("gate_proj", "up_proj", "down_proj"):
            _add(root, f"{layout}layers.{i}.mlp.{s}")
            _add(root, f"model.visual.blocks.{i}.mlp.{s}")
    return root


@pytest.mark.parametrize("n_layers,expected", [(2, 14), (28, 196), (36, 252)])
def test_lm_lora_targets_language_tower_only(n_layers, expected):
    names = pilot_common.lm_lora_targets(make_fake_vlm(n_layers))
    assert len(names) == expected, "7 projections x n_layers; vision towers must not be selected"
    assert all(n.startswith(pilot_common.LM_PREFIXES) for n in names)
    assert not any("visual" in n or "vision" in n for n in names)


@pytest.mark.parametrize("layout", ["model.language_model.", "language_model.", "model."])
def test_lm_lora_targets_layout_variants(layout):
    names = pilot_common.lm_lora_targets(make_fake_vlm(2, layout=layout))
    assert len(names) == 14 and all(f"{layout}layers." in n for n in names)


def test_lm_lora_targets_guard_fires_on_vision_inside_lm_prefix():
    model = make_fake_vlm(1)
    _add(model, "model.language_model.layers.0.vision.q_proj")
    with pytest.raises(AssertionError, match="vision-tower"):
        pilot_common.lm_lora_targets(model)


# ---------- fake non-Qwen processor for _template_inputs / build_inputs ----------

class CharTokenizer:
    """One token per character; \\x05 is the end-of-turn special token. A ':y' entry simulates a BPE merge."""

    def __init__(self):
        self.vocab, self.inv = {"\x05": 0}, {0: "\x05"}
        self.eos_token_id = 0
        self.all_special_ids = [0]
        self.added_tokens_decoder = {}

    def _id(self, s):
        if s not in self.vocab:
            i = len(self.vocab)
            self.vocab[s], self.inv[i] = i, s
        return self.vocab[s]

    def encode_text(self, text, merge_boundary=False):
        ids, i = [], 0
        while i < len(text):
            if merge_boundary and text[i:i + 2] == ":y":
                ids.append(self._id(":y")); i += 2
            else:
                ids.append(self._id(text[i])); i += 1
        return ids

    def decode(self, ids):
        return "".join(self.inv[int(i)] for i in ids)


class FakeProcessor:
    """prompt = 'USER: {q} ASSISTANT:'; conversation = prompt + answer + end token + newline (like HF chat templates)."""

    def __init__(self, merge_boundary=False, plain_tail=False, answer_marker=""):
        self.tokenizer = CharTokenizer()
        self.merge_boundary, self.plain_tail, self.answer_marker = merge_boundary, plain_tail, answer_marker
        self.d2_kind = "auto"
        self.d2_call_kw = {"crop_to_patches": False}
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        q = next(c["text"] for c in messages[0]["content"] if c["type"] == "text")
        prompt = f"USER: {q} ASSISTANT:"
        if add_generation_prompt:
            return prompt
        answer = messages[1]["content"][0]["text"]
        tail = "END\n" if self.plain_tail else "\x05\n"
        return prompt + self.answer_marker + answer + tail

    def __call__(self, text, images=None, return_tensors="pt", add_special_tokens=False, **kw):
        self.calls.append(kw)
        ids = self.tokenizer.encode_text(text[0], merge_boundary=self.merge_boundary)
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _img():
    return Image.new("RGB", (8, 8), "gray")


def test_template_inputs_supervises_answer_plus_end_token_only():
    proc = FakeProcessor()
    out = pilot_common.build_inputs(proc, _img(), "is there a fracture", "yes")
    ids, labels = out["input_ids"][0], out["labels"][0]
    supervised = ids[labels != -100].tolist()
    assert proc.tokenizer.decode(supervised) == "yes\x05", "answer + end-of-turn, trailing newline dropped"
    n_prompt = len(proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pilot_common.PROMPT.format(q="is there a fracture")}]}],
        tokenize=False, add_generation_prompt=True))
    assert (labels[:n_prompt] == -100).all() and len(supervised) == len(ids) - n_prompt
    assert len(proc.calls) == 2 and all(c.get("crop_to_patches") is False for c in proc.calls), "d2_call_kw must reach the processor"
    no_answer = pilot_common.build_inputs(proc, _img(), "is there a fracture")
    assert "labels" not in no_answer


def test_template_inputs_rejects_token_level_prompt_divergence():
    with pytest.raises(AssertionError, match="changed the prompt tokens"):
        pilot_common.build_inputs(FakeProcessor(merge_boundary=True), _img(), "q", "yes")


def test_template_inputs_rejects_non_special_supervised_tail():
    with pytest.raises(AssertionError, match="end-of-turn"):
        pilot_common.build_inputs(FakeProcessor(plain_tail=True), _img(), "q", "yes")


def test_template_inputs_rejects_marker_before_answer():
    with pytest.raises(AssertionError, match="does not start with the answer"):
        pilot_common.build_inputs(FakeProcessor(answer_marker=">>"), _img(), "q", "yes")


def test_build_inputs_refuses_unmarked_non_qwen_processor():
    proc = FakeProcessor()
    del proc.d2_kind                            # built outside load_base: no provenance marker
    with pytest.raises(TypeError, match="load_base"):
        pilot_common.build_inputs(proc, _img(), "q", "yes")


def _tiny_qwen_processor():
    from tiny_qwen import CHAT_TEMPLATE, make_tokenizer
    from transformers import Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor
    return Qwen2_5_VLProcessor(image_processor=Qwen2VLImageProcessor(min_pixels=16 * 28 * 28, max_pixels=16 * 28 * 28),
                               tokenizer=make_tokenizer(), video_processor=Qwen2VLVideoProcessor(), chat_template=CHAT_TEMPLATE)


def test_build_inputs_unmarked_real_qwen_processor_keeps_legacy_path():
    proc = _tiny_qwen_processor()               # no d2_kind: the original pilot/test-fixture situation
    out = pilot_common.build_inputs(proc, Image.new("RGB", (64, 64), "gray"), "is there a fracture", "yes")
    labels = out["labels"][0]
    assert (labels == -100).sum() > 0
    supervised = out["input_ids"][0][labels != -100].tolist()
    assert supervised[-1] == proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), "legacy span: answer + <|im_end|>"


# ---------- loader guards ----------

def test_quant_kwargs_rule_is_the_same_in_both_loaders():
    """None -> {} (the unchanged full-precision load); 'nf4' -> a 4-bit NF4 config with double quantization and compute in
    the run's dtype; any other value is refused. The pilot keeps its own copy so the 3B path never imports e0."""
    from e0.model import quant_kwargs as e0_q
    for q in (e0_q, pilot_common.quant_kwargs):
        assert q({"hf": "x"}, torch.bfloat16) == {}
        cfg = q({"hf": "x", "quant": "nf4"}, torch.bfloat16)["quantization_config"]
        assert cfg.load_in_4bit and cfg.bnb_4bit_quant_type == "nf4" and cfg.bnb_4bit_use_double_quant
        assert cfg.bnb_4bit_compute_dtype == torch.bfloat16
        with pytest.raises(NotImplementedError, match="quant"):
            q({"hf": "x", "quant": "int8"}, torch.bfloat16, "k")


def test_pilot_load_base_refuses_an_unknown_quantization(monkeypatch):
    monkeypatch.setattr(pilot_common, "resolve_model", lambda m: {"hf": "x", "kind": "qwen", "quant": "int8"})
    with pytest.raises(NotImplementedError, match="quant"):
        pilot_common.load_base(256, model="qwen25vl_7b_nf4")


def test_pilot_load_base_passes_the_nf4_config_for_the_7b_key(monkeypatch):
    import transformers
    seen = {}

    def fake_model(hf, **kw):
        seen["model"] = (hf, kw)
        return SimpleNamespace()

    def fake_proc(hf, **kw):
        seen["proc"] = (hf, kw)
        return SimpleNamespace()

    monkeypatch.setattr(pilot_common, "pick_dtype", lambda: torch.bfloat16)
    monkeypatch.setattr(transformers.Qwen2_5_VLForConditionalGeneration, "from_pretrained", staticmethod(fake_model))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(fake_proc))
    net, proc, dtype = pilot_common.load_base(256, model="qwen25vl_7b_nf4")
    hf, kw = seen["model"]
    assert hf == "Qwen/Qwen2.5-VL-7B-Instruct" and dtype == torch.bfloat16
    assert kw["quantization_config"].load_in_4bit and kw["torch_dtype"] == torch.bfloat16
    assert seen["proc"][1]["max_pixels"] == 256 * 28 * 28          # same visual budget as the 3B ladder
    assert proc.d2_kind == "qwen"


def test_e0_runner_refuses_an_unknown_quantization():
    from e0.config import Config
    from e0.model import Runner
    r = Runner(Config(model="qwen25vl_7b_nf4"), {})
    r.spec = dict(r.spec, quant="int8")
    with pytest.raises(NotImplementedError, match="quant"):
        r.load()


def test_ladder_config_validates_model_key_early():
    from config import LadderConfig
    with pytest.raises(AssertionError, match="unknown model"):
        LadderConfig(model="internvl35_typo").validate()
    LadderConfig(model="internvl35_2b").validate()      # registered D2 key, no GPU needed


# ---------- label smoothing ----------

def test_resolve_smoothing_qwen_defaults():
    sm = tls.resolve_smoothing("qwen25vl_3b")
    assert sm["cap"] == 0.7755 and sm["cap_source"] == "registry"
    assert isinstance(sm["tokenizer"], str) and sm["tokenizer"] == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert sm["tokenizer_source"] == "registry" and sm["model_hf"] == "Qwen/Qwen2.5-VL-3B-Instruct"


def test_resolve_smoothing_d2_cap_is_the_derived_one_and_not_qwens():
    # InternVL's cap is derived from its own base (base_gold_prob.py on 253 items, p_bar 0.6248), so the registry has it.
    # What must stay true is that it is not Qwen's number and that a --cap still overrides the registry.
    sm = tls.resolve_smoothing("internvl35_2b")
    assert sm["cap"] == pytest.approx(0.8124) and sm["cap_source"] == "registry"
    assert sm["cap"] != tls.resolve_smoothing("qwen25vl_3b")["cap"], "InternVL must not borrow Qwen's cap"
    sm = tls.resolve_smoothing("internvl35_2b", cap=0.8)
    assert sm["cap"] == 0.8 and sm["cap_source"] == "cli"
    assert sm["tokenizer"] == "OpenGVLab/InternVL3_5-2B-HF" and sm["tokenizer_source"] == "registry"


def test_resolve_smoothing_unregistered_model_needs_cap_and_tokenizer():
    with pytest.raises(ValueError, match="--tokenizer"):
        tls.resolve_smoothing("mystery", cap=0.8)
    with pytest.raises(ValueError, match="no cap registered"):
        tls.resolve_smoothing("mystery", tokenizer="x/y")
    sm = tls.resolve_smoothing("mystery", cap=0.8, tokenizer="x/y")
    assert sm["tokenizer"] == "x/y" and sm["tokenizer_source"] == "cli" and sm["model_hf"] is None


def test_resolve_smoothing_cli_tokenizer_override():
    sm = tls.resolve_smoothing("qwen25vl_3b", tokenizer="local/tok")
    assert sm["tokenizer"] == "local/tok" and sm["tokenizer_source"] == "cli" and sm["cap"] == 0.7755


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5])
def test_resolve_smoothing_rejects_out_of_range_cap(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        tls.resolve_smoothing("qwen25vl_3b", cap=bad)


def test_target_masses_matches_analysis_code_copy():
    old_path = Path(__file__).resolve().parents[2] / "analysis_code" / "train_labelsmooth.py"
    spec = importlib.util.spec_from_file_location("analysis_train_labelsmooth", old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    yes, no, letters = {1, 2}, {3, 4}, {10, 11, 12, 13}
    for gold in (1, 2, 3, 10, 99):
        for c in (0.7755, 0.6):
            assert tls.target_masses(gold, yes, no, letters, c) == old.target_masses(gold, yes, no, letters, c)
    m = tls.target_masses(1, yes, no, letters, 0.7755)
    assert m[1] == pytest.approx(0.7755) and sum(m.values()) == pytest.approx(1.0)
    assert tls.target_masses(99, yes, no, letters, 0.7755) is None
