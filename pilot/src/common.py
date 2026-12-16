import json, os, platform, random, sys, time
from pathlib import Path
import numpy as np
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_MODEL = "qwen25vl_3b"                                # registry key of MODEL_ID; what the pilot and every Qwen ladder run use
PROMPT = "{q}\nAnswer with a single word or short phrase."   # identical for train and eval
SEEDS = [0, 1, 2]                                            # the only seeds used anywhere in the project
# Where the language tower lives. transformers >= 4.52 nests it under model.language_model. for Qwen2.5-VL, Qwen3-VL and
# InternVL alike; model.layers. is the flat layout of older releases.
LM_PREFIXES = ("model.language_model.", "language_model.", "model.layers.")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def pick_dtype():
    """bf16 needs compute capability >= 8.0. T4 (7.5) and P100 (6.0) fall back to fp16."""
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def env_report():
    import transformers, peft, datasets
    rep = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rep.update(gpu=p.name, gpu_total_gb=round(p.total_memory / 2**30, 2),
                   compute_capability=f"{p.major}.{p.minor}",
                   chosen_dtype=str(pick_dtype()).replace("torch.", ""))
    return rep


def peak_gb():
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"[saved] {path}")


def _registry():
    """MODEL_REGISTRY from e0_medvlm/e0/config.py, imported lazily so that file stays the single source of the hf ids.
    The ladder scripts already have e0 on sys.path; run from the pilot alone, the checkout's e0_medvlm folder is added."""
    try:
        from e0.config import MODEL_REGISTRY
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e0_medvlm"))
        from e0.config import MODEL_REGISTRY
    return MODEL_REGISTRY


def resolve_model(model: str = DEFAULT_MODEL):
    """Registry entry (hf id, kind, optional call_kw) for a model key. The default model is answered from MODEL_ID, so the
    Qwen2.5-VL-3B path never depends on e0 being importable."""
    if model == DEFAULT_MODEL:
        return dict(hf=MODEL_ID, kind="qwen")
    reg = _registry()
    assert model in reg, f"unknown model {model!r}; registered: {sorted(reg)}"
    return reg[model]


def quant_kwargs(spec: dict, dtype, model_key: str = "") -> dict:
    """from_pretrained keywords for a registry entry's quantization; the same rule as e0.model.quant_kwargs, kept here so the
    default Qwen2.5-VL-3B path never imports e0. None -> {}; 'nf4' -> bitsandbytes 4-bit NF4, double quantization, compute
    in the run's dtype; anything else is refused, so a quantized key can never load silently in full precision."""
    quant = spec.get("quant")
    if quant is None:
        return {}
    if quant != "nf4":
        raise NotImplementedError(f"{model_key} requests quantization {quant!r}; only 'nf4' (bitsandbytes 4-bit) is implemented.")
    if dtype is None:
        return {"quant": "nf4"}
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)}


def load_base(max_visual_tokens: int, model: str = DEFAULT_MODEL):
    """-> (network, processor, dtype). `model` is a key of e0's MODEL_REGISTRY. kind="qwen" keeps the original Qwen2.5-VL
    loader and its min/max pixel budget; every other kind loads through AutoModelForImageTextToText, and the registry's
    call_kw (for example crop_to_patches=False, one 448 tile per image for InternVL) is kept on the processor for build_inputs."""
    spec = resolve_model(model)
    quant_kwargs(spec, None, model)              # refuses an unknown quantization before anything is loaded
    from transformers import AutoProcessor
    dtype = pick_dtype()
    q_kw = quant_kwargs(spec, dtype, model)      # {} for every non-quantized model, so their load is unchanged
    if spec["kind"] == "qwen":
        from transformers import Qwen2_5_VLForConditionalGeneration
        net = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            spec["hf"], torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0}, **q_kw)
        processor = AutoProcessor.from_pretrained(
            spec["hf"], min_pixels=16 * 28 * 28, max_pixels=max_visual_tokens * 28 * 28)
    else:
        from transformers import AutoModelForImageTextToText
        net = AutoModelForImageTextToText.from_pretrained(
            spec["hf"], dtype=dtype, attn_implementation="sdpa", device_map={"": 0}, **q_kw)
        processor = AutoProcessor.from_pretrained(spec["hf"])
    if q_kw:
        print(f"[load_base] {model}: NF4 4-bit weights (bitsandbytes, double quantization, compute {dtype}); LoRA trains on top")
    if model != DEFAULT_MODEL:
        processor.d2_kind = spec["kind"]
        processor.d2_call_kw = dict(spec.get("call_kw", {}))
        if spec["kind"] != "qwen":
            print(f"[load_base] {model}: max_visual_tokens={max_visual_tokens} is Qwen-only and is NOT applied here; "
                  f"image sizing comes from the registry call_kw {spec.get('call_kw', {})}")
    return net, processor, dtype


def load_vqarad(n_train: int, n_eval: int, seed: int):
    """Public VQA-RAD from the HF hub. Pilot only: this is NOT the frozen battery."""
    from datasets import load_dataset
    ds = load_dataset("flaviagiammarino/vqa-rad")
    for split in ("train", "test"):
        missing = {"image", "question", "answer"} - set(ds[split].column_names)
        assert not missing, f"unexpected schema, columns={ds[split].column_names}"
    train = ds["train"].shuffle(seed=seed).select(range(n_train))
    test = ds["test"]
    closed = [i for i, a in enumerate(test["answer"]) if str(a).strip().lower() in ("yes", "no")]
    random.Random(seed).shuffle(closed)
    evalset = test.select(sorted(closed[:n_eval]))
    return train, evalset


def _template_inputs(processor, user, prompt_text, img, answer):
    """Models other than Qwen2.5-VL: the model's own chat template renders the conversation. For binary-style questions the
    prompt is the same string E0's Runner feeds that model (pilot PROMPT == E0 PROMPT_BINARY; E0's multiple-choice prompt
    differs and is not what the pilot trains on). Prompt tokens are masked; the supervised span is the answer plus the
    end-of-turn token, the same span the Qwen path trains on (templates close the turn with the end token and a newline;
    the newline is dropped)."""
    kw = dict(return_tensors="pt", add_special_tokens=False, **getattr(processor, "d2_call_kw", {}))
    enc = processor(text=[prompt_text], images=[img], **kw)
    if answer is None:
        return enc
    assistant = {"role": "assistant", "content": [{"type": "text", "text": str(answer)}]}
    full_text = processor.apply_chat_template([user, assistant], tokenize=False, add_generation_prompt=False)
    assert full_text.startswith(prompt_text), \
        "chat template: the generation prompt is not a prefix of the rendered conversation, so prompt tokens cannot be masked"
    tail_text = full_text[len(prompt_text):].rstrip()
    assert tail_text.startswith(str(answer)), (
        f"chat template: the supervised text {tail_text[:40]!r} does not start with the answer {str(answer)!r}; the template "
        "inserts something between the generation prompt and the answer, so the answer would not be the first supervised token")
    full = processor(text=[prompt_text + tail_text], images=[img], **kw)
    n_prompt = enc["input_ids"].shape[1]
    assert full["input_ids"].shape[1] > n_prompt, "no answer tokens after the prompt"
    assert full["input_ids"][0, :n_prompt].equal(enc["input_ids"][0]), (
        "chat template: re-tokenizing prompt+answer changed the prompt tokens (a tokenizer merge across the prompt/answer "
        "boundary?), so position-based prompt masking would mask the wrong tokens")
    first = processor.tokenizer.decode([int(full["input_ids"][0, n_prompt])]).strip().lower()
    if "\ufffd" not in first:               # a first token that is a partial UTF-8 sequence cannot be compared as text
        assert first and str(answer).strip().lower().startswith(first), (
            f"first supervised token {first!r} does not start the answer {str(answer)!r}: check the template and the prompt masking")
    tok = processor.tokenizer
    end_ids = set(getattr(tok, "all_special_ids", []) or [])
    end_ids |= set(getattr(tok, "added_tokens_decoder", {}) or {})
    if getattr(tok, "eos_token_id", None) is not None:
        end_ids.add(tok.eos_token_id)
    last = int(full["input_ids"][0, -1])
    assert last in end_ids, (
        f"chat template: the last supervised token {tok.decode([last])!r} is not a special/end-of-turn token; the supervised "
        "span should be the answer plus the turn-closing token with the trailing newline dropped. Inspect the template before training")
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100                                # loss on the answer only
    full["labels"] = labels
    return full


def build_inputs(processor, image, question, answer=None):
    user = {"role": "user", "content": [{"type": "image"},
                                        {"type": "text", "text": PROMPT.format(q=question)}]}
    prompt_text = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    img = image.convert("RGB")
    kind = getattr(processor, "d2_kind", None)
    if kind is None:
        # Unmarked processor (not built by load_base): the legacy string-concatenation path below is Qwen2.5-VL-only.
        # Accept a genuine Qwen2.5-VL processor (the original pilot path, including test fixtures); anything else must come
        # through load_base, which sets d2_kind/d2_call_kw, rather than silently using Qwen's template and <|im_end|>.
        if type(processor).__name__ != "Qwen2_5_VLProcessor":
            raise TypeError(f"build_inputs: unmarked processor {type(processor).__name__!r}; load the model through "
                            "pilot/src/common.py load_base so d2_kind and d2_call_kw are set. Only Qwen2_5_VLProcessor "
                            "may use the legacy path without a marker.")
        kind = "qwen"
    if kind != "qwen":                                  # d2_kind is set by load_base for non-default models
        return _template_inputs(processor, user, prompt_text, img, answer)
    enc = processor(text=[prompt_text], images=[img], return_tensors="pt")
    if answer is None:
        return enc
    full = processor(text=[prompt_text + str(answer) + "<|im_end|>"], images=[img], return_tensors="pt")
    labels = full["input_ids"].clone()
    labels[:, : enc["input_ids"].shape[1]] = -100            # loss on the answer only
    full["labels"] = labels
    return full


def lm_lora_targets(model):
    """Explicit module names for the LANGUAGE model only, chosen by where they sit (LM_PREFIXES), not by what is left after
    excluding the vision tower: a bare ['gate_proj','up_proj','down_proj'] list would also hit the vision tower's MLPs, and a
    name filter written for one vision tower ("visual") misses the next one ("vision_tower")."""
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and n.endswith(suffixes) and n.startswith(LM_PREFIXES)]
    assert names, "no LoRA targets found; module naming may have changed in this transformers version"
    assert not any(("visual" in n or "vision" in n) for n in names), "a vision-tower module was selected as a LoRA target"
    return names
