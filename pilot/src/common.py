import json, os, platform, random, time
import numpy as np
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PROMPT = "{q}\nAnswer with a single word or short phrase."   # identical for train and eval
SEEDS = [0, 1, 2]                                            # the only seeds used anywhere in the project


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


def load_base(max_visual_tokens: int):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    dtype = pick_dtype()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0})
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=16 * 28 * 28, max_pixels=max_visual_tokens * 28 * 28)
    return model, processor, dtype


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


def build_inputs(processor, image, question, answer=None):
    user = {"role": "user", "content": [{"type": "image"},
                                        {"type": "text", "text": PROMPT.format(q=question)}]}
    prompt_text = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    img = image.convert("RGB")
    enc = processor(text=[prompt_text], images=[img], return_tensors="pt")
    if answer is None:
        return enc
    full = processor(text=[prompt_text + str(answer) + "<|im_end|>"], images=[img], return_tensors="pt")
    labels = full["input_ids"].clone()
    labels[:, : enc["input_ids"].shape[1]] = -100            # loss on the answer only
    full["labels"] = labels
    return full


def lm_lora_targets(model):
    """Explicit module names for the LANGUAGE model only.
    A bare ['gate_proj','up_proj','down_proj'] list would also hit the vision tower's MLPs."""
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and n.endswith(suffixes) and "visual" not in n]
    assert names, "no LoRA targets found; module naming may have changed in this transformers version"
    return names
