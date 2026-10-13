"""Download the public train splits. Each loader yields records: source, qid, question, answer, img_bytes.
Needs `datasets` (already a pilot dependency) and Hugging Face access."""
from __future__ import annotations

import json
import zipfile


def _hf_qa(repo, source, split="train"):
    from datasets import Image as HFImage, load_dataset
    ds = load_dataset(repo, split=split).cast_column("image", HFImage(decode=False))
    for i, ex in enumerate(ds):
        img = ex["image"]
        b = img.get("bytes") or (open(img["path"], "rb").read() if img.get("path") else None)
        assert b, f"{repo} row {i} has no image bytes"
        yield {"source": source, "qid": f"{split}-{i}", "question": ex["question"], "answer": str(ex["answer"]), "img_bytes": b}


def vqa_rad_train():  return _hf_qa("flaviagiammarino/vqa-rad", "VQA-RAD")      # 1793 QA on 313 images
def pathvqa_train():  return _hf_qa("flaviagiammarino/path-vqa", "PathVQA")


def slake_train():
    """SLAKE train split, English questions. Images come from imgs.zip, the same file E0 uses for the battery."""
    from huggingface_hub import hf_hub_download
    tj = hf_hub_download("BoKelvin/SLAKE", "train.json", repo_type="dataset")
    zp = hf_hub_download("BoKelvin/SLAKE", "imgs.zip", repo_type="dataset")
    z = zipfile.ZipFile(zp); names = set(z.namelist())
    for ex in json.load(open(tj, encoding="utf-8")):
        if ex.get("q_lang", "en") != "en": continue
        member = next((m for m in (f"imgs/{ex['img_name']}", ex["img_name"]) if m in names), None)
        assert member, f"SLAKE image {ex['img_name']} not found in imgs.zip"
        yield {"source": "SLAKE", "qid": f"train-{ex['qid']}", "question": ex["question"], "answer": str(ex["answer"]), "img_bytes": z.read(member)}


LOADERS = {"vqa_rad": vqa_rad_train, "slake": slake_train, "pathvqa": pathvqa_train}
