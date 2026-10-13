"""Locate the battery's images on disk, fetch SLAKE if needed, hash them."""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def find_images(cfg, paths):
    roots = [str(paths.slake), str(paths.vqarad)] + list(cfg.extra_image_roots)
    two, base = {}, {}
    for r in roots:
        for d, _, fs in os.walk(r):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    p = os.path.join(d, f); base.setdefault(f, p)
                    two.setdefault(os.path.basename(d) + "/" + f, p)
    return two, base


def try_fetch_slake(paths):
    try:
        import zipfile
        from huggingface_hub import hf_hub_download
        zp = hf_hub_download("BoKelvin/SLAKE", "imgs.zip", repo_type="dataset")
        zipfile.ZipFile(zp).extractall(paths.slake); print("SLAKE images extracted")
    except Exception as e:
        print("Could not fetch SLAKE from the hub:", repr(e)[:200], "\n-> set extra_image_roots to a folder with the xmlab* images.")


def dhash(img, n=8):
    g = np.asarray(img.convert("L").resize((n + 1, n)), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)


def locate_images(items, man, cfg, paths):
    """Writes image_paths.json and battery_images.json. Raises if images are missing and cfg.require_full_images."""
    two, base = find_images(cfg, paths)
    if not any(k.startswith("xmlab") for k in two):
        try_fetch_slake(paths); two, base = find_images(cfg, paths)
    img_path, missing = {}, collections.Counter()
    for it in items:
        p = two.get(it["img_name"]) if it["source"] == "SLAKE" else base.get(it["img_name"])
        if p: img_path[it["image_key"]] = p
        else: missing[it["source"]] += 1
    print(f"images found: {len(img_path)}/{man['n_images']} | items with a missing image: {dict(missing)}")
    if missing and cfg.require_full_images:
        raise RuntimeError("Missing images. SLAKE images go in data/slake (xmlab* folders) or let the hub download work. "
                           "VQA-RAD images go in data/vqarad (synpic*.jpg). Then rerun scripts/03_find_images.py.")
    hashes = {}
    for k, p in img_path.items():
        with open(p, "rb") as f: raw_bytes = f.read()
        hashes[k] = {"sha256": hashlib.sha256(raw_bytes).hexdigest(), "dhash": hex(int(dhash(Image.open(p)), 2))}
    json.dump(img_path, open(paths.image_paths, "w"))
    json.dump(hashes, open(paths.image_hashes, "w"))
    print("image hashes saved:", len(hashes))
    return img_path


def read_image_paths(paths):
    assert paths.image_paths.exists(), f"{paths.image_paths} not found. Run scripts/03_find_images.py first."
    raw = json.load(open(paths.image_paths))
    if not raw:
        return {}
    root = paths.image_paths.resolve().parent.parent.parent      # outputs/e0/image_paths.json -> repo dir
    out = {}
    for k, p in raw.items():
        q = Path(p)
        out[k] = str(q if q.is_absolute() else (root / q).resolve())
    return out
