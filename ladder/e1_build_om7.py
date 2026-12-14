"""E1: draw and deduplicate OM7-1400 from the open-access OmniMedVQA zip (PREREG_NOTE_E1_OM7.md, sections 2 to 5).

  py e1_build_om7.py                 # verify the zip, draw, extract the candidates, deduplicate, write ladder/e1/
  py e1_build_om7.py --extract-only  # on another machine: extract the images of the committed om7_items.json

CPU by default; CLIP uses the GPU if one is free (--device cpu forces CPU). Reads data/omnimedvqa/OmniMedVQA.zip without
unpacking it, and writes only the 1,680 candidate images to data/omnimedvqa/extract/ (git-ignored).

Writes ladder/e1/om7_items.json, om7_subsets.json, om7_manifest.json and om7_candidates.csv. It refuses to overwrite an existing
om7_items.json unless --force is given, because that file is frozen once its hash is registered.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_lib as E

E0_DIR = E.REPO / "e0_medvlm"
POOL_IMAGES = E.ROOT / "outputs" / "ladder" / "pool" / "images"
SLAKE_DIR = E0_DIR / "data" / "slake" / "imgs"
VQARAD_DIR = E0_DIR / "data" / "vqarad"
BATTERY_IMAGE_PATHS = E0_DIR / "outputs" / "e0" / "image_paths.json"
# Items per modality after the exclusions, as tallied in the note (section 3). A mismatch means a different zip or code.
EXPECT_POOL = {"CT": 15610, "MRI": 31877, "X-ray": 6057, "ultrasound": 10991, "fundus": 5398, "dermoscopy": 6679, "OCT": 4646}


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def check_zip(zp):
    assert zp.exists(), f"{zp} not found. Download it first (PREREG_NOTE_E1_OM7.md, section 2)."
    assert zp.stat().st_size == E.ZIP_SIZE, f"{zp}: size {zp.stat().st_size}, expected {E.ZIP_SIZE}"
    print("hashing the zip (about 20 s) ...")
    sha = sha256_file(zp)
    assert sha == E.ZIP_SHA256, f"{zp}: sha256 {sha}, expected {E.ZIP_SHA256}"
    print("zip ok:", sha)


def read_records(zf):
    recs = []
    for n in sorted(x for x in zf.namelist() if x.startswith(E.QA_DIR) and x.endswith(".json")):
        recs += json.loads(zf.read(n))
    return recs


def open_rgb(data: bytes):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    return im.convert("RGB")


def reference_files():
    """Section 4: training-pool images, all SLAKE source images, all VQA-RAD images. Byte-identical files counted once.

    Also checks that every battery image is covered (by sha256)."""
    files = sorted(POOL_IMAGES.glob("*")) + sorted(SLAKE_DIR.glob("*/source.jpg")) + sorted(VQARAD_DIR.glob("*.jpg"))
    counts = {"pool": len(list(POOL_IMAGES.glob("*"))), "slake": len(list(SLAKE_DIR.glob("*/source.jpg"))),
              "vqarad": len(list(VQARAD_DIR.glob("*.jpg")))}
    assert counts == {"pool": 2801, "slake": 642, "vqarad": 315}, f"reference folders changed: {counts}"
    by_sha = {}
    for p in files:
        by_sha.setdefault(sha256_file(p), p)
    battery = json.load(open(BATTERY_IMAGE_PATHS))
    bat_sha = {sha256_file(E0_DIR / p) for p in battery.values()}
    uncovered = bat_sha - set(by_sha)
    assert not uncovered, f"{len(uncovered)} battery images are not in the reference set"
    counts.update(unique=len(by_sha), battery_images=len(battery), battery_covered=len(bat_sha))
    return [by_sha[k] for k in sorted(by_sha)], counts


def load_clip(device):
    from transformers import CLIPImageProcessor, CLIPModel
    model = CLIPModel.from_pretrained(E.CLIP_ID, revision=E.CLIP_REVISION, local_files_only=True).to(device).eval()
    proc = CLIPImageProcessor.from_pretrained(E.CLIP_ID, revision=E.CLIP_REVISION, local_files_only=True)
    return model, proc


def features(paths, model, proc, device, bs=64):
    """pHash and L2-normalised CLIP image embedding of every file, in batches so that only bs images are open at once."""
    import torch
    from PIL import Image
    ph, emb = [], []
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
            ph += [E.phash(im) for im in ims]
            f = model.get_image_features(**proc(images=ims, return_tensors="pt").to(device))
            f = f if isinstance(f, torch.Tensor) else f.pooler_output     # transformers 5 returns an output object
            emb.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
            print(f"  features {min(i + bs, len(paths))}/{len(paths)}", end="\r")
    print()
    return np.array(ph, dtype=np.uint64), np.concatenate(emb)


def extract(zf, rel_paths, root):
    for rp in rel_paths:
        dst = Path(root) / (E.ZIP_PREFIX + rp)
        data = zf.read(E.ZIP_PREFIX + rp)
        if not dst.exists() or dst.stat().st_size != len(data):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None, help="cuda or cpu for CLIP (default: cuda if available)")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing om7_items.json")
    a = ap.parse_args()
    sys.path.insert(0, str(E0_DIR))                     # e0.battery for the prompt and the hash
    import zipfile

    zf = zipfile.ZipFile(E.ZIP_PATH)
    if a.extract_only:
        items = json.load(open(E.ITEMS_JSON, encoding="utf-8"))
        extract(zf, [it["img_name"] for it in items], E.EXTRACT_ROOT)
        print(f"extracted {len(items)} images to {E.EXTRACT_ROOT}"); E.image_paths(items); return
    assert a.force or not E.ITEMS_JSON.exists(), f"{E.ITEMS_JSON} exists and is frozen; pass --force only before its hash is registered"
    check_zip(E.ZIP_PATH)

    recs = read_records(zf)
    assert len(recs) == 88996, f"open-access records: {len(recs)}, expected 88,996"
    pool = E.pool_by_modality(recs)
    got = {k: len(v) for k, v in pool.items()}
    assert got == EXPECT_POOL, f"pool per modality {got} differs from the note's {EXPECT_POOL}"

    def can_open(rel):
        try:
            open_rgb(zf.read(E.ZIP_PREFIX + rel)); return True
        except Exception:
            return False

    cands, failed = {}, {}
    for m in E.MODALITIES:
        cands[m], failed[m] = E.draw_candidates(pool[m], can_open)
        assert len(cands[m]) == E.N_CANDIDATES, f"{m}: only {len(cands[m])} candidates"
        print(f"{m}: {len(cands[m])} candidates, {failed[m]} images failed to open")
    flat = [(m, k, r) for m in E.MODALITIES for k, r in enumerate(cands[m])]
    extract(zf, [r["image_path"] for _, _, r in flat], E.EXTRACT_ROOT)

    ref_files, ref_counts = reference_files()
    print("reference set:", ref_counts)
    cand_files = [E.EXTRACT_ROOT / (E.ZIP_PREFIX + r["image_path"]) for _, _, r in flat]

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"pHash and CLIP on {device}: {len(ref_files)} reference + {len(cand_files)} candidate images")
    model, proc = load_clip(device)
    ref_ph, ref_emb = features(ref_files, model, proc, device)
    cand_ph, cand_emb = features(cand_files, model, proc, device)
    sims = cand_emb @ ref_emb.T

    rows, kept = [], {m: [] for m in E.MODALITIES}
    for j, (m, k, r) in enumerate(flat):
        hd, hi = E.min_hamming(cand_ph[j], ref_ph)
        ci = int(sims[j].argmax()); cos = float(sims[j, ci])
        rm_ph, rm_clip = hd <= E.PHASH_MAX_DIST, cos >= E.CLIP_MIN_COS
        keep = not (rm_ph or rm_clip) and len(kept[m]) < E.N_KEEP
        if keep:
            kept[m].append(r)
        rows.append({"modality": m, "draw_rank": k, "question_id": r["question_id"], "dataset": r["dataset"],
                     "om_question_type": r["question_type"], "image_path": r["image_path"],
                     "phash_min_dist": hd, "phash_nearest": ref_files[hi].relative_to(E.REPO).as_posix(),
                     "clip_max_cos": round(cos, 6), "clip_nearest": ref_files[ci].relative_to(E.REPO).as_posix(),
                     "removed_phash": int(rm_ph), "removed_clip": int(rm_clip), "kept": int(keep)})

    items = sorted((E.to_item(r, m) for m in E.MODALITIES for r in kept[m]), key=lambda it: it["uid"])
    subs = E.subsets_for(items)
    sha = E.items_sha256(items)
    per_mod = {}
    for m in E.MODALITIES:
        rr = [x for x in rows if x["modality"] == m]
        per_mod[m] = {"pool_items": got[m], "candidates": len(rr), "failed_to_open": failed[m],
                      "removed_phash": sum(x["removed_phash"] for x in rr), "removed_clip": sum(x["removed_clip"] for x in rr),
                      "removed_any": sum(1 for x in rr if x["removed_phash"] or x["removed_clip"]), "kept": len(kept[m])}
    man = {"spec": "om7-1400 v1 (PREREG_NOTE_E1_OM7.md)", "items_sha256": sha, "n_items": len(items),
           "n_images": len({i["image_key"] for i in items}), "source": {"repo": E.HF_REPO, "revision": E.HF_REVISION,
           "zip_sha256": E.ZIP_SHA256, "zip_size": E.ZIP_SIZE, "open_access_records": len(recs)},
           "excluded_datasets": list(E.EXCLUDED_DATASETS), "modalities": E.MODALITIES, "draw_seed": E.DRAW_SEED,
           "n_candidates": E.N_CANDIDATES, "n_keep": E.N_KEEP, "phash_max_dist": E.PHASH_MAX_DIST, "clip_min_cos": E.CLIP_MIN_COS,
           "clip": {"id": E.CLIP_ID, "revision": E.CLIP_REVISION}, "reference": ref_counts, "per_modality": per_mod,
           "subsets": {str(k): {"n": len(v), "sha256": hashlib.sha256(json.dumps(v).encode()).hexdigest()} for k, v in subs.items()}}

    E.E1_DIR.mkdir(exist_ok=True)
    json.dump(items, open(E.ITEMS_JSON, "w", encoding="utf-8"), indent=0)
    json.dump({str(k): v for k, v in subs.items()}, open(E.SUBSETS_JSON, "w", encoding="utf-8"))
    json.dump(man, open(E.MANIFEST_JSON, "w", encoding="utf-8"), indent=2)
    with open(E.CANDIDATES_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(per_mod, indent=1))
    print(f"OM7: {len(items)} items, {man['n_images']} images | items_sha256 {sha}")
    short = [m for m in E.MODALITIES if len(kept[m]) < E.N_KEEP]
    if short:
        print("FEWER THAN 200 SURVIVORS (kept all, as registered):", {m: len(kept[m]) for m in short})
    print("Next: record this hash in e1_lib.EXPECT_ITEMS_SHA256 and in a dated section of PREREG_NOTE_E1_OM7.md, commit, then evaluate.")


if __name__ == "__main__":
    main()
