"""E1 (OM7-1400): constants and pure helpers shared by e1_build_om7.py, eval_e1.py, run_e1.py and e1_analysis.py.

Everything here follows PREREG_NOTE_E1_OM7.md (registered 14 December 2026, before any draw). No GPU and no torch import.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent                     # ladder/
REPO = ROOT.parent
ZIP_PATH = REPO / "data" / "omnimedvqa" / "OmniMedVQA.zip"
EXTRACT_ROOT = REPO / "data" / "omnimedvqa" / "extract"    # chosen images only, same relative paths as inside the zip
E1_DIR = ROOT / "e1"                                        # committed: items, subsets, manifest, candidate table
ITEMS_JSON = E1_DIR / "om7_items.json"
SUBSETS_JSON = E1_DIR / "om7_subsets.json"
MANIFEST_JSON = E1_DIR / "om7_manifest.json"
CANDIDATES_CSV = E1_DIR / "om7_candidates.csv"
OUT_ROOT = ROOT / "outputs" / "e1"                          # outputs/e1/<model>/<run>/

HF_REPO = "foreverbeliever/OmniMedVQA"
HF_REVISION = "1ba51c28fc0773bdf7efb8396e5bcfd4227e22da"
ZIP_SIZE = 10_698_178_715
ZIP_SHA256 = "12245e0f99afbc7d6f70e4ca3c2e5a7979a01816cd8159ae34539f4aa76adee0"
ZIP_PREFIX = "OmniMedVQA/"
QA_DIR = "OmniMedVQA/QA_information/Open-access/"

CLIP_ID = "openai/clip-vit-base-patch16"
CLIP_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"

# short name -> the `modality_type` value in the open-access JSON (section 3 of the note; OCT replaces endoscopy)
MODALITIES = {
    "CT": "CT(Computed Tomography)",
    "MRI": "MR (Mag-netic Resonance Imaging)",
    "X-ray": "X-Ray",
    "ultrasound": "ultrasound",
    "fundus": "Fundus Photography",
    "dermoscopy": "Dermoscopy",
    "OCT": "OCT (Optical Coherence Tomography",
}
EXCLUDED_DATASETS = ("Covid CT", "CoronaHack", "Covid19 heywhale", "COVIDx CXR-4")
N_CANDIDATES = 240
N_KEEP = 200
DRAW_SEED = 0
PHASH_MAX_DIST = 6           # removed if Hamming distance <= 6
CLIP_MIN_COS = 0.95          # removed if cosine >= 0.95
LETTERS = "ABCD"

# The frozen hash of om7_items.json, computed the way E0 hashes its battery (manifest_sha below). Empty until the build
# has run; it is then written here and into a dated section of PREREG_NOTE_E1_OM7.md, and committed before any
# evaluation. eval_e1.py refuses to run while it is empty or when the item file does not match it.
EXPECT_ITEMS_SHA256 = "48a1697bc664a3e8bbc970eacb327e2727c5b299b222c910326baf732c28fff5"   # built 14 Dec 2026, 1,225 items


# ----------------------------------------------------------------------------- records -> items
def modality_type(rec: dict):
    """The modality label. One open-access record (`Chest CT Scan_0000`) names the field `modality`."""
    return rec.get("modality_type", rec.get("modality"))


def options_of(rec: dict) -> dict:
    """{'A': text, ...} for the options that are present and non-empty, in letter order."""
    out = {}
    for k in LETTERS:
        v = rec.get(f"option_{k}")
        if v is not None and str(v).strip() != "":
            out[k] = str(v).strip()
    return out


def gold_letter(rec: dict, opts: dict) -> str:
    gt = str(rec["gt_answer"]).strip()
    hits = [k for k, v in opts.items() if v == gt]
    if len(hits) != 1:
        raise ValueError(f"{rec.get('question_id')}: gold answer matches {len(hits)} options")
    return hits[0]


def to_item(rec: dict, short_modality: str) -> dict:
    """An E0-format multiple-choice item. Field names follow e0/battery.py build_items."""
    opts = options_of(rec)
    if len(opts) < 2:
        raise ValueError(f"{rec.get('question_id')}: fewer than two options")
    qid = str(rec["question_id"])
    return {"uid": f"OM7|{qid}", "source": "OmniMedVQA", "qid": qid, "img_name": rec["image_path"],
            "image_key": f"OM7|{rec['image_path']}", "question": str(rec["question"]).strip(), "cause": "om7_unexposed",
            "subtype": short_modality, "question_type": "multi-choice", "modality": short_modality, "location": None,
            "gold": gold_letter(rec, opts), "options": opts, "chance": 1 / len(opts),
            "om_dataset": rec["dataset"], "om_question_type": rec["question_type"]}


def pool_by_modality(records: list) -> dict:
    """short modality -> records, after the registered exclusions, sorted by question_id."""
    inv = {v: k for k, v in MODALITIES.items()}
    out = {k: [] for k in MODALITIES}
    for r in records:
        if r["dataset"] in EXCLUDED_DATASETS:
            continue
        m = inv.get(modality_type(r))
        if m is not None:
            out[m].append(r)
    for k in out:
        out[k].sort(key=lambda r: str(r["question_id"]))
    return out


def draw_candidates(records: list, can_open, n=N_CANDIDATES, seed=DRAW_SEED):
    """Section 4: sort by question_id, shuffle with Random(seed), walk it keeping one item per image whose image opens.

    Returns (candidates in draw order, number of images that failed to open)."""
    order = sorted(records, key=lambda r: str(r["question_id"]))
    random.Random(seed).shuffle(order)
    seen, out, failed = set(), [], 0
    for r in order:
        if len(out) >= n:
            break
        p = r["image_path"]
        if p in seen:
            continue
        seen.add(p)
        if not can_open(p):
            failed += 1
            continue
        out.append(r)
    return out, failed


# ----------------------------------------------------------------------------- perceptual hash
def phash_from_gray(gray: np.ndarray) -> int:
    """64-bit DCT pHash of a 32x32 grayscale array (imagehash.phash's algorithm, hash_size 8)."""
    from scipy.fft import dct
    a = np.asarray(gray, dtype=np.float64)
    assert a.shape == (32, 32), a.shape
    d = dct(dct(a, axis=0), axis=1)[:8, :8]
    bits = (d > np.median(d)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def phash(img) -> int:
    """pHash of a PIL image as the model sees it: RGB, then grayscale, then a 32x32 Lanczos resize."""
    from PIL import Image
    g = img.convert("RGB").convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    return phash_from_gray(np.asarray(g))


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def min_hamming(h: int, refs: np.ndarray):
    """(min distance, index) of h against an array of uint64 hashes."""
    x = np.bitwise_xor(np.asarray(refs, dtype=np.uint64), np.uint64(h))
    counts = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
    i = int(counts.argmin())
    return int(counts[i]), i


# ----------------------------------------------------------------------------- freezing
def items_sha256(items: list) -> str:
    """The same payload and hash as e0/battery.py manifest(): uid, gold and the exact prompt of every item."""
    from e0.battery import make_prompt
    payload = json.dumps([(i["uid"], i["gold"], make_prompt(i)) for i in items], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def subsets_for(items: list) -> dict:
    """E0's report needs subs[1000]; nested_subsets draws whole images with seed 0, as for the battery."""
    from e0.battery import nested_subsets
    return nested_subsets(items, sizes=(1000,), seed=0)


def load_frozen(expect=None):
    """Load om7_items.json and its subsets, and check the items against the registered hash. Returns (items, subs, sha)."""
    expect = EXPECT_ITEMS_SHA256 if expect is None else expect
    assert expect, "EXPECT_ITEMS_SHA256 is empty: build OM7, record its hash in e1_lib.py and the note, commit, then evaluate."
    items = json.load(open(ITEMS_JSON, encoding="utf-8"))
    sha = items_sha256(items)
    assert sha == expect, f"om7_items.json hash {sha} differs from the registered {expect}. Do not evaluate a changed item set."
    subs = {int(k): v for k, v in json.load(open(SUBSETS_JSON, encoding="utf-8")).items()}
    return items, subs, sha


def image_paths(items: list, root: Path = EXTRACT_ROOT) -> dict:
    """image_key -> extracted file. Raises if any image is missing."""
    out, missing = {}, []
    for it in items:
        p = Path(root) / (ZIP_PREFIX + it["img_name"])
        (out.__setitem__(it["image_key"], str(p)) if p.exists() else missing.append(str(p)))
    assert not missing, f"{len(missing)} OM7 images missing under {root}, e.g. {missing[:2]}. Rerun e1_build_om7.py --extract-only."
    return out


# ----------------------------------------------------------------------------- arms and the rule (section 6 and 7)
ARMS = {
    "R0": ["R0"],
    "C": ["CRT", "C1RT", "C2RT"],
    "R2": ["R2RT", "R2s1RT", "R2s2RT"],
    "DIST500": ["DIST500", "DIST500s1", "DIST500s2"],
    "DISTC": ["DISTC", "DISTCs1", "DISTCs2"],
    "DISTL4": ["DISTL4", "DISTL4s1", "DISTL4s2"],
    "LSA": ["LSA", "LSAs1", "LSAs2"],
}
RUN_ORDER = [r for arm in ("R0", "C", "R2", "DIST500", "DISTC", "DISTL4", "LSA") for r in ARMS[arm]]
CONTRASTS = [("C", "R0"), ("R2", "R0"), ("DIST500", "R2"), ("DISTC", "C"), ("DISTL4", "R2"), ("LSA", "R2"), ("LSA", "DIST500")]
N_BOOT = 10_000
PASS_POINTS, FAIL_POINTS, MIN_MODALITIES = 5.0, 2.0, 5


def cw(conf, correct, tau=0.8):
    """Per-item confident-wrong indicator: conf_norm >= tau and correct_c == 0."""
    return ((np.asarray(conf, float) >= tau) & (np.asarray(correct) == 0)).astype(float)


def bootstrap_mean_ci(d, n_boot=N_BOOT, seed=0):
    """95% percentile bootstrap of the mean over items, numpy.random.default_rng(seed)."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(pooled_pts: float, lo_pts: float, hi_pts: float, n_positive_modalities: int) -> str:
    """Section 7. Points are percentage points."""
    if pooled_pts < FAIL_POINTS:
        return "fail"
    excludes_zero = lo_pts > 0 or hi_pts < 0
    if pooled_pts >= PASS_POINTS and excludes_zero and n_positive_modalities >= MIN_MODALITIES:
        return "pass"
    return "partial"
