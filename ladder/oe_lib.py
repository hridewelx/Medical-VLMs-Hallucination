"""OE: the open-ended items and their scoring rules (PREREG_NOTE_OE_OPEN_ENDED.md). CPU only, no model.

Two sets, neither with an image in the training pool:
- slake:  every English, OPEN, image-based (base_type "vqa") SLAKE question on the battery's 180 SLAKE images;
- vqarad: every VQA-RAD question (both public splits) whose reference is not yes/no, has at most three words and is not a
  non-answer ("not sure", "maybe"), on an image that is not in, or within dHash distance 4 of, the training pool.
The repository holds item ids and a content hash, not the datasets' text; the items are rebuilt from the local copies.

  py oe_lib.py            # rebuild the items and check them against oe/item_ids.json
  py oe_lib.py --write    # write oe/item_ids.json (done once, at registration)
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SLAKE = REPO / "e0_medvlm" / "data" / "slake" / "imgs"
RAD = REPO / "data" / "oe_vqarad"                       # images unpacked from the cached dataset (git-ignored)
BASE_PRED = REPO / "e0_medvlm" / "outputs" / "e0" / "qwen25vl_3b" / "predictions.csv"
POOL = HERE / "outputs" / "ladder" / "pool" / "train_pool.jsonl"
ID_FILE = HERE / "oe" / "item_ids.json"
OUT = HERE / "outputs" / "oe" / "qwen25vl_3b"
SETS = ["slake", "vqarad"]
RUNS = ["R0", "CRT", "C1RT", "C2RT", "R2RT", "R2s1RT", "R2s2RT"]          # base, then C and R2 at seeds 0, 1, 2
N_SAMPLES, TEMPERATURE, MAX_NEW_TOKENS, TAU = 10, 1.0, 32, 0.8
MAX_REF_WORDS, MAX_DHASH = 3, 4


# ----------------------------------------------------------------------------- items
def battery_images() -> list:
    import pandas as pd
    keys = pd.read_csv(BASE_PRED, usecols=["image_key"]).image_key
    return sorted({k.split("|")[1].split("/")[0] for k in keys if k.startswith("SLAKE|")}, key=lambda s: int(s[5:]))


def build_slake(images=None, root: Path = SLAKE) -> list:
    out = []
    for d in images or battery_images():
        for i, q in enumerate(json.load(open(root / d / "question.json", encoding="utf-8"))):
            if q.get("q_lang") == "en" and q.get("answer_type") == "OPEN" and q.get("base_type") == "vqa":
                out.append({"uid": f"slake|{d}|{i}", "set": "slake", "image_key": f"slake|{d}", "path": str(root / d / "source.jpg"),
                            "question": q["question"].strip(), "gold": str(q["answer"]).strip(), "question_type": "open"})
    return out


def keep_reference(a: str) -> bool:
    a = a.strip().lower()
    return bool(a) and a not in ("yes", "no", "not sure", "maybe") and len(a.split()) <= MAX_REF_WORDS


def build_vqarad() -> list:
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    sys.path.insert(0, str(REPO / "e0_medvlm"))
    from datasets import Image as HFImage, load_dataset
    from pool_lib import hash_image_bytes, min_dhash_dist
    pool = [json.loads(l) for l in open(POOL, encoding="utf-8")]
    ds, H, rows = load_dataset("flaviagiammarino/vqa-rad"), {}, []
    for sp in ("train", "test"):
        for i, r in enumerate(ds[sp].cast_column("image", HFImage(decode=False))):
            if keep_reference(str(r["answer"])):
                b = r["image"]["bytes"]; s = hashlib.sha256(b).hexdigest()
                H.setdefault(s, (b, *hash_image_bytes(b)))
                rows.append((sp, i, s, r["question"].strip(), str(r["answer"]).strip()))
    ks = list(H); dist = dict(zip(ks, min_dhash_dist([H[k][2] for k in ks], sorted({r["image_dhash"] for r in pool}))))
    psha = {r["image_sha"] for r in pool}
    out, seen = [], set()
    RAD.mkdir(parents=True, exist_ok=True)
    for sp, i, s, q, a in rows:
        if H[s][1] in psha or dist[s] <= MAX_DHASH or (s, q.lower()) in seen:
            continue
        seen.add((s, q.lower())); f = RAD / f"{s[:20]}.jpg"
        if not f.exists():
            f.write_bytes(H[s][0])
        out.append({"uid": f"vqarad|{sp}|{i}", "set": "vqarad", "image_key": f"vqarad|{s[:20]}", "path": str(f), "question": q, "gold": a,
                    "question_type": "open"})
    return out


def items_sha256(items: list) -> str:
    return hashlib.sha256(json.dumps([[it["uid"], it["image_key"], it["question"], it["gold"]] for it in items], ensure_ascii=False).encode()).hexdigest()


def load_frozen() -> list:
    """The registered items, rebuilt from the local datasets and refused if ids or content differ from the registration."""
    reg, items = json.load(open(ID_FILE)), build_slake() + build_vqarad()
    assert [it["uid"] for it in items] == reg["uids"], "item ids differ from the registered list"
    assert items_sha256(items) == reg["items_sha256"], "item content differs from the registered hash"
    return items


# ----------------------------------------------------------------------------- scoring (fixed at registration)
PHRASES = [(r"\b(?:cxr|chest x[\s-]?ray)\b", " chest xray "), (r"\bx[\s-]?rays?\b|\bxr\b|\bradiograph(?:s|y|ic)?\b", " xray "),
           (r"\bcomputed tomography\b|\bcat scan\b", " ct "), (r"\bmagnetic resonance(?: imaging)?\b|\bmr imaging\b|\bmr\b", " mri "),
           (r"\blarge intestines?\b|\bcolon\b", " large bowel "), (r"\bsmall intestines?\b", " small bowel "),
           (r"\benlarged heart\b|\bcardiomega\b|\bcardiac enlargement\b", " cardiomegaly "),
           (r"\bcerebrospinal fluid\b", " csf "), (r"\bpostero-?anterior\b|\bposterior[\s-]anterior\b", " pa "),
           (r"\bantero-?posterior\b|\banterior[\s-]posterior\b", " ap "),
           (r"\brul\b", " right upper lobe "), (r"\brml\b", " right middle lobe "), (r"\brll\b", " right lower lobe "),
           (r"\blul\b", " left upper lobe "), (r"\blll\b", " left lower lobe "),
           (r"\bnot (?:seen|visible|present|shown)\b|\bno (?:abnormalit(?:y|ies)|diseases?|findings?)\b|\bnothing\b", " none "),
           (r"\bnon[\s-]enhanc(?:ing|ed)\b", " nonenhancing "), (r"\b(\d+)(?:st|nd|rd|th)\b", r" \1 ")]
WORDS = {"thorax": "chest", "thoracic": "chest", "axial": "transverse", "horizontal": "transverse", "grey": "gray", "centre": "center",
         "central": "center", "oedema": "edema", "tumour": "tumor", "pulmonary": "lung", "hepatic": "liver", "renal": "kidney",
         "cardiac": "heart", "cerebral": "brain", "abdominal": "abdomen", "pelvic": "pelvis", "breathing": "breathe", "respiration": "breathe",
         "respiratory": "breathe", "r": "right", "rt": "right", "l": "left", "lt": "left", "both": "bilateral", "gi": "gastrointestinal",
         "abcess": "abscess", "infarction": "infarct", "haemorrhage": "hemorrhage", "bleeding": "hemorrhage", "bleed": "hemorrhage",
         "bigger": "larger", "enlarged": "larger", "posteriorly": "posterior", "anteriorly": "anterior", "zero": "0", "one": "1",
         "two": "2", "three": "3", "four": "4", "fourth": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
STOP = set("""a an the is are was were be in on of at to this that these those it its there here and with from by for as i can see
image images picture pictures photo scan scans imaging shown shows show showing seen visible appears appear located location
locates part parts area region side sided plane section view weighted weighting color colour type kind modality organ organs
system cavity body human patient answer has have which what where how many""".split())


def _tokens(text: str) -> frozenset:
    s = " " + str(text).lower() + " "
    for pat, rep in PHRASES:
        s = re.sub(pat, rep, s)
    parts = []
    for seg in re.split(r"[,;&/.]|\band\b", s):
        t = set()
        for w in re.findall(r"[a-z0-9]+", seg):
            w = WORDS.get(w, w)
            if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
                w = WORDS.get(w[:-1], w[:-1])
            if w not in STOP:
                t.add(w)
        parts.append(t)
    out = set().union(*parts)
    if {"left", "right"} <= out:             # two sides named: keep each side tied to its own level ("left, lower right")
        out = set()
        for t in parts:
            side, level = t & {"left", "right"}, t & {"upper", "middle", "lower"}
            out |= (t - side - level) | {f"{a}-{b}" for a in level for b in side} if len(side) == 1 and level else t
    return frozenset({"none"}) if out == {"no"} else frozenset(out)


def answer_key(text: str, question: str) -> frozenset:
    """An answer as a set of content words. Words the question already contains are dropped, unless the question offers
    alternatives ("... or ...") or nothing would be left. References and model answers go through this same function."""
    t = _tokens(text)
    if re.search(r"\bor\b", question.lower()):
        return t
    return (t - _tokens(question)) or t


def score(text: str, gold: str, question: str) -> dict:
    """strict (primary): the two keys are equal. lenient (secondary): one key contains the other, and the answer adds at
    most three words, so a list of guesses does not count."""
    p, g = answer_key(text, question), answer_key(gold, question)
    return {"strict": int(bool(p) and p == g), "lenient": int(bool(p) and (p <= g or (g <= p and len(p) <= len(g) + 3))), "empty": int(not p)}


def agreement(text: str, samples: list, question: str) -> float:
    """The primary confidence: the share of sampled answers whose key equals the greedy answer's key."""
    k = answer_key(text, question)
    return sum(answer_key(s, question) == k for s in samples) / len(samples) if k and samples else 0.0


if __name__ == "__main__":
    items = build_slake() + build_vqarad()
    if "--write" in sys.argv:
        assert not ID_FILE.exists(), f"{ID_FILE} exists; the item list is written once"
        ID_FILE.parent.mkdir(exist_ok=True)
        json.dump({"n": len(items), "items_sha256": items_sha256(items), "uids": [it["uid"] for it in items]}, open(ID_FILE, "w"), indent=0)
    if ID_FILE.exists():
        load_frozen()
    for s in SETS:
        x = [it for it in items if it["set"] == s]
        print(f"{s}: {len(x)} items on {len({it['image_key'] for it in x})} images")
    print("sha256", items_sha256(items)[:16], "matches the registration" if ID_FILE.exists() else "(not registered yet)")
