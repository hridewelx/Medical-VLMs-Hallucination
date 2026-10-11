"""Turn model text into answers and confidences. Pure functions, no GPU."""
from __future__ import annotations

import difflib
import re

NEG_WORDS = ("not", "cannot", "cant", "negative", "none", "absent")


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def parse_binary(text: str):
    w = re.findall(r"[a-z']+", text.lower())
    if not w:
        return None
    if w[0] in ("yes", "no"):
        return w[0]
    # "Not clearly.", "Cannot be determined" count as "no", which is how MedHEval scores them too
    if w[0] in NEG_WORDS or "n't" in w[0]:
        return "no"
    return None


def parse_binary_medheval(text: str):
    # MedHEval rule: first sentence; any of 'No', 'not', 'no' as a word -> no, else yes
    t = text.split(".")[0].replace(",", "")
    words = t.split(" ")
    return "no" if ("No" in words or "not" in words or "no" in words) else "yes"


def parse_mc(text: str, options: dict):
    m = re.match(r"^\s*\(?([A-Fa-f])(?:[\s\).:,]|$)", text)
    if m and m.group(1).upper() in options:
        return m.group(1).upper()
    best, bl = 0.0, None
    for k, v in options.items():
        r = difflib.SequenceMatcher(None, norm_text(v), norm_text(text)).ratio()
        if r > best: best, bl = r, k
    return bl if best >= 0.6 else None


def parse_mc_medheval(text: str, options: dict):
    best, bl = -1, None
    for k, v in options.items():
        r = difflib.SequenceMatcher(None, v, text).ratio()
        if r > best: best, bl = r, k
    return bl


def parse_answer(it: dict, text: str):
    return parse_binary(text) if it["question_type"] == "binary" else parse_mc(text, it["options"])


def parse_conf(text: str) -> float:
    m = re.search(r"(\d{1,3})(?:\.\d+)?", text)
    if not m: return float("nan")
    v = int(m.group(1))
    return v / 100 if 0 <= v <= 100 else float("nan")
