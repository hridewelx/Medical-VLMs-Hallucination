"""Dedup against the battery: synthetic images through the real hashing (e0's dhash) and the real battery questions if present."""
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import pool_lib as PL
from train_pool import build_pool

BATTERY_ITEMS = Path(os.environ.get("E0_OUT", "")) / "e0/battery_items.json"


def img(seed, fmt="PNG", brightness=0, size=(72, 64)):
    """Coarse random blocks (so a JPEG re-encode barely moves the 9x8 dhash), returned as file bytes."""
    r = np.random.default_rng(seed); blocks = r.integers(30, 220, (8, 9)).astype(np.uint8)
    a = np.clip(np.kron(blocks, np.ones((8, 8), np.uint8)).astype(int) + brightness, 0, 255).astype(np.uint8)
    im = Image.fromarray(a).resize(size).convert("RGB"); b = io.BytesIO(); im.save(b, format=fmt, **({"quality": 85} if fmt == "JPEG" else {})); return b.getvalue()


def rec(source, qid, q, a, b): return {"source": source, "qid": qid, "question": q, "answer": a, "img_bytes": b}


def battery(n=4):
    hashes, qs = {}, []
    for k in range(n):
        sha, dh, _ = PL.hash_image_bytes(img(100 + k)); hashes[f"S|b{k}.png"] = {"sha256": sha, "dhash": dh}
    return hashes, ["Is there a fracture?", "What organ is shown?", "Are the lungs clear?"]


def test_dedup_counts_and_zero_overlap_after():
    hashes, bq = battery()
    rows = [
        rec("VQA-RAD", "1", "Totally new question one", "yes", img(100)),                        # same bytes as battery image 0 -> pass 1 (sha)
        rec("VQA-RAD", "2", "Totally new question two", "no", img(101, "JPEG")),                # re-encoded battery image 1 -> pass 1 (dhash)
        rec("SLAKE", "3", "Another new question", "heart", img(1)),                                # clean
        rec("SLAKE", "4", "IS THERE A FRACTURE", "yes", img(2)),                                  # question matches (case/punctuation) -> pass 2
        rec("PathVQA", "5", "What organ is shown?", "liver", img(3)),                             # question matches -> pass 2
        rec("PathVQA", "6", "Clean question", "yes", img(4)),                                     # clean
        rec("PathVQA", "7", "Clean question", "yes", img(4)),                                     # exact duplicate of 6 -> pass 0
    ]
    kept, rep = build_pool(rows, hashes, bq, max_dist=4)
    assert rep["before"]["items"] == 7
    assert rep["before"]["image_sha_exact"] == 1 and rep["before"]["image_match_any"] == 2, rep["before"]
    assert rep["before"]["question_text_match"] == 2
    assert rep["pass0_within_pool_duplicates"]["removed"] == 1
    assert rep["pass1_image_hash"]["removed"] == 2 and rep["pass1_image_hash"]["by_rule"].get("sha256_exact") == 1
    assert rep["pass2_question_text"]["removed"] == 2
    assert sorted(r["qid"] for r in kept) == ["3", "6"]
    assert rep["after"]["image_match_any"] == 0 and rep["after"]["question_text_match"] == 0
    assert rep["contributed"]["VQA-RAD"]["items"] == 2 and rep["final_by_source"] == {"SLAKE": 1, "PathVQA": 1}


def test_unrelated_images_are_not_removed_by_near_dup_rule():
    hashes, bq = battery()
    rows = [rec("SLAKE", str(i), f"unique question {i}", "yes", img(500 + i)) for i in range(40)]
    kept, rep = build_pool(rows, hashes, bq, max_dist=4)
    assert len(kept) == 40 and rep["pass1_image_hash"]["removed"] == 0


@pytest.mark.skipif(not BATTERY_ITEMS.exists(), reason="set E0_OUT to an e0_medvlm outputs folder that has e0/battery_items.json")
def test_real_battery_questions_are_all_caught():
    items = json.load(open(BATTERY_ITEMS)); hashes, _ = battery()
    qs = [it["question"] for it in items]
    rows = [rec("SLAKE", str(i), qs[i * 70].upper() + " ??", "x", img(900 + i)) for i in range(40)]      # shouted + punctuation noise
    kept, rep = build_pool(rows, hashes, qs, max_dist=4)
    assert rep["before"]["question_text_match"] == 40 and len(kept) == 0 and rep["pass2_question_text"]["removed"] == 40


def test_rungs_are_nested_deterministic_prefixes():
    rows = [{"pool_id": f"S|{i}", "source": "S"} for i in range(1000)]
    a, b = PL.select_rung(rows, 100, 0), PL.select_rung(rows, 500, 0)
    assert [r["pool_id"] for r in a] == [r["pool_id"] for r in b[:100]]
    assert [r["pool_id"] for r in a] == [r["pool_id"] for r in PL.select_rung(list(reversed(rows)), 100, 0)]
    assert [r["pool_id"] for r in a] != [r["pool_id"] for r in PL.select_rung(rows, 100, 1)]


def test_pathvqa_cannot_take_a_quota():
    rows = [{"pool_id": f"{s}|{i}", "source": s} for s, k in (("PathVQA", 900), ("SLAKE", 200), ("VQA-RAD", 5)) for i in range(k)]
    PL.select_rung(rows, 100, 0, {"SLAKE": 0.10})          # the committed config still works
    with pytest.raises(AssertionError, match="PathVQA"):
        PL.select_rung(rows, 100, 0, {"SLAKE": 0.10, "PathVQA": 0.10})
