"""E1 (OM7-1400) helpers: the registered draw, pHash, item conversion, freezing and the pass rule. CPU only, no data files."""
import random

import numpy as np
import pytest

import e1_lib as E


def rec(qid, img, mod="X-Ray", ds="Mura", gt="b", opts=("a", "b", "c", "d"), qtype="Disease Diagnosis"):
    r = {"dataset": ds, "question_id": qid, "question_type": qtype, "question": f"q {qid}?", "gt_answer": gt,
         "image_path": img, "modality_type": mod}
    for k, v in zip("ABCD", opts):
        r[f"option_{k}"] = v
    return r


# ----------------------------------------------------------------------------- records -> items
def test_modality_field_fallback():
    assert E.modality_type({"modality": "CT(Computed Tomography)"}) == "CT(Computed Tomography)"
    assert E.modality_type({"modality_type": "X-Ray", "modality": "other"}) == "X-Ray"


def test_item_matches_e0_format_and_gold_letter():
    it = E.to_item(rec("Mura_0001", "Images/Mura/x.png", gt="c"), "X-ray")
    assert it["uid"] == "OM7|Mura_0001" and it["image_key"] == "OM7|Images/Mura/x.png"
    assert it["question_type"] == "multi-choice" and it["gold"] == "C" and it["chance"] == 0.25
    assert it["options"] == {"A": "a", "B": "b", "C": "c", "D": "d"} and it["subtype"] == "X-ray"
    from e0.battery import make_prompt
    assert "Options:\nA: a\nB: b\nC: c\nD: d" in make_prompt(it)


def test_two_option_items_have_chance_one_half():
    r = rec("x_1", "i.png", gt="b", opts=("a", "b"))
    it = E.to_item(r, "OCT")
    assert it["options"] == {"A": "a", "B": "b"} and it["chance"] == 0.5 and it["gold"] == "B"


def test_gold_must_match_exactly_one_option():
    with pytest.raises(ValueError):
        E.to_item(rec("x_2", "i.png", gt="zzz"), "CT")
    with pytest.raises(ValueError):
        E.to_item(rec("x_3", "i.png", gt="a", opts=("a", "a", "c", "d")), "CT")


def test_pool_applies_exclusions_and_maps_modalities():
    recs = [rec("a_1", "1.png", ds="CoronaHack"), rec("a_2", "2.png"), rec("a_3", "3.png", mod="Microscopy Images"),
            rec("a_4", "4.png", mod="OCT (Optical Coherence Tomography")]
    pool = E.pool_by_modality(recs)
    assert [r["question_id"] for r in pool["X-ray"]] == ["a_2"]
    assert [r["question_id"] for r in pool["OCT"]] == ["a_4"]
    assert sum(len(v) for v in pool.values()) == 2          # COVID source excluded, microscopy not a modality here
    assert set(E.MODALITIES) == {"CT", "MRI", "X-ray", "ultrasound", "fundus", "dermoscopy", "OCT"}


# ----------------------------------------------------------------------------- draw
def test_draw_is_deterministic_one_per_image_and_skips_unopenable():
    recs = [rec(f"q_{i:03d}", f"img{i // 2}.png") for i in range(60)]      # two items per image
    bad = {"img3.png", "img7.png"}
    c1, f1 = E.draw_candidates(recs, lambda p: p not in bad, n=10)
    c2, f2 = E.draw_candidates(list(reversed(recs)), lambda p: p not in bad, n=10)
    assert [r["question_id"] for r in c1] == [r["question_id"] for r in c2]           # input order does not matter
    assert len(c1) == 10 and len({r["image_path"] for r in c1}) == 10
    assert not ({r["image_path"] for r in c1} & bad)
    order = sorted(recs, key=lambda r: r["question_id"]); random.Random(0).shuffle(order)
    assert c1[0]["question_id"] == next(r for r in order if r["image_path"] not in bad)["question_id"]
    assert f1 == f2


# ----------------------------------------------------------------------------- pHash
def _phash_reference(gray):
    """imagehash.phash, written out with scipy.fftpack as that package does it."""
    import scipy.fftpack
    d = scipy.fftpack.dct(scipy.fftpack.dct(np.asarray(gray, float), axis=0), axis=1)[:8, :8]
    return (d > np.median(d)).flatten()


def test_phash_matches_imagehash_algorithm():
    rng = np.random.default_rng(1)
    for _ in range(5):
        g = rng.integers(0, 256, size=(32, 32)).astype(np.uint8)
        bits = _phash_reference(g)
        assert E.phash_from_gray(g) == int("".join("1" if b else "0" for b in bits), 2)


def test_phash_small_for_near_copies_large_for_different_images():
    from PIL import Image
    rng = np.random.default_rng(2)
    # smooth blobs (an 8x8 random field upsampled), so the low-frequency DCT block carries real structure
    base = np.asarray(Image.fromarray(rng.integers(0, 256, size=(8, 8)).astype(np.uint8)).resize((128, 128), Image.Resampling.BICUBIC))
    a = Image.fromarray(base).convert("RGB")
    b = Image.fromarray(np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)).convert("RGB")
    c = Image.fromarray(rng.integers(0, 256, size=(128, 128)).astype(np.uint8)).convert("RGB")
    assert E.hamming(E.phash(a), E.phash(b)) <= E.PHASH_MAX_DIST
    assert E.hamming(E.phash(a), E.phash(c)) > E.PHASH_MAX_DIST


def test_min_hamming_vectorised():
    refs = np.array([0b1111, 0b0000, (1 << 63) | 1], dtype=np.uint64)
    assert E.min_hamming(0b0001, refs) == (1, 1)
    assert E.min_hamming((1 << 63) | 1, refs) == (0, 2)
    assert E.hamming(0b1011, 0b0001) == 2


# ----------------------------------------------------------------------------- freezing
def test_items_hash_is_order_and_content_sensitive(tmp_path, monkeypatch):
    items = [E.to_item(rec(f"m_{i}", f"{i}.png"), "X-ray") for i in range(3)]
    sha = E.items_sha256(items)
    assert sha == E.items_sha256([dict(i) for i in items])
    changed = [dict(i) for i in items]; changed[0]["gold"] = "D"
    assert E.items_sha256(changed) != sha
    import json
    monkeypatch.setattr(E, "ITEMS_JSON", tmp_path / "i.json"); monkeypatch.setattr(E, "SUBSETS_JSON", tmp_path / "s.json")
    json.dump(items, open(E.ITEMS_JSON, "w")); json.dump({"1000": [i["uid"] for i in items]}, open(E.SUBSETS_JSON, "w"))
    got, subs, s = E.load_frozen(expect=sha)
    assert s == sha and subs[1000] == [i["uid"] for i in items]
    with pytest.raises(AssertionError):
        E.load_frozen(expect="0" * 64)
    with pytest.raises(AssertionError):
        E.load_frozen(expect="")


def test_image_paths_requires_every_image(tmp_path):
    items = [E.to_item(rec("m_1", "Images/a/1.png"), "X-ray")]
    with pytest.raises(AssertionError):
        E.image_paths(items, root=tmp_path)
    p = tmp_path / "OmniMedVQA" / "Images" / "a"; p.mkdir(parents=True); (p / "1.png").write_bytes(b"x")
    assert E.image_paths(items, root=tmp_path) == {"OM7|Images/a/1.png": str(p / "1.png")}


# ----------------------------------------------------------------------------- arms and rule
def test_run_order_has_the_19_registered_runs_r0_and_c_first():
    assert len(E.RUN_ORDER) == 19 and len(set(E.RUN_ORDER)) == 19
    assert E.RUN_ORDER[:4] == ["R0", "CRT", "C1RT", "C2RT"]
    assert E.ARMS["R2"] == ["R2RT", "R2s1RT", "R2s2RT"] and E.ARMS["LSA"] == ["LSA", "LSAs1", "LSAs2"]


def test_cw_indicator():
    assert list(E.cw([0.9, 0.8, 0.79, 0.95], [0, 0, 0, 1])) == [1.0, 1.0, 0.0, 0.0]


def test_bootstrap_ci_is_seeded_and_brackets_the_mean():
    d = np.r_[np.ones(30), np.zeros(70)]
    m, lo, hi = E.bootstrap_mean_ci(d, n_boot=2000)
    assert m == 0.3 and lo < 0.3 < hi
    assert E.bootstrap_mean_ci(d, n_boot=2000) == (m, lo, hi)


@pytest.mark.parametrize("pooled,lo,hi,mods,expected", [
    (6.0, 3.0, 9.0, 5, "pass"),
    (6.0, 3.0, 9.0, 4, "partial"),      # sign rule missed
    (6.0, -0.5, 12.0, 7, "partial"),    # interval includes zero
    (4.9, 2.0, 7.0, 7, "partial"),      # below 5 points
    (2.0, 0.5, 3.5, 7, "partial"),      # 2.0 is not below 2.0
    (1.99, 0.5, 3.5, 7, "fail"),
    (-3.0, -5.0, -1.0, 0, "fail"),
])
def test_verdict(pooled, lo, hi, mods, expected):
    assert E.verdict(pooled, lo, hi, mods) == expected
