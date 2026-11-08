"""Pure helpers for the train pool: hashing, the two dedup passes against the frozen battery, rung selection. No GPU, no datasets."""
from __future__ import annotations

import collections
import hashlib
import io
import json
import random
import re

import numpy as np


def norm_q(s: str) -> str:
    """Same normaliser as E0's parsers.norm_text, so train and battery questions are compared the way E0 compares text."""
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()


def hash_image_bytes(b: bytes):
    """(sha256 of the raw bytes, dhash hex). dhash is E0's own function, so the strings match battery_images.json."""
    from PIL import Image
    from e0.images import dhash
    img = Image.open(io.BytesIO(b))
    return hashlib.sha256(b).hexdigest(), hex(int(dhash(img), 2)), (img.format or "PNG").lower()


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def min_dhash_dist(pool_dhashes, battery_dhashes):
    """For each pool dhash (hex str), the minimum Hamming distance to any battery dhash."""
    b = np.array([int(h, 16) for h in battery_dhashes], dtype=np.uint64)
    out = []
    for i in range(0, len(pool_dhashes), 2000):
        p = np.array([int(h, 16) for h in pool_dhashes[i:i + 2000]], dtype=np.uint64)
        out.append(_popcount64(np.bitwise_xor(p[:, None], b[None, :])).min(axis=1))
    return np.concatenate(out) if out else np.zeros(0, int)


def attach_hashes(records):
    """records: dicts with img_bytes. Adds image_sha / image_dhash / ext, hashing each distinct image once."""
    cache, rows = {}, []
    for r in records:
        key = hashlib.sha256(r["img_bytes"]).hexdigest()
        if key not in cache: cache[key] = hash_image_bytes(r["img_bytes"])
        sha, dh, ext = cache[key]
        rows.append({**{k: v for k, v in r.items()}, "image_sha": sha, "image_dhash": dh, "ext": ext})
    return rows


def overlap_counts(rows, bat_sha, bat_dhash_list, bat_nq, max_dist):
    """How many pool ITEMS touch the battery, counted independently (no pass order)."""
    dists = dict(zip(*_uniq_dists(rows, bat_dhash_list)))
    exact_sha = sum(r["image_sha"] in bat_sha for r in rows)
    d0 = sum(dists[r["image_dhash"]] == 0 for r in rows)
    dk = sum(dists[r["image_dhash"]] <= max_dist for r in rows)
    either = sum((r["image_sha"] in bat_sha) or dists[r["image_dhash"]] <= max_dist for r in rows)
    q = sum(norm_q(r["question"]) in bat_nq for r in rows)
    return {"items": len(rows), "image_sha_exact": exact_sha, "image_dhash_exact": d0, f"image_dhash_le_{max_dist}": dk,
            "image_match_any": either, "question_text_match": q}


def _uniq_dists(rows, bat_dhash_list):
    u = sorted({r["image_dhash"] for r in rows})
    return u, (min_dhash_dist(u, bat_dhash_list).tolist() if bat_dhash_list else [10**9] * len(u))


def dedup(rows, battery_hashes: dict, battery_questions, max_dist=4):
    """The proposal's dedup, in order: (0) exact duplicates inside the pool, (1) image content against the battery's
    images, (2) normalised question text against the battery's questions. Returns (kept_rows, report).
    battery_hashes: {image_key: {"sha256":..., "dhash":...}} exactly as e0 writes battery_images.json."""
    bat_sha = {v["sha256"] for v in battery_hashes.values()}
    bat_dh = sorted({v["dhash"] for v in battery_hashes.values()})
    bat_nq = {norm_q(q) for q in battery_questions}
    rep = {"battery": {"images": len(battery_hashes), "questions_unique_normalised": len(bat_nq)}, "dhash_max_dist": max_dist}
    rep["contributed"] = {s: {"items": n, "images": len({r["image_sha"] for r in rows if r["source"] == s})}
                          for s, n in collections.Counter(r["source"] for r in rows).items()}
    rep["before"] = overlap_counts(rows, bat_sha, bat_dh, bat_nq, max_dist)
    rep["before_by_source"] = {s: overlap_counts([r for r in rows if r["source"] == s], bat_sha, bat_dh, bat_nq, max_dist) for s in rep["contributed"]}

    seen, kept0 = set(), []
    for r in rows:
        k = (r["image_sha"], norm_q(r["question"]), norm_q(r["answer"]))
        if k in seen: continue
        seen.add(k); kept0.append(r)
    rep["pass0_within_pool_duplicates"] = {"removed": len(rows) - len(kept0), "removed_by_source": _removed(rows, kept0)}

    u, dist = _uniq_dists(kept0, bat_dh); dmap = dict(zip(u, dist))
    kept1, why = [], collections.Counter()
    for r in kept0:
        d = dmap[r["image_dhash"]]
        if r["image_sha"] in bat_sha: why["sha256_exact"] += 1
        elif d == 0: why["dhash_exact"] += 1
        elif d <= max_dist: why[f"dhash_within_{max_dist}_bits"] += 1
        else: kept1.append(r); continue
    rep["pass1_image_hash"] = {"removed": len(kept0) - len(kept1), "by_rule": dict(why), "removed_by_source": _removed(kept0, kept1)}

    kept2 = [r for r in kept1 if norm_q(r["question"]) not in bat_nq]
    rep["pass2_question_text"] = {"removed": len(kept1) - len(kept2), "removed_by_source": _removed(kept1, kept2)}

    rep["after"] = overlap_counts(kept2, bat_sha, bat_dh, bat_nq, max_dist)
    assert rep["after"]["image_match_any"] == 0 and rep["after"]["question_text_match"] == 0, "dedup left overlapping items"
    rep["final_by_source"] = dict(collections.Counter(r["source"] for r in kept2))
    return kept2, rep


def _removed(before, after):
    return dict(collections.Counter(r["source"] for r in before) - collections.Counter(r["source"] for r in after))


def assign_ids(rows):
    """Stable ids that do not depend on download order: source + qid."""
    out = [{**r, "pool_id": f"{r['source']}|{r['qid']}"} for r in rows]
    assert len({r["pool_id"] for r in out}) == len(out), "duplicate pool ids"
    return sorted(out, key=lambda r: r["pool_id"])


def select_rung(rows, n, seed=0, ratio=None):
    """Nested rungs with a fixed mix.

    ratio=None: one seeded order of the whole pool, each rung is its prefix (pool-native mix, which
    drifts at small n). ratio={"SLAKE": 0.10} given: SLAKE gets exactly round(n * 0.10) items and every
    source NOT named in ratio (PathVQA and VQA-RAD here) shares the remainder in proportion to its pool
    size; the last of them absorbs the rounding. Each source takes a prefix of its own seeded order, so
    every rung keeps the mix and stays nested. PathVQA is never a quota key (it is always one of the
    remainder sources), so "PathVQA" in ratio raises. Raises if a requested source count cannot be met.
    """
    assert 0 < n <= len(rows), f"pool has {len(rows)} items, cannot take {n}"
    by_source = collections.defaultdict(list)
    for r in rows: by_source[r["source"]].append(r)
    if not ratio:
        order = sorted(rows, key=lambda r: r["pool_id"])
        random.Random(seed).shuffle(order)
        return order[:n]
    assert "PathVQA" not in ratio, (
        "PathVQA is always one of the remainder sources and cannot take a quota; "
        "name only the quota sources in ratio")
    fixed = {s for s in ratio if s != "PathVQA"}
    want = {s: int(round(n * f)) for s, f in ratio.items() if s != "PathVQA"}
    for s, c in want.items():
        assert s in by_source, f"source {s} not in pool"
        assert c <= len(by_source[s]), (
            f"rung {n}: {s} quota {c} exceeds pool {len(by_source[s])}; lower the ratio or add data")
    rest = [s for s in by_source if s not in fixed]
    left = n - sum(want.values())
    sizes = {s: len(by_source[s]) for s in rest}
    counts = dict(want)
    for i, s in enumerate(rest):
        share = (left * sizes[s] // sum(sizes.values())) if i < len(rest) - 1 else left - sum(
            counts.get(t, 0) for t in rest[:i])
        assert share <= sizes[s], f"rung {n}: {s} quota {share} exceeds pool {sizes[s]}"
        counts[s] = share
    out = []
    for s in sorted(by_source):
        order = sorted(by_source[s], key=lambda r: r["pool_id"])
        random.Random(seed).shuffle(order)
        out.extend(order[:counts.get(s, 0)])
    return out


def composition(rows):
    return dict(collections.Counter(r["source"] for r in rows))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
