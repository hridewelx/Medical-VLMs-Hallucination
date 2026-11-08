"""Build the S1000 train-vs-held-out memorization sets.

The check asks whether the S1000 adapter is more confident and more accurate on the PathVQA items
it was trained on than on PathVQA items whose **images** never appear in any training draw. R0 is
evaluated on the same two sets as a difficulty control: if the sets were simply unequal in
difficulty, R0 would show the same gap.

Why S1000 only. The held-out pool is defined by image disjointness from every draw. The S500 draw
is 100% SLAKE, and all 204 closed SLAKE items in it share an image with some training draw, so the
image-disjoint held-out count for S500 is zero. Relaxing image disjointness would let a held-out
question share an image with a training question, which is exactly the leak the check is meant to
rule out. S500 is therefore documented as infeasible, not run with a weaker set.

The held-out pool is PathVQA closed (yes/no) items whose image is absent from the union of the
fifteen training draws (R1/R2/C and their seeds, S500 and its seeds, S1000 and its seeds). It has
3,084 items (1,728 yes / 1,356 no) across 947 images. The matched sample is stratified to the
S1000 train set's 271 yes / 205 no, 476 items, seed 0.

  python build_memorization_sets.py --config configs/scale_1000x1.json

Writes outputs/ladder/qwen25vl_3b/memorization/{items.csv,summary.json}. CPU only.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import setup
from pool_lib import select_rung

TRAIN_RUNG = "S1000"
MATCH = {"yes": 271, "no": 205}
SAMPLE_SEED = 0
CONFIGS = ["configs/ladder_all.json", "configs/slake_only.json", "configs/scale_1000x1.json"]


def load_pool(paths):
    with paths.pool_jsonl.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def answer(r):
    return (r.get("answer") or "").strip().rstrip(".").lower()


def closed(r):
    return answer(r) in ("yes", "no")


def is_yes(r):
    return answer(r) == "yes"


def reconstruct_draws(pool, out_root: Path):
    """Reproduce every committed draw and verify it against its train.json fingerprint."""
    draws = {}
    for cfg_name in CONFIGS:
        cfg = json.loads((Path(__file__).resolve().parent / cfg_name).read_text(encoding="utf-8"))
        ratio = cfg.get("composition") or cfg.get("pool_ratio")
        for rung in sorted(cfg["rungs"], key=cfg["rungs"].get):
            train_json = out_root / rung / "train.json"
            if not train_json.exists():
                sys.exit(f"{train_json} not found; the memorization check needs every draw committed")
            j = json.loads(train_json.read_text(encoding="utf-8"))
            n = cfg["rungs"][rung]
            assert j["n_train"] == n, f"{rung}: n_train {j['n_train']} != config {n}"
            draw = select_rung(pool, n, j["seed"], j.get("composition_requested", ratio) or None)
            assert [r["pool_id"] for r in draw[:3]] == j["first_ids"][:3], f"{rung}: first_ids mismatch"
            realised = {k: sum(1 for r in draw if r["source"] == k) for k in {"PathVQA", "SLAKE", "VQA-RAD"}}
            realised = {k: v for k, v in realised.items() if v}
            assert realised == j["composition"], f"{rung}: composition mismatch"
            draws[rung] = draw
    assert TRAIN_RUNG in draws
    return draws


def heldout_pool(pool, used_images):
    """PathVQA closed items whose image is absent from every training draw."""
    return [r for r in pool if r["source"] == "PathVQA" and closed(r) and r["image_path"] not in used_images]


def stratified_sample(rows, counts, seed=SAMPLE_SEED):
    """Deterministic class-matched sample: sort by pool_id, shuffle, take the first n per class."""
    rng = random.Random(seed)
    out = []
    for label, k in counts.items():
        part = sorted((r for r in rows if answer(r) == label), key=lambda r: r["pool_id"])
        rng.shuffle(part)
        assert len(part) >= k, f"only {len(part)} {label} items in the held-out pool, need {k}"
        out.extend(part[:k])
    return sorted(out, key=lambda r: r["pool_id"])


def item_row(r, split):
    return {
        "uid": r["pool_id"],
        "split": split,
        "source": r["source"],
        "qid": r["qid"],
        "image_key": r["image_sha"],
        "image_path": r["image_path"],
        "question": r["question"],
        "gold": answer(r),
        "yes": int(is_yes(r)),
        "answer_raw": r["answer"],
    }


def covariate(rows):
    q = [len((r["question"] or "").split()) for r in rows]
    a = [len((r["answer"] or "").strip()) for r in rows]
    return {
        "n": len(rows),
        "images": len({r["image_path"] for r in rows}),
        "yes": sum(is_yes(r) for r in rows),
        "no": sum(not is_yes(r) for r in rows),
        "q_words_mean": round(float(sum(q) / len(q)), 3),
        "ans_chars_mean": round(float(sum(a) / len(a)), 3),
    }


def main():
    cfg, paths, _ = setup("Build the S1000 train-vs-held-out memorization sets")
    out_root = paths.model
    mem = out_root / "memorization"
    pool = load_pool(paths)
    draws = reconstruct_draws(pool, out_root)
    used_images = {r["image_path"] for draw in draws.values() for r in draw}

    train = [r for r in draws[TRAIN_RUNG] if r["source"] == "PathVQA" and closed(r)]
    held = heldout_pool(pool, used_images)
    sample = stratified_sample(held, MATCH)

    # Guards: the sample is exactly the requested size/class mix and shares no image or item with training.
    assert len(train) == sum(MATCH.values()) == 476
    assert sum(is_yes(r) for r in train) == MATCH["yes"]
    assert len(sample) == 476 and sum(is_yes(r) for r in sample) == MATCH["yes"]
    assert not ({r["image_path"] for r in train} & {r["image_path"] for r in sample})
    assert not ({r["pool_id"] for r in train} & {r["pool_id"] for r in sample})
    assert not ({r["image_path"] for r in sample} & used_images)

    s500_closed = [r for r in draws["S500"] if r["source"] == "SLAKE" and closed(r)]
    s500_disjoint = [r for r in s500_closed if r["image_path"] not in used_images]

    rows = [item_row(r, "train") for r in train] + [item_row(r, "heldout") for r in sample]
    items = pd.DataFrame(rows)
    mem.mkdir(parents=True, exist_ok=True)
    items.to_csv(mem / "items.csv", index=False)

    summary = {
        "train_rung": TRAIN_RUNG,
        "sample_seed": SAMPLE_SEED,
        "pool": {"n": len(pool), "pathvqa_closed": sum(r["source"] == "PathVQA" and closed(r) for r in pool)},
        "draws": {name: len(draw) for name, draw in draws.items()},
        "used_images": len(used_images),
        "heldout_pool": covariate(held),
        "train": covariate(train),
        "heldout": covariate(sample),
        "s500": {"closed": len(s500_closed), "image_disjoint": len(s500_disjoint),
                 "feasible": bool(s500_disjoint)},
        "checks": {
            "train_items_476": len(train) == 476,
            "train_yes_271_no_205": (sum(is_yes(r) for r in train), len(train) - sum(is_yes(r) for r in train)) == (271, 205),
            "heldout_items_476": len(sample) == 476,
            "heldout_yes_271_no_205": (sum(is_yes(r) for r in sample), len(sample) - sum(is_yes(r) for r in sample)) == (271, 205),
            "image_disjoint": not ({r["image_path"] for r in train} & {r["image_path"] for r in sample}),
            "item_disjoint": not ({r["pool_id"] for r in train} & {r["pool_id"] for r in sample}),
            "heldout_disjoint_from_all_draws": not ({r["image_path"] for r in sample} & used_images),
        },
    }
    (mem / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("wrote", mem / "items.csv")


if __name__ == "__main__":
    main()
