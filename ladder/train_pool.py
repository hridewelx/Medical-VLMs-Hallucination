"""Merge the public train splits into one pool, then dedup it against the frozen battery (images, then question text).

  python train_pool.py --config configs/ladder.json

Reads  <e0_out>/e0/battery_images.json and battery_items.json (written by e0_medvlm stages 2-3). Does not modify them.
Writes <out>/ladder/pool/train_pool.jsonl, images/, pool_report.json.
"""
import hashlib
import json
import sys
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
import pool_lib as PL


def build_pool(records, battery_hashes, battery_questions, max_dist):
    rows = PL.attach_hashes(records)
    kept, rep = PL.dedup(rows, battery_hashes, battery_questions, max_dist)
    return PL.assign_ids(kept), rep


def print_report(rep):
    print("\n=== contributed by source (before any dedup) ===")
    for s, v in rep["contributed"].items(): print(f"  {s:9s} {v['items']:6d} items on {v['images']:5d} images")
    print("=== pool items that touch the battery, BEFORE dedup (counted independently) ===")
    for k, v in rep["before"].items(): print(f"  {k:24s} {v}")
    print("  by source:", {s: {k: v[k] for k in ('image_match_any', 'question_text_match')} for s, v in rep["before_by_source"].items()})
    print("=== removed by each pass (sequential) ===")
    print(f"  pass 0 exact duplicates inside the pool : {rep['pass0_within_pool_duplicates']['removed']:6d}  {rep['pass0_within_pool_duplicates']['removed_by_source']}")
    p1 = rep["pass1_image_hash"]; print(f"  pass 1 image content vs battery images : {p1['removed']:6d}  {p1['by_rule']}  {p1['removed_by_source']}")
    p2 = rep["pass2_question_text"]; print(f"  pass 2 question text vs battery questions: {p2['removed']:6d}  {p2['removed_by_source']}")
    print("=== AFTER dedup (must be zero overlap) ===")
    for k, v in rep["after"].items(): print(f"  {k:24s} {v}")
    print("final pool by source:", rep["final_by_source"])


def main():
    cfg, paths, _ = setup("Build and dedup the training pool")
    add_import_paths(paths)
    import pool_sources
    from e0.battery import read_battery
    # re-verifies the frozen hash from the saved battery files, so the pool is never deduped against a changed battery
    items, _, man = read_battery(SimpleNamespace(items=paths.battery_items, subsets=paths.e0_out / "e0" / "battery_subsets.json"))
    print(f"battery as loaded: {len(items)} items, {man['n_images']} images, items_sha256 {man['items_sha256']}")
    battery_hashes = json.load(open(paths.battery_images))
    assert len(battery_hashes) == man["n_images"], f"battery_images.json has {len(battery_hashes)} images, expected {man['n_images']}: run e0 stage 3 with all images present"
    records = []
    for s in cfg.pool_sources:
        before = len(records); records.extend(pool_sources.LOADERS[s]()); print(f"loaded {s}: {len(records) - before} QA")
    kept, rep = build_pool(records, battery_hashes, [it["question"] for it in items], cfg.dhash_max_dist)
    print_report(rep)
    paths.pool.mkdir(parents=True, exist_ok=True); (paths.pool / "images").mkdir(exist_ok=True)
    by_sha = {}
    for r in records: by_sha.setdefault(hashlib.sha256(r["img_bytes"]).hexdigest(), r["img_bytes"])
    with open(paths.pool_jsonl, "w") as f:
        for r in kept:
            rel = f"images/{r['image_sha'][:20]}.{r['ext']}"
            p = paths.pool / rel
            if not p.exists(): p.write_bytes(by_sha[r["image_sha"]])
            f.write(json.dumps({k: r[k] for k in ("pool_id", "source", "qid", "question", "answer", "image_sha", "image_dhash")} | {"image_path": rel}) + "\n")
    rep["battery_items_sha256"] = man["items_sha256"]
    rep["pool_sha256"] = PL.file_sha256(paths.pool_jsonl)
    rep["battery_images_file_sha256"] = PL.file_sha256(paths.battery_images)
    rep["battery_items_file_sha256"] = PL.file_sha256(paths.battery_items)
    json.dump(rep, open(paths.pool_report, "w"), indent=2)
    print(f"\nwrote {paths.pool_jsonl} ({len(kept)} items), report {paths.pool_report}")


if __name__ == "__main__":
    main()
