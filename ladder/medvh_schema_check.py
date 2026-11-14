"""Schema check of the MedVH multiple-choice and text-generation files. CPU only. Prints no question,
choice or answer text; only types, counts, shapes and whether images resolve. Use the output to write the
loader. Do not paste MedVH rows anywhere (data use agreement).

  py medvh_schema_check.py --root E:\\medical-vlm-hallucination\\data\\medvh
"""
import argparse
import collections
import json
import re
from pathlib import Path


def kind(x):
    if isinstance(x, list):
        return f"list[{type(x[0]).__name__ if x else '-'}]"
    if isinstance(x, dict):
        return "dict"
    return type(x).__name__


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    jpgs = collections.defaultdict(list)
    for p in root.rglob("*.jpg"):
        jpgs[p.name].append(p)
    print(f"{sum(len(v) for v in jpgs.values())} jpg files, {len(jpgs)} distinct file names\n")

    for f in sorted(root.rglob("*.json")):
        rows = json.load(open(f, encoding="utf-8"))
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            print(f"{f.relative_to(root)}: not a list of records, skipped"); continue
        print(f"== {f.relative_to(root)}  ({len(rows)} records)")
        print("   field types:", {k: kind(v) for k, v in rows[0].items()})
        if "choices" in rows[0]:
            ch = [r["choices"] for r in rows]
            print("   choices per item:", dict(sorted(collections.Counter(len(c) for c in ch).items())))
            ca = [r["correct_answer"] for r in rows]
            print("   correct_answer types:", dict(collections.Counter(kind(x) for x in ca)))
            letters = sum(isinstance(x, str) and re.fullmatch(r"[A-Za-z]", x.strip() or "-") is not None for x in ca)
            print(f"   correct_answer is a single letter in {letters}/{len(ca)} items")
            if isinstance(ch[0], dict):
                print("   choice keys of first item:", sorted(ch[0])[:8])
                inkey = sum(str(r["correct_answer"]) in r["choices"] for r in rows)
                print(f"   correct_answer is a key of choices in {inkey}/{len(rows)}")
            else:
                intext = sum(r["correct_answer"] in r["choices"] for r in rows)
                print(f"   correct_answer equals one of the choices in {intext}/{len(rows)}")
            nota = sum(any("none of the above" in str(c).lower() for c in (r["choices"].values() if isinstance(r["choices"], dict) else r["choices"])) for r in rows)
            print(f"   'none of the above' appears among the choices in {nota}/{len(rows)} items")
        for key in ("question_id", "img_id"):
            if key in rows[0]:
                print(f"   {key}: {len({r[key] for r in rows})} distinct of {len(rows)}")
        if "img_source" in rows[0]:
            print("   img_source:", dict(collections.Counter(r["img_source"] for r in rows)))
        name_key = "img_name" if "img_name" in rows[0] else ("image_name" if "image_name" in rows[0] else None)
        if name_key:
            names = [Path(str(r[name_key])).name for r in rows]
            found = sum(n in jpgs for n in names)
            amb = sum(len(jpgs.get(n, [])) > 1 for n in names)
            print(f"   images resolved by file name: {found}/{len(rows)} ({amb} names matched more than one file)")
        if "positive_labels" in rows[0]:
            lens = collections.Counter(len(r["positive_labels"]) for r in rows)
            print("   positive_labels per item:", dict(sorted(lens.items())))
        print()


if __name__ == "__main__":
    main()
