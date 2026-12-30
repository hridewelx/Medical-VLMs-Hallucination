"""Integrity and structure of the MedVH archive: checksums, row counts and column names. Never prints a row.

  py inspect_medvh.py --zip medvh.zip --out data/medvh

DATA USE AGREEMENT: keep rows, images and text off chats and APIs.
"""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

csv.field_size_limit(sys.maxsize)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if not out.exists() or not any(out.iterdir()):
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(out)
        print("extracted to", out)
    files = [p for p in out.rglob("*") if p.is_file()]
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")

    sums = next((p for p in files if p.name.upper() == "SHA256SUMS.TXT"), None)
    if sums:
        bad = missing = ok = 0
        for line in open(sums, encoding="utf-8"):
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            h, rel = parts[0], parts[1].lstrip("*").strip()
            p = sums.parent / rel
            if not p.exists():
                missing += 1
            elif sha256(p) == h:
                ok += 1
            else:
                bad += 1; print("CHECKSUM MISMATCH:", rel)
        print(f"SHA256SUMS: {ok} ok, {bad} mismatched, {missing} missing")
    else:
        print("no SHA256SUMS.txt found")

    print("\nstructure (names and counts only):")
    for p in sorted(files):
        rel = p.relative_to(out)
        suf = p.suffix.lower()
        try:
            if suf in (".csv", ".tsv"):
                with open(p, newline="", encoding="utf-8") as f:
                    rd = csv.reader(f, delimiter="\t" if suf == ".tsv" else ",")
                    head = next(rd); n = sum(1 for _ in rd)
                print(f"  {rel}: {n} rows; columns {head}")
            elif suf == ".json":
                d = json.load(open(p, encoding="utf-8"))
                if isinstance(d, list):
                    print(f"  {rel}: list of {len(d)}; keys of first {sorted(d[0]) if d and isinstance(d[0], dict) else type(d[0]).__name__ if d else '-'}")
                else:
                    print(f"  {rel}: object; keys {sorted(d)[:30]}")
            elif suf == ".jsonl":
                with open(p, encoding="utf-8") as f:
                    first = json.loads(next(f)); n = 1 + sum(1 for _ in f)
                print(f"  {rel}: {n} records; keys {sorted(first)}")
        except Exception as e:
            print(f"  {rel}: could not summarise ({type(e).__name__})")
    kinds = {}
    for p in files:
        kinds[p.suffix.lower() or "(none)"] = kinds.get(p.suffix.lower() or "(none)", 0) + 1
    print("\nfile types:", kinds)


if __name__ == "__main__":
    main()
