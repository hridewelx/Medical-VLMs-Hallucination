"""G: the repeat set for a rater who rated part of the 200 cards (PREREG_NOTE_G_SEVERITY.md section 11).

    py g_severity_retest.py FIRST.csv            # -> g_severity/retest_rated.csv and packet_B_retest.html
    py g_severity_retest.py FIRST.csv --check    # compare a new draw with retest_rated.csv

20 cards, 10 per stratum, from those FIRST.csv rates 1, 2 or 3: the registered retest cards first, the rest at random.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

import g_severity_packet as G

SEED = 20261225
PER_STRATUM = 10
LIST = "retest_rated.csv"


def draw(first: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """The 20 key rows of the repeat set, in display order."""
    a = key[key.packet == "A"].drop(columns="retest_of")
    usable = set(first.code[first.rating.isin(["1", "2", "3"])]) - set(G.SET_EXCLUDED)
    registered = set(key.retest_of[key.packet == "B"])
    rng = random.Random(SEED)
    chosen = []
    for st in ("S", "N"):
        pool = sorted(c for c in a.code[a.stratum == st] if c in usable)
        kept = [c for c in pool if c in registered]
        chosen += kept + rng.sample([c for c in pool if c not in registered], PER_STRATUM - len(kept))
    rng.shuffle(chosen)
    rows = a.set_index("code").loc[chosen].reset_index().rename(columns={"code": "retest_of"})
    rows["code"] = [f"B-{21 + i}" for i in range(len(rows))]
    rows["packet"] = "B"
    return rows[list(key.columns)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("first", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    first = pd.read_csv(a.first, dtype=str, keep_default_na=False)
    key = pd.read_csv(G.OUT / "key.csv", dtype={"retest_of": str}, keep_default_na=False)
    rows = draw(first, key)
    if a.check:
        ok = pd.read_csv(G.OUT / LIST, dtype={"retest_of": str}, keep_default_na=False).equals(rows.reset_index(drop=True))
        print("the draw matches retest_rated.csv" if ok else "MISMATCH with retest_rated.csv")
        return 0 if ok else 1

    items = G.build(pd.read_csv(G.BASE_PRED), pd.read_csv(G.C_PRED))[0]
    cards = rows[["code", "uid"]].merge(items.drop(columns="code"), on="uid", how="left", validate="one_to_one")
    rows.to_csv(G.OUT / LIST, index=False)
    page = G.OUT / "packet_B_retest.html"
    page.write_text(G.packet_html(cards, "B"), encoding="utf-8")
    kept = rows.retest_of.isin(set(key.retest_of[key.packet == "B"])).sum()
    print(f"{len(rows)} cards, {kept} of them registered retest cards; strata {rows.stratum.value_counts().to_dict()}")
    print(f"{LIST} sha256 {G.sha(G.OUT / LIST)}\n{page.name} sha256 {G.sha(page)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
