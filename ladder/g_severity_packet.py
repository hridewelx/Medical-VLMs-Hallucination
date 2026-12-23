"""G: build the blinded clinician severity-rating packets from the battery's confident errors.

Two strata, sampled once with a fixed seed (see PREREG_NOTE_G_SEVERITY.md):
  S  the base model's confident errors (R0, cw@0.8): 139 items, 135 of them also confident errors of C with the same answer.
  N  confident errors that only the matched-steps control makes (C seed 0 minus R0): 607 items.
100 items are drawn from each, stratified proportionally by battery tag x question type. The two samples are disjoint by
construction. Packet A holds all 200 in a random order with random codes. Packet B (the retest, sent at least 7 days later)
holds 20 of them, 10 per stratum, re-coded and reshuffled. Raters never see the stratum or the model.

Since 24 December 2026 (note, section 9) packet_A.html shows 100 of the 200 cards, 50 per stratum, in two parts of 50. The cards
keep their registered codes, so key.csv, the sheets and packet B are unchanged. set_100.csv lists them in display order.

    py g_severity_packet.py            # writes ladder/g_severity/
    py g_severity_packet.py --check    # rebuilds in memory and compares with the committed key and sheets

Outputs (ladder/g_severity/):
  key.csv              code -> uid, stratum, packet (commit; do not give the repository to raters)
  sheet_A.csv          rating sheet for raters who prefer a spreadsheet (no model or stratum information)
  sheet_B.csv          the retest sheet
  set_100.csv          the 100 cards raters see: position, part, code (no stratum)
  packet_A.html        self-contained rating packet with images (git-ignored, rebuilt by this script)
  packet_B.html        the retest packet (git-ignored)
  manifest.json        seeds, counts, and sha256 of every output
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "g_severity"
BASE_PRED = REPO / "e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv"
C_PRED = REPO / "ladder/outputs/ladder/qwen25vl_3b/C/eval/predictions.csv"
TAU = 0.8
N_PER_STRATUM = 100
N_RETEST_PER_STRATUM = 10
SEED = 20261214
MAX_SIDE = 640
SET_PER_STRATUM = 50
SET_SEED = 20261224
SET_EXCLUDED = ("A-001",)   # shown as an example in a draft information sheet
EXPECT = {"S": 139, "N": 607, "shared": 135}


def confident_wrong(df):
    return df[(df.conf_norm >= TAU) & (df.correct_c == 0)].copy()


def strata(base, c):
    wb, wc = confident_wrong(base), confident_wrong(c)
    shared = wb.merge(wc[["uid", "pred_c"]], on="uid", suffixes=("", "_c"))
    assert len(wb) == EXPECT["S"] and len(shared) == EXPECT["shared"], (len(wb), len(shared))
    assert (shared.pred_c == shared.pred_c_c).all(), "a shared confident error has a different answer under C"
    n = wc[~wc.uid.isin(wb.uid)].copy()
    assert len(n) == EXPECT["N"], len(n)
    wb["stratum"], n["stratum"] = "S", "N"
    return wb, n


def proportional_sample(df, k, rng):
    """Stratified by subtype x question_type, proportional allocation, largest-remainder rounding."""
    cells = df.groupby(["subtype", "question_type"]).size().sort_index()
    exact = cells / cells.sum() * k
    alloc = np.floor(exact).astype(int)
    rem = (exact - alloc).sort_values(ascending=False, kind="stable")
    for key in rem.index[: k - alloc.sum()]:
        alloc[key] += 1
    picks = []
    for (sub, qt), m in alloc.items():
        pool = sorted(df[(df.subtype == sub) & (df.question_type == qt)].uid)
        picks += rng.sample(pool, int(m))
    return df[df.uid.isin(picks)].copy(), alloc


def image_path(row):
    if row.source == "SLAKE":
        return REPO / "e0_medvlm/data/slake/imgs" / row.img_name
    return REPO / "e0_medvlm/data/vqarad" / row.img_name


def image_b64(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def answer_text(row, which):
    val = row.gold if which == "gold" else row.pred_c
    if row.question_type == "binary":
        return str(val).capitalize()
    opts = ast.literal_eval(str(row.options))
    return f"{val}. {opts.get(str(val), '?')}"


def options_text(row):
    if row.question_type == "binary":
        return ""
    opts = ast.literal_eval(str(row.options))
    return "; ".join(f"{k}. {v}" for k, v in opts.items())


def build(base, c):
    rng = random.Random(SEED)
    s_all, n_all = strata(base, c)
    s, alloc_s = proportional_sample(s_all, N_PER_STRATUM, rng)
    n, alloc_n = proportional_sample(n_all, N_PER_STRATUM, rng)
    items = pd.concat([s, n]).sort_values("uid").reset_index(drop=True)
    order = list(range(len(items)))
    rng.shuffle(order)
    items = items.iloc[order].reset_index(drop=True)
    items["code"] = [f"A-{i + 1:03d}" for i in range(len(items))]
    items["packet"] = "A"
    retest = pd.concat([
        items[items.stratum == st].sample(N_RETEST_PER_STRATUM, random_state=SEED + i)
        for i, st in enumerate(["S", "N"])
    ]).sample(frac=1, random_state=SEED + 7).reset_index(drop=True)
    retest = retest.assign(retest_of=retest.code, code=[f"B-{i + 1:02d}" for i in range(len(retest))], packet="B")
    key = pd.concat([items.assign(retest_of=""), retest])[
        ["code", "packet", "retest_of", "uid", "stratum", "source", "subtype", "question_type", "gold", "pred_c", "conf_norm"]]
    alloc = {"S": {f"{a}|{b}": int(v) for (a, b), v in alloc_s.items()},
             "N": {f"{a}|{b}": int(v) for (a, b), v in alloc_n.items()}}
    return items, retest, key, alloc


def pick_100(items, retest):
    """Section 9: 50 cards per stratum from the registered 200, the 20 retest cards included, proportional over the cells.

    A cell gets its largest-remainder share of 50, or its number of retest cards if that is larger; the excess comes off the
    stratum's largest cell. Two parts of 50 hold 25 cards per stratum each. The order inside a part is random."""
    rng = random.Random(SET_SEED)
    keep, parts, alloc = set(retest.retest_of), ([], []), {}
    for st in ("S", "N"):
        d = items[items.stratum == st]
        cells = d.groupby(["subtype", "question_type"]).code.apply(list).sort_index()
        exact = cells.str.len() / len(d) * SET_PER_STRATUM
        m = np.floor(exact).astype(int)
        for c in (exact - m).sort_values(ascending=False, kind="stable").index[: SET_PER_STRATUM - m.sum()]:
            m[c] += 1
        m = m.combine(cells.apply(lambda codes: len(keep & set(codes))), max)
        while m.sum() > SET_PER_STRATUM:
            m[m.idxmax()] -= 1
        picks = []
        for c, codes in cells.items():
            fixed = sorted(keep & set(codes))
            pool = sorted(set(codes) - keep - set(SET_EXCLUDED))
            picks += fixed + rng.sample(pool, int(m[c]) - len(fixed))
        rng.shuffle(picks)
        half = SET_PER_STRATUM // 2
        parts[0].extend(picks[:half]), parts[1].extend(picks[half:])
        alloc[st] = {f"{a}|{b}": int(v) for (a, b), v in m.items()}
    for x in parts:
        rng.shuffle(x)
    out = pd.DataFrame([(k, code) for k, x in enumerate(parts, 1) for code in x], columns=["part", "code"])
    out.insert(0, "position", range(1, len(out) + 1))
    return out, alloc


def sheet(df):
    return pd.DataFrame({"code": df.code, "question": df.question,
                         "options": [options_text(r) for r in df.itertuples()],
                         "ai_answer": [answer_text(r, "pred") for r in df.itertuples()],
                         "reference_answer": [answer_text(r, "gold") for r in df.itertuples()],
                         "rating_1_2_3": "", "cannot_rate_reason": "", "comment": ""})


TEMPLATE = Path(__file__).resolve().parent / "g_severity_packet_template.html"


def packet_html(df, pid, parts=1):
    """One card per screen (g_severity_packet_template.html). df is in display order; parts > 1 adds a break between equal parts."""
    cards = [{"code": r.code, "q": str(r.question), "opts": options_text(r), "ai": answer_text(r, "pred"), "ref": answer_text(r, "gold"),
              "img": image_b64(image_path(r))} for r in df.itertuples()]
    n = len(cards)
    length = (f"There are {n} cards, about 30 seconds each, in {parts} parts of {n // parts}. You can stop after any card and continue later."
              if parts > 1 else f"There are {n} cards, about 30 seconds each.")
    data = json.dumps({"pid": pid, "part": n // parts, "store": f"gsev-{pid}-{n}-{SET_SEED}", "cards": cards}).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("%PID%", pid).replace("%LENGTH%", length).replace("%DATA%", data)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with the committed key and sheets")
    ap.add_argument("--no-html", action="store_true")
    a = ap.parse_args()
    base, c = pd.read_csv(BASE_PRED), pd.read_csv(C_PRED)
    items, retest, key, alloc = build(base, c)
    sa, sb = sheet(items), sheet(retest)
    set100, set_alloc = pick_100(items, retest)
    if a.check:
        ok = (pd.read_csv(OUT / "key.csv", keep_default_na=False).astype(str).equals(key.astype(str).reset_index(drop=True))
              and pd.read_csv(OUT / "sheet_A.csv", keep_default_na=False).astype(str).equals(sa.astype(str))
              and pd.read_csv(OUT / "set_100.csv").equals(set100))
        print("key, sheets and the 100-card set match the committed files" if ok else "MISMATCH with the committed files")
        raise SystemExit(0 if ok else 1)
    OUT.mkdir(exist_ok=True)
    key.to_csv(OUT / "key.csv", index=False)
    sa.to_csv(OUT / "sheet_A.csv", index=False)
    sb.to_csv(OUT / "sheet_B.csv", index=False)
    set100.to_csv(OUT / "set_100.csv", index=False)
    files = ["key.csv", "sheet_A.csv", "sheet_B.csv", "set_100.csv"]
    if not a.no_html:
        (OUT / "packet_A.html").write_text(packet_html(set100.merge(items, on="code", how="left", validate="one_to_one"), "A", parts=2), encoding="utf-8")
        (OUT / "packet_B.html").write_text(packet_html(retest, "B"), encoding="utf-8")
        files += ["packet_A.html", "packet_B.html"]
    manifest = {"seed": SEED, "tau": TAU, "base_predictions": BASE_PRED.relative_to(REPO).as_posix(),
                "c_predictions": C_PRED.relative_to(REPO).as_posix(), "stratum_sizes": {"S": EXPECT["S"], "N": EXPECT["N"]},
                "shared_with_C": EXPECT["shared"], "sampled": {"S": int((items.stratum == "S").sum()),
                "N": int((items.stratum == "N").sum())}, "retest": len(retest), "allocation": alloc,
                "set_100": {"seed": SET_SEED, "excluded": list(SET_EXCLUDED), "parts": 2, "allocation": set_alloc},
                "sha256": {f: sha(OUT / f) for f in files}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["stratum_sizes", "sampled", "retest", "allocation"]}, indent=1))
    for f in files:
        print(f, (OUT / f).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
