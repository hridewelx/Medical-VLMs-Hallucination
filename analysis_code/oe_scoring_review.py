"""OE scoring review (exploratory, not registered; PREREG_NOTE_OE_OPEN_ENDED.md, 23 December 2026). CPU.

  py analysis_code/oe_scoring_review.py

Reads the tag given to every confident error (scoring_review_marks.csv: right, debatable or wrong) and recomputes the rise of C
over R0 with the answers tagged right removed from the errors, and with the debatable ones removed as well."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "ladder" / "outputs" / "oe" / "summary"
RUNS, C = ["R0", "CRT", "C1RT", "C2RT", "R2RT", "R2s1RT", "R2s2RT"], ["CRT", "C1RT", "C2RT"]
READINGS = {"as registered": {"right", "debatable", "wrong"}, "right removed": {"debatable", "wrong"}, "right and debatable removed": {"wrong"}}


def review(scored: pd.DataFrame, marks: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    d = scored.assign(cw=(scored.conf_norm >= 0.8) & (scored.correct_c == 0)).merge(marks, on=["uid", "run"], how="left")
    assert d[d.cw].tag.notna().all() and d[~d.cw].tag.isna().all(), "every confident error, and nothing else, has a tag"
    rows = []
    for s, x in d.groupby("set", sort=False):
        for name, keep in READINGS.items():
            e = x.assign(e=(x.cw & x.tag.isin(keep)).astype(float)).pivot(index=["image_key", "uid"], columns="run", values="e")
            diff = (e[C].mean(axis=1) - e["R0"]).groupby(level="image_key").agg(["sum", "size"]).to_numpy()
            i = np.random.default_rng(0).integers(0, len(diff), (n_boot, len(diff))); b = diff[i, 0].sum(1) / diff[i, 1].sum(1)
            rate = 100 * e.mean()
            rows.append({"set": s, "reading": name, **{f"cw_{r}": rate[r] for r in RUNS}, "min_seed_rise": (rate[C] - rate["R0"]).min(),
                         "mean_rise": rate[C].mean() - rate["R0"], "lo": 100 * np.quantile(b, 0.025), "hi": 100 * np.quantile(b, 0.975)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = review(pd.read_csv(OUT / "scored.csv", keep_default_na=False), pd.read_csv(OUT / "scoring_review_marks.csv"))
    t.to_csv(OUT / "scoring_review.csv", index=False, float_format="%.3f"); print(t.round(2).to_string(index=False))
