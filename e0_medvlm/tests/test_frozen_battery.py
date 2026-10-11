"""Rebuilds the real battery from a MedHEval clone and checks the freeze hash. Skipped unless a clone is available.

  MEDHEVAL_DIR=/path/to/MedHEval python -m pytest tests/test_frozen_battery.py
"""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from e0.battery import build_items, check_frozen, manifest, nested_subsets
from e0.config import MEDHEVAL_SHA, SUBSET_SIZES

MH = os.environ.get("MEDHEVAL_DIR")


@pytest.mark.skipif(not MH, reason="set MEDHEVAL_DIR to a MedHEval clone at the pinned commit")
def test_real_battery_matches_frozen_hash():
    raw = json.load(open(Path(MH) / "benchmark_data/Visual_Misinterpretation_Hallucination/close-ended/MM-VisHal.json"))
    items, drops = build_items(raw)
    subs = nested_subsets(items, SUBSET_SIZES, seed=0)
    man = manifest(items, subs, MEDHEVAL_SHA)
    check_frozen(man)
    assert man["n_items"] == 3471 and man["n_images"] == 493
    assert man["subsets"]["1000"]["n"] >= 1000 and man["subsets"]["2000"]["n"] >= 2000
