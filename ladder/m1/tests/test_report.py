import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from m1 import legacy, margin, report
from m1.tests.fakes import FakeTok, batch4, hooked, sharpen_yes

LADDER = Path(__file__).resolve().parents[2]


def test_margin_block_keeps_downstream_keys_and_is_json():
    ids, labels = batch4()
    pm, fwd, stats = hooked(1.0)
    sharpen_yes(pm)
    fwd(input_ids=ids, labels=labels)
    blk = report.margin_block(stats, 0.1, LADDER / "train_margin.py")
    for k in ("kind", "weight", "teacher", "n_answer_rows", "mean_penalty", "mean_margin_gap", "script_sha256"):
        assert k in blk
    assert (blk["kind"], blk["teacher"], blk["n_answer_rows"]) == ("one_sided", "adapter_off", 2)
    assert blk["mean_penalty"] == pytest.approx(2.0, abs=1e-5) and len(blk["script_sha256"]) == 16
    assert blk["skipped_first_tokens_top10"] == [("Lung", 1)] and blk["answer_rows_by_label"] == {"yes": 1, "no": 1}
    assert blk["teacher_in_eval_mode"] is False and blk["base_dropout_found"] == []
    json.dumps(blk)


def test_suspect_skips():
    stats = {"labels": ["yes", "no", "A"], "skipped_tokens": Counter({"Lung": 3, " Yes": 1, "no": 2})}
    assert report.suspect_skips(stats) == [" Yes", "no"]
    assert report.suspect_skips({"labels": ["yes"], "skipped_tokens": Counter({"Lung": 3})}) == []


def test_legacy_names_still_work_and_differ_from_the_evaluations_classes():
    yes, no, letters = legacy.build_valid_sets(FakeTok(), "ABCD")
    assert 7 not in yes and 16 not in no and 22 not in letters        # variants the evaluation counts
    assert legacy.other_answers(1, yes, no, letters) == sorted(no) and legacy.other_answers(50, yes, no, letters) is None


def test_entry_point_reexports_old_names():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # ladder/
    import train_margin
    assert train_margin.other_answers is legacy.other_answers
    assert train_margin.build_valid_sets is legacy.build_valid_sets
    assert train_margin.margin_penalty is margin.margin_penalty
    assert train_margin.DEFAULT_WEIGHT == 0.10


def test_source_hash_covers_the_whole_package(tmp_path):
    import shutil
    copy = tmp_path / "ladder"
    # source_hash reads only the entry script and m1/*.py, so copy just those. Copying all of ladder/ also copied
    # outputs/ (adapter weights, about 26 GB by December 2026) into the temp folder on every run.
    copy.mkdir()
    shutil.copy2(LADDER / "train_margin.py", copy / "train_margin.py")
    shutil.copytree(LADDER / "m1", copy / "m1", ignore=shutil.ignore_patterns("__pycache__", "tests", ".pytest_cache"))
    h0 = report.source_hash(copy / "train_margin.py")
    assert h0 == report.source_hash(copy / "train_margin.py") == report.source_hash(LADDER / "train_margin.py")
    (copy / "m1" / "margin.py").write_text((copy / "m1" / "margin.py").read_text() + "\n# edited\n")
    assert report.source_hash(copy / "train_margin.py") != h0
