"""The train.json `margin` block and post-run sanity checks. No torch, no model.

Imports:     hashlib, pathlib.
Imported by: train_margin.py.
The seven keys kind, weight, teacher, n_answer_rows, mean_penalty, mean_margin_gap, script_sha256 are read by
downstream parsers: do not rename them. script_sha256 covers train_margin.py AND every m1/*.py. The rest is diagnostics.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def source_hash(script_file):
    """Hash of the entry script plus every m1/*.py next to it: a change to any module changes the recorded hash."""
    script = Path(script_file)
    h = hashlib.sha256(script.read_bytes())
    for p in sorted((script.parent / "m1").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def margin_block(stats, weight, script_file, level="class", norm="token"):
    """level and norm describe the arm that ran. They are recorded as given, because literals here would label a
    token-level run as class_level and defeat the point of recording it."""
    n = max(stats["answer_rows"], 1)
    return {
        "kind": "one_sided",
        "weight": weight,
        "teacher": "adapter_off",
        "n_answer_rows": stats["answer_rows"],
        "mean_penalty": round(stats["penalty_sum"] / n, 6),
        "mean_margin_gap": round(stats["gap_sum"] / n, 6),
        "script_sha256": source_hash(script_file),
        "margin": f"{level}_level",
        "normalisation": "per_supervised_token" if norm == "token" else "mean_over_answer_rows",
        "n_first_rows": stats["first_rows"],
        "skipped": dict(stats["skipped"]),
        "skipped_first_tokens_top10": stats["skipped_tokens"].most_common(10),
        "answer_rows_by_label": dict(stats["by_label"]),
        "class_sizes": stats["class_sizes"],
        "teacher_in_eval_mode": bool(stats["teacher_dropout"]),
        "base_dropout_found": stats["teacher_dropout"],
    }


def suspect_skips(stats):
    """Single-token answers that matched no class although their text IS a label: a class missed a variant."""
    labels = {l.lower() for l in stats["labels"]}
    return sorted(t for t in stats["skipped_tokens"] if t.strip().lower() in labels)
