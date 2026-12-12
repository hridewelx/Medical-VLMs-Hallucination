"""Every committed queue_*.json routes each job to the script that understands its flags. No GPU.

A job without "kind" goes to run_rung.py, which rejects --cap and --margin-* (argparse), so a missing kind fails the whole
queue at its first job. Caught here on CPU instead."""
import json
from pathlib import Path

import pytest

LADDER = Path(__file__).resolve().parents[1]
QUEUES = sorted(LADDER.glob("queue_*.json"))
KINDS = {"rung", "draw", "distill", "margin", "labelsmooth"}


def jobs():
    for q in QUEUES:
        for i, job in enumerate(json.load(open(q, encoding="utf-8"))):
            yield pytest.param(job, id=f"{q.name}[{i}]")


@pytest.mark.parametrize("job", list(jobs()))
def test_job_kind_matches_its_flags_and_config_exists(job):
    kind, extra = job.get("kind", "rung"), job.get("extra", [])
    assert kind in KINDS
    assert (LADDER / job["config"]).exists(), job["config"]
    if "--cap" in extra:
        assert kind == "labelsmooth", f"{job['rung']}: --cap needs kind 'labelsmooth', got {kind!r}"
    if any(str(x).startswith("--margin-") for x in extra):
        assert kind == "margin", f"{job['rung']}: --margin-* needs kind 'margin', got {kind!r}"
    if kind == "draw":
        assert (LADDER / job["draw"]).exists(), job["draw"]
