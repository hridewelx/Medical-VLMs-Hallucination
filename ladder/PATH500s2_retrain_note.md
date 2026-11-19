# PATH500s2: the first save was corrupt, and no number from it was ever computed

Written after the retrain was committed as `25b2b68`. This records what was corrupt and whether
any result from the first attempt was seen before it was retrained, because a choice between two runs of the
same rung would be a degree of freedom in the result.

## What was corrupt

The first `PATH500s2` run failed inside `run_queue.py` on 2026-11-18, recorded as `PATH500s2 seed 2 rc 1, 0.5 min`
in `queue_log.jsonl`. It died at adapter load:

```
safetensors._safetensors_rust.SafetensorError: Error while deserializing header:
invalid JSON in header: EOF while parsing a value at line 1 column 0
```

The directory held a plausible-looking but entirely empty output:

| item | state |
|---|---|
| `adapter/adapter_model.safetensors` | 119,809,088 bytes (the normal size for this adapter), header length field **0**, first 1024 bytes all `0x00` |
| `train.json` | zero-filled, `JSONDecodeError: Expecting value: line 1 column 1 (char 0)` |
| `pilot_work/results`, `pilot_work/runs` | empty directories |
| `eval/` | no `predictions.csv`, no `run_info.json` |

So the file metadata and size were written but the data never was: the signature of the process being killed
while `save_pretrained` was flushing, not of a disk-full condition (E: had 193 GB free). A scan of all 53
output directories for the same damage (unparseable `train.json`, zero adapter header, prediction rows not
3,471) found `PATH500s2` alone; nothing committed elsewhere is affected.

## Why no number from the first attempt exists

Evaluation never started: the run died in `AdapterRunner.load()`, before a single forward pass, and `eval/`
contains no predictions file and no `run_info.json`. Nothing in the first attempt produced a cw@0.8 value,
accuracy, ECE, or adapter fingerprint, so **no metric from it was computed, printed or read** — by the
operator or by an agent. There was consequently no opportunity to compare attempts and keep the better one.

The repair was forced rather than chosen: delete the directory (which is also what made `run_queue.py` stop
classifying the rung as "trained but not fully evaluated") and retrain from seed 2, which regenerates the same
draws deterministically. The retrained run is on record as `PATH500s2 seed 2 rc 0, 47.2 min` and is what
`25b2b68` commits. Its integrity checks pass: adapter header 74808, `train.json` parses and carries
`pool_sha256` `d8d537…`, 3,471 prediction rows, `partial` false.

If the paper's reproducibility section needs one sentence on this, it is: the seed-2 run of the 100%
PathVQA arm was retrained once after a corrupt adapter save that produced no evaluation output, so the
reported number is from the only attempt that ever reached evaluation.
