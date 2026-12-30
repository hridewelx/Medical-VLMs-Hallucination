# PATH500s2 was retrained after a corrupt save

The first run (18 November 2026, `rc 1` in `queue_log.jsonl`) was killed while saving. The adapter file had its normal size but
was all zeros, and `train.json` could not be read. Evaluation stopped at loading the adapter, so no metric was computed or seen
for that run, and there was no choice between two results.

The folder was deleted and seed 2 was retrained on the same draw (`rc 0`, committed as `25b2b68`). The new adapter and
`train.json` are intact, and all 3,471 predictions are present. A scan of all 53 output folders found no other damaged save.
