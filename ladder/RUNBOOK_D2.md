# Runbook: D2 replication (InternVL3.5-2B and Qwen3-VL-2B)

Rules: `D1_DECISION.md` section 1 and `D2_QWEN3VL_NOTE.md`. Results: `D2_RESULTS.md`.

| step | time | InternVL3.5-2B | Qwen3-VL-2B |
|---|---|---|---|
| 1. dry run | 2 min | `py dry_run_d2.py --model internvl35_2b` | `py dry_run_d2.py --model qwen3vl_2b` |
| 2. base run, from `e0_medvlm/` | 1 to 2 h | `py scripts/05_run_passes.py --config configs/internvl35_2b.json` | same, with `configs/qwen3vl_2b.json` |
| 3. base report, from `e0_medvlm/` | 1 min | `py scripts/06_report.py --config configs/internvl35_2b.json` | same, with `configs/qwen3vl_2b.json` |
| 4. smoothing cap | 5 min | `py base_gold_prob.py --config configs/d2_internvl35_lsa.json --rung LSA --compare-eval-labels` | same, with `configs/d2_qwen3vl_lsa.json` |
| 5. R2 and C | 6 to 9 h | `py run_queue.py --jobs queue_d2.json` | `py run_queue.py --jobs queue_d2_qwen3vl.json` |
| 6. LSA | 3 h | `py run_queue.py --jobs queue_d2_lsa.json` | `py run_queue.py --jobs queue_d2_qwen3vl_lsa.json` |

Commands run from `ladder/` unless stated, one GPU job at a time. After a crash, run the same command again.

Check:

- Step 1: all `gate_readout` flags are true, the supervised text is the answer plus the end-of-turn token, and an image takes
  about 256 tokens.
- Step 3: n = 3,471 and mean confidence at most 0.90. Above that the model fails the headroom gate; do not retry with another
  prompt.
- Step 4: the caps are 0.8124 (InternVL, `p_bar` 0.6248) and 0.8161 (Qwen3-VL, `p_bar` 0.6322). They are set in `MODEL_CAPS`.
- Steps 5 and 6: `rc: 0` in `queue_log.jsonl` and 63 `optimizer_steps` in `train.json`.

Do not lower the batch size or switch to 4-bit if memory runs out. The MedHEval-style column is a parser artifact on
multiple-choice items (it matches option text against a single letter); use `correct_c`.
