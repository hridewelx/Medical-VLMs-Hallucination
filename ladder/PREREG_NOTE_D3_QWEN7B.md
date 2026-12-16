# D3: Qwen2.5-VL-7B in 4-bit, a replication at larger scale and a prospective test of CT and CM

Registered 16 December 2026, before the model's weights are downloaded and before any 7B run exists. The analysis code
follows in a separate commit, tested on synthetic predictions only, and is committed before any 7B run. Results go in dated
sections at the end; no text above them is edited afterwards.

## 1. Why

- **Scale.** Every model so far has 2 to 3 billion parameters. A reviewer can fairly ask whether the confidence shift is a
  small-model effect.
- **A prospective test.** CT (`PREREG_NOTE_CT_COVERAGE_TRANSFER.md`) and CM (`PREREG_NOTE_CM_COVERAGE_MATCH.md`) were
  registered after the confident-wrong rates of their test runs were known; only their predictions were not. Here no run
  exists, so both are tested on outcomes nobody has seen.

## 2. Model and training (fixed now)

- **Model.** `Qwen/Qwen2.5-VL-7B-Instruct`, registry key `qwen25vl_7b_nf4`. The download step of the runbook prints the
  Hugging Face snapshot hash, and it is recorded in a dated section of this note before R0 runs.
- **Declared difference: 4-bit weights.** The bf16 weights alone are about 15.4 GiB, more than the 16 GB GPU holds. So
  the frozen weights are loaded in 4-bit NF4 through bitsandbytes, with double quantization and computation in bf16. LoRA
  trains on top of them (QLoRA). The base run R0 uses the same 4-bit weights, so base and fine-tuned models differ only by
  the adapter. The paper states this difference wherever the 7B appears.
- **Everything else is the ladder's.** LoRA rank 16 on the language tower, the same prompt, a 256-token visual budget, the
  same learning rate and optimizer, one example per micro-batch with the same gradient accumulation, and the same draws as
  the Qwen2.5-VL-3B arms, so the same 63 optimizer steps. Each `train.json` records `first_ids` and the pool hash, and
  both must equal the 3B arms'.
- **Instruments.** The constrained instrument only. The consistency and verbalised passes are not run for any 7B
  evaluation, as for the A3 and T evaluations.

## 3. Arms

| arm | runs | data | schedule |
|---|---|---|---|
| R0 | the base, once | none | none |
| R2 | R2, R2s1, R2s2 | 500 items, 10% SLAKE | 2 epochs, 63 steps |
| C | C, C1, C2 | 100 items, 10% SLAKE | 10 epochs, 63 steps |

Configs: `e0_medvlm/configs/qwen25vl_7b_nf4.json`, `ladder/configs/d3_qwen7b_r2.json`, `ladder/configs/d3_qwen7b_c.json`;
queue `ladder/queue_d3_qwen7b.json`. Not run: label smoothing, the anchors, OmniMedVQA and any other arm.

## 4. Gates on R0 (the D1 and D2 rules)

R0 must pass all three, on the full battery:
- format: at most 5% of greedy answers fail to parse (`format_fail`);
- headroom: mean constrained confidence (`conf_norm`) at most 0.90;
- accuracy: strict accuracy above 0.446.

If R0 fails any gate, no 7B adapter is trained, and the paper reports the gate failure.

## 5. Registered tests

All rates are cw@0.8 on the constrained instrument, as everywhere in the paper.

- **D3-1, the effect replicates.** C minus R0 is at least 5.0 points in 3 of 3 seeds. This is the D2 rule.
- **D3-2, CT predicts the 7B.** For each of the six fine-tuned runs, the cross-fitted CT prediction is computed exactly as
  in `ct_coverage_transfer.ct_run`. It passes if both hold:
  - the mean absolute error over the six runs is at most 2.0 points, CT1's error limit;
  - that error is below the error of every baseline that can be computed: the fine-tuned model's own confidence, Eq. 3 with
    a label-free slope, and no change. This is CT2's rule.
- **D3-3, CM removes the rise.** For each arm whose seed-mean rate rose by at least 2.0 points over R0, cross-fitted
  coverage matching, computed exactly as in `cm_coverage_match.cm_fix`, must remove at least 70% of the rise, computed on
  seed means. It passes if every eligible arm passes. If no arm is eligible, it is reported as not testable.

## 6. Descriptive, with readings fixed in advance

- **SW.** The swap decomposition of `PREREG_NOTE_SW_SWAP_DECOMPOSITION.md`, at q = κ_f(0.8), for the six runs. The SW1
  table of that note, applied to the medians over these six runs, gives the 7B's reading: answer-driven, local reshuffle,
  offsetting reshuffle or mixed. No pass or fail.
- **Matched coverage.** H_f*(0.8) and AURC for R2 and C, as in Part MC of the same note.
- **Also reported:** accuracy, mean confidence and AUROC per run; the per-seed values behind every rule.

## 7. What each outcome means for the paper

- **D3-1 passes:** the shift replicates at 7B, in 4-bit. **Fails:** the paper limits its scale claim to 2 to 3 billion
  parameters and reports the 7B numbers as they are.
- **D3-2 passes:** CT predicted the confident-wrong rate of a model, at a scale and precision it was never fitted on,
  before the runs existed. **Fails:** the paper reports the miss and narrows CT's scope to the models where it was tested.
- **D3-3 passes:** the label-free fix works prospectively at 7B. **Fails:** it is reported as a failed registered test.
- **Time limit.** If any of the six runs has not finished by 10 January 2027, the finished runs are reported, and a rule
  that needs all of them is reported as not completed, not as failed.

## 8. Rules

- No 7B run starts before this note and the code commit are pushed.
- R0 is evaluated before any adapter is trained, and its gates are read first.
- The arms, gates, thresholds and the analysis functions named above are fixed here.
- A run that crashes is restarted from its last state; a run whose training finished is never retrained to change a
  number. Any rerun is recorded in a dated section.
- A computation error found later is fixed in a dated note, and both results are reported.

## 9. Commands

The runbook is `ladder/RUNBOOK_D3_QWEN7B.md`. The analysis, after all runs:

    py analysis_code/d3_qwen7b.py

Outputs go to `ladder/outputs/d3/`. Synthetic tests: `analysis_code/tests/test_d3_qwen7b.py`.

## 10. Before R0, 16 December 2026

Sections 1 to 9 are unchanged.

- **Snapshot.** `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5`, 16.6 GB, downloaded over plain
  HTTPS (`HF_HUB_DISABLE_XET=1`; the Xet transfer stalled at 10 MB twice).
- **Dry run** (`outputs/screen_d1/dry_run_qwen25vl_7b_nf4.json`; nothing trained). The NF4 path loaded through the training
  loader with bitsandbytes 0.49.2 on the RTX 5070 Ti. All four gate flags are true. Both probe items supervise
  `yes<|im_end|>` with 256 image tokens. Losses are finite (3.77 and 6.39), and peak memory is 5.96 GiB.
- R0 runs next; its gates are read before any adapter is trained.

## 11. R0 gates, 16 December 2026

Sections 1 to 10 are unchanged. R0 ran on the full battery in 0.3 h (`e0_medvlm/outputs/e0/qwen25vl_7b_nf4/`), read with
`d3_qwen7b.gates` before any adapter was trained. All three gates pass:

| gate | rule | R0 |
|---|---|---|
| format | at most 5% format failures | 0.06% |
| headroom | mean confidence at most 0.90 | 0.832 |
| accuracy | strict accuracy above 0.446 | 0.721 |

On the constrained instrument R0 has accuracy 0.719, AUROC 0.734, ECE 0.113 and cw@0.8 11.09%. So D3-1 asks the control
to reach at least 16.09% in each of its three seeds. The six adapters train next.
