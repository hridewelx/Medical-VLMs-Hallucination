# ladder

Fine-tunes Qwen2.5-VL-3B on a deduplicated public pool and evaluates every run on the frozen battery. The training loop comes
from `pilot/` and the evaluation from `e0_medvlm/`. Claims and their status are in [CLAIMS.md](CLAIMS.md).

All numbers use the constrained instrument: `conf_norm` scored against `correct_c`. `--instrument conf_first` gives the
secondary, format-sensitive view.

## Arms

LoRA rank 16, learning rate 1e-4, accumulation 16, seeds 0 to 2. The mix is 10% SLAKE and 90% PathVQA unless stated. Rates are
seed means of `cw@0.8`; the base is at 4.00% with accuracy 0.662.

| arm | what changes | items | epochs | steps | cw@0.8, 3 seeds | 5 seeds | acc |
|---|---|---|---|---|---|---|---|
| R1 | scale | 100 | 2 | 13 | 5.01 | | 0.683 |
| R2 | scale | 500 | 2 | 63 | 10.45 | 10.33 | 0.663 |
| R3 | scale | 2,000 | 2 | 250 | 9.51 | 10.22 | 0.664 |
| R4 | scale | 10,000 | 2 | 1,250 | 10.80 | | 0.648 |
| C | R1's items, R2's steps | 100 | 10 | 63 | 22.62 | 23.50 | 0.679 |
| S1000 | twice the data, one pass | 1,000 | 1 | 63 | 5.42 | | 0.665 |
| S500 | 100% SLAKE | 500 | 2 | 63 | 6.75 | | 0.675 |
| MIX500 | 50% SLAKE | 500 | 2 | 63 | 8.82 | | 0.673 |
| PATH500 | 0% SLAKE | 500 | 2 | 63 | 13.07 | | 0.643 |
| RADB500 (B500) | SLAKE, about ten cells | 500 | 2 | 63 | 8.25 | | 0.687 |
| RADC500 (C500) | SLAKE, one cell | 500 | 2 | 63 | 6.90 | | 0.681 |
| LRA500 | learning rate 5e-5 | 500 | 2 | 63 | 5.75 | | 0.683 |
| LRB500 | learning rate 2e-4 | 500 | 2 | 63 | 16.78 | | 0.632 |
| DIST500 | R2 with a KL anchor to the base | 500 | 2 | 63 | 5.11 | 4.84 | 0.662 |
| DIST2000 | R3 with the anchor | 2,000 | 2 | 250 | 3.51 | 3.36 | 0.675 |
| EP1 | R2's items, 1 epoch | 500 | 1 | 32 | 4.25 | | 0.682 |
| EP10 | R2's items, 10 epochs | 500 | 10 | 313 | 23.70 | | 0.663 |
| DISTC | C with the anchor | 100 | 10 | 63 | 4.94 | | 0.666 |
| DISTL025, 05, 2, 4 | anchor weight 0.25, 0.5, 2, 4 | 500 | 2 | 63 | 7.73, 6.10, 4.30, 3.97 | 3.87 (weight 4) | 0.659 to 0.666 |
| LSA | label smoothing, cap 0.776 | 500 | 2 | 63 | 2.24 | 2.57 | 0.677 |
| LSB | label smoothing, cap 0.641 | 500 | 2 | 63 | 1.31 | | 0.670 |
| M1, M1REG | margin penalty, two weightings | 500 | 2 | 63 | 3.68, 2.76 | | 0.670, 0.667 |

Seeds add a suffix (`R2s1`), except for the control (`C1`, `C2`). `RT` marks a retrained adapter. The replication models have
their own folders under `outputs/ladder/`; their results are in [D2_RESULTS.md](D2_RESULTS.md) and `PREREG_NOTE_D3_QWEN7B.md`.

## Run

```
py train_pool.py --config configs/ladder.json                       # pool, deduplicated against the battery
py run_rung.py   --config configs/ladder.json  --rung R1            # train and evaluate one arm
py run_rung.py   --config configs/control.json --rung C
py run_queue.py  --jobs queue_distill.json                          # several jobs; rerun after a crash
py reproduce_tables.py                                              # rebuild every table and compare
```

`run_queue.py --dry-run` prints a queue's commands. A file named `STOP` in this folder stops a queue between jobs. Adapter
weights are not tracked.

| scripts | purpose |
|---|---|
| `train_rung.py`, `train_draw.py`, `train_distill.py`, `train_labelsmooth.py`, `train_margin.py` | training, one per arm type |
| `eval_rung.py`, `eval_e1.py`, `eval_oe.py`, `eval_medvh.py` | evaluation on the battery, unexposed images, open-ended questions, MedVH |
| `primary_table.py`, `arms_table.py`, `paired_stats.py`, `temperature_xfit.py`, `transplant_decomp.py`, `t_arms_summary.py` | tables |
| `h2_contrast.py`, `distill_contrast.py`, `mix_contrast.py`, `claims_holm.py`, `medvh_table.py` | registered tests |
| `build_memorization_sets.py`, `memorization_*.py` | memorization checks |
| `g_severity_packet.py`, `g_severity_retest.py`, `g_severity_analysis.py` | clinician severity rating |
| `check_retrain.py`, `composition_check.py`, `claims_check.py` | consistency checks |

## Pre-registration

These notes are kept as they were committed. Results are added only as new dated sections.

| note | question | outcome |
|---|---|---|
| `PREREG_R3_R4.md` | scale, H1, H2, learning rate, H3, anchor, source mix | only the anchor survives Holm correction; H2 reversed, H3 not supported |
| `PREREG_ADDENDUM_2026-12.md` | T1 to T4 | epoch sweep and DISTC pass; cap check fails; smoothing beats the anchor; margin gives no gain |
| `D1_DECISION.md`, `D2_QWEN3VL_NOTE.md` | second models | all four replication rules pass |
| `PREREG_NOTE_M1_class_margin.md`, `PREREG_NOTE_M1REG_reading.md` | margin definitions | no gain |
| `PREREG_NOTE_E3_A3.md` | more seeds for DISTL4; interpolation | interpolation does not match smoothing |
| `PREREG_NOTE_K_SHARPENING.md` | sharpening model | loss predicts the slope; the slope does not predict `cw@0.8` |
| `PREREG_NOTE_E1_OM7.md` | unexposed images | pass |
| `PREREG_NOTE_E1M_OTHER_MODELS.md` | unexposed images, added models | pass at 7B; both 2B models not testable |
| `PREREG_NOTE_CT_COVERAGE_TRANSFER.md` | coverage transfer | both rules pass |
| `PREREG_NOTE_CM_COVERAGE_MATCH.md` | coverage matching | matching passes; comparison with a DACA-style temperature fails |
| `PREREG_NOTE_SW_SWAP_DECOMPOSITION.md` | why coverage transfer holds | readings only |
| `PREREG_NOTE_D3_QWEN7B.md` | 7B in 4-bit | all rules pass |
| `PREREG_NOTE_FC_FORECAST.md` | forecast before training | pilot passes; main test fails |
| `PREREG_NOTE_OE_OPEN_ENDED.md` | open-ended answers | both rules pass |
| `PREREG_NOTE_G_SEVERITY.md` | clinician severity rating | analysis pending |
| `MEDVH_MAPPING.md` | MedVH task categories | definitions only |

Two readings were registered in this README. Their original wording is kept.

**Control C** (commit `1f9f54f`, before any arm ran):

> The matched-steps control trains R1's 100 examples for 10 epochs (~63 steps, like R2). Three seeds
> on R1, R2, and the control.
>
> - **Control ≈ R2:** the effect tracks optimizer steps, not data. Reword the claim as training
>   duration, not data scale.
> - **Control ≈ R1, both well below R2:** data amount matters. This licenses "data scale".
> - **Between:** report it as mixed.
> - Caveat: 10 epochs on 100 items may overfit, so a control-R2 match could also be memorization.

C landed far above both, which none of these covers. The epoch sweep (EP1, R2, EP10) was registered later to test revisits.

**S500 and S1000** (`2289845`; both arms are post hoc, only this rule was fixed before they ran):

> **Stop rule, written before the runs.** Compare the seed-0 constrained `cw@0.8` with R2's seed
> spread (10.08–10.89%, a 0.81-point band):
>
> - inside the band: stop at seed 0 and report a null;
> - more than 2.4 points (3× the band) outside it: run seeds 1–2;
> - outside the band but within 2.4 points: report as inconclusive at seed 0.

Seed 0 gave 5.56% (S500) and 4.96% (S1000), so seeds 1 and 2 were run for both.

## Data

- **Pool:** 19,987 items after removing every item whose image or question matches the battery (`pool_report.json`). Images
  within 4 dHash bits count as matches. Only 5 of 1,793 VQA-RAD items survive, so VQA-RAD is not a training source.
- **Mix:** smaller rungs are prefixes of larger ones, with a fixed 10% SLAKE share. About 47% of the pool is open-ended, while
  the battery is closed-ended.
- **MedVH:** credentialed. Only aggregates are committed. To rebuild them, get MedVH from PhysioNet, then run `medvh_items.py`,
  `eval_medvh.py` and `medvh_table.py`.

## Memorization

S1000 is not more confident on its own training items than on held-out ones, relative to the base (difference-in-differences
-0.008 [-0.031, +0.013], 476 items per split). R2 is borderline (+0.036 [-0.001, +0.069], 232 items). C has too few closed
items to test, so its shift is not covered.

## Statistics

- `eval_bootstrap` resamples the 493 images for one fixed model.
- `training_seed_t` is a t-interval over seeds: df = 2 for three seeds, 4 for five.
- Temperature scaling is cross-fitted on image halves. A large fitted temperature lowers `cw@0.8` everywhere, so the scaled
  rate is not a clean damage measure for strongly shifted arms.

## Tests

`py -m pytest -q tests` and `py -m pytest -q m1/tests`. The end-to-end tests need `E0_OUT` to point to `e0_medvlm/outputs`.
