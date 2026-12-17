# FC: forecasting, before training, how LoRA fine-tuning moves confidence and confident errors

Registered 16 December 2026, before any forecast quantity exists for a real model: no gradient, sketch, preconditioner
or forecast of any of the four bases has been computed. The code (section 9) is committed with this note and was tested
only on synthetic linear models and the tiny random Qwen2.5-VL. Results go in dated sections at the end; no text above
them is edited afterwards.

## 1. Why

- CT turns a fine-tuned model's coverage into its confident errors, but the coverage is read from the fine-tuned model.
  K's law predicted the stretch from each run's own losses (P1 passed), its forward forecast failed (P2), its β does not
  transfer across bases, and it cannot give a slope below one, which InternVL3.5-2B, Qwen3-VL-2B and the 7B show at R2.
- The question: can the stretch, and through CT the confident errors, be forecast before training, from the base model,
  the training draw and the schedule alone? If training linearised around the untrained adapter reproduces it, the
  confidence shift is a kernel-regime effect, and any draw and schedule can be forecast from one gradient pass.
- Prior work: kernel views of language-model fine-tuning, including Adam (Malladi et al., ICML 2023); LoRA trained with
  a frozen random A (Zhu et al., ICML 2024); learning dynamics read after fine-tuning (Ren & Sutherland, ICLR 2025);
  repetition lowering the calibrating inverse temperature (Zhu & Guo, arXiv 2612.09948). We found no forecast of
  calibration or confident errors before training. Not found is not proven absent.

## 2. The forecast (fixed now)

**2.1 Linearisation.** LoRA as trained: rank 16, α = 32, on the seven linear modules of the language tower. A takes the
initialisation that `seed_everything(0)` then `wrap_lora` gives; B = 0. Every quantity is first order in B. The model
runs in eval mode (no LoRA dropout) under the training dtype's autocast. The same A serves every seed's forecast. Real
runs at seeds 1 and 2 start from a different A; this is a declared approximation.

**2.2 Units.**
- Training row i: d_i = log P_i − log(1 − P_i), where P_i is the probability of the whole supervised span (answer
  tokens and the end-of-turn token, as `build_inputs` labels it), and w_i = 1 / (number of supervised tokens). Then
  w_i·softplus(−d_i) is exactly the logged training loss of the row, and its gradient at B = 0 is exactly the real one.
  Away from B = 0 the row saturates as one logistic unit.
- Binary battery item: z = log mass(yes) − log mass(no) on the first answer token, with E0's prompt, chat template and
  answer-token sets (the constrained instrument).
- Multiple-choice battery item: u = log mass(c) − log(summed mass of the other options), c the base's choice.

**2.3 Optimiser.** The ladder's: AdamW, the run's learning rate after a 2-step warmup, accumulation 16, clipping at norm
1.0, betas (0.9, 0.999), no weight decay, the per-epoch shuffle of `cmd_train`, and the final partial step. Adam's
per-parameter normalisation is replaced by a fixed diagonal P (2.4), times one scalar per step,
sqrt(ref_norm2 / v̂_t), where v̂_t is Adam's bias-corrected average of the squared batch-gradient norm (`vscale`, on).
With P fixed, the parameter change is a combination of the rows' preconditioned gradients, so the schedule runs on
kernels (`fc_forecast.simulate`). An epoch checkpoint is the state after that epoch's completed steps.

**2.4 Preconditioner.** The reference run is R2 seed 0 of the same base. Its first epoch's full accumulation batches
(31 of 16), in training order, are taken at B = 0, and each batch gradient is clipped as in training. With r the
root-mean-square of the batch gradients per parameter, P = 1 / (max(r, 0.01 × median r) + 1e-8). ref_norm2 is the mean
squared norm of the clipped batch gradients.

**2.5 Sketch.** Each unit's preconditioned gradient (and, for training rows, the raw gradient, for clipping) is stored
as two independent count sketches of 2^15 buckets each, 2^16 in all, seed 20261216. They are stored as float16 with a
float32 scale per row. Kernel diagonals use the exact squared norms. The forecast uses both halves. Each half alone
gives an independent forecast, and half their difference is the sketch standard error (`fc_forecast.sketch_noise`).

**2.6 Readouts (per run).**
- k: Eq. 1 of K, the OLS slope of forecast on base log-odds over binary items, read through the analysis' clipping.
- κ: the share of all battery items confident at 0.8 after the change. Binary items use σ(|z|). Multiple-choice items
  use σ(u) of the base's choice; an item whose choice falls below one half counts as not confident.
- **cw_pred = E_b(κ)**, the CT route and the primary forecast: the base's wrong answers among its top-κ most confident
  items, over n, using the base's committed predictions.
- cw_direct (secondary): confident after the change and wrong. Binary answers come from the sign of z;
  multiple-choice answers are held at the base's choice.

## 3. Bases and runs

Plans: `ladder/fc_plans/<model>.json`. Before any computation, every draw rebuilt from these plans was checked against
its run's recorded `first_ids` and `n_train`.

| base | Phase 1 arms (seeds 0 to 2) | descriptive | training rows |
|---|---|---|---|
| Qwen2.5-VL-3B | R1, R2, C, S500, S1000, MIX500, PATH500, LRA500, LRB500, RADB500, RADC500 | R3 (seed 0); EPG at epochs 1, 2, 3, 5, 7, 10 | 5,543 |
| InternVL3.5-2B | R2, C | EPGI at epochs 1, 2, 5, 10 | 1,459 |
| Qwen3-VL-2B | R2, C | | 1,459 |
| Qwen2.5-VL-7B NF4 | R2, C | | 1,459 |

Every base also sketches its 3,471 battery items. R4 (10,000 items, 1,250 steps) is not forecast.

**The pilot (blind).** FCP500 is one new Qwen2.5-VL-3B run. Its draw is `ladder/draws/FCP500.json`, written by
`fc_make_pilot_draw.py` from the pool alone: R2 seed 0's source counts (PathVQA 449, SLAKE 50, VQA-RAD 1), excluding
every item of R2's five seed draws. It trains with `train_draw.py`, config `configs/fc_pilot.json`, seed 0, 2 epochs,
63 steps. It trains only after its forecast is committed and pushed.

## 4. Order of work, and the sketch-noise rule

1. Sketch pass on the 3B (`ladder/fc_gradients.py`), then the pilot forecast (`fc_driver.py forecast --phase pilot`).
2. **Sketch-noise rule.** The pilot forecast's sketch standard errors are read first. If se(cw_pred) > 0.5 points or
   se(k) > 0.05, every base is re-sketched at 2^18 buckets before any outcome is read, and a dated section records it.
3. The pilot forecast is committed and pushed. Then FCP500 trains and is evaluated, and the pilot gate (section 6) is
   scored.
4. Phase 1 and descriptive forecasts for the 3B are written, then scored. Their outcomes are already known (section 12),
   so Phase 1 is partly blind.
5. The three other bases are sketched, forecast and scored.
6. Phase 2, a blind test on new runs, is specified in a dated section only if the pilot gate passes. Its forecasts are
   committed and pushed before any of its runs trains, and the rules of section 5 apply to it unchanged.

## 5. Phase 1 rules, per base, on arm means over seeds

- **FC1 (stretch).** |k_pred − k_obs| ≤ 0.20·k_obs in at least 80% of the base's Phase 1 arms.
- **FC2 (direction).** In every arm whose observed cw@0.8 moved by at least 1 point from the base, the forecast moves
  in the same direction.
- **FC3 (level).** The mean absolute error of cw_pred against the observed cw@0.8 is at most 2.0 points (CT1's limit).
- **FC4 (baselines).** That error is below each baseline's:
  - no change;
  - K's law with the run's observed loss ratio (an oracle input, so a harder baseline than any forecast made before
    training);
  - the passes-only rival k = 1 + 0.735·ln E.
  The two K baselines use Eq. 3 on all items.

A base passes Phase 1 if FC1 to FC4 all pass. With two arms, FC1 needs both.

## 6. The pilot gate (the kill rule for the track)

On FCP500:
- the Spearman correlation between forecast and observed change of z on binary items is at least 0.30; and
- |k_pred − k_obs| ≤ 0.30·k_obs.

If either fails, the track stops. Phase 1 is still computed and reported for all four bases, because it is cheap, but no
Phase 2 run trains. A Phase 1 pass cannot rescue a failed pilot.

## 7. Descriptive, with no pass rule

Per run:
- the knob slope and R²: the forecast change on binary items regressed on z_b;
- forecast against logged epoch losses;
- cw_direct;
- the forecast with vscale off;
- the sketch standard errors;
- R3, and the EPG and EPGI checkpoints, with k, κ and cw_pred by epoch against the observed values.

## 8. What each outcome means

| outcome | reading |
|---|---|
| pilot passes; at least 3 of 4 bases pass Phase 1 | Linearised training forecasts the shift before training; Phase 2 is registered and run |
| pilot passes; fewer bases pass | The forecast holds where it passes; Phase 2 runs only on passing bases |
| pilot fails | Training around the untrained adapter does not reproduce the shift, so it involves feature learning beyond the kernel. The track stops, and this is reported as a registered negative result |

## 9. Code and tests

- `ladder/fc_gradients.py` (GPU): units, gradients, the preconditioner, sketches, and the run-row rebuild with its
  `first_ids` check.
- `analysis_code/fc_forecast.py` (CPU): the simulation, readouts, baselines, half-sketch noise and pass rules.
- `analysis_code/fc_driver.py`: `forecast` reads no fine-tuned outcome; `score` reads only runs whose forecast exists.
- `ladder/fc_make_pilot_draw.py` and `ladder/draws/FCP500.json`; `ladder/configs/fc_pilot.json`; `ladder/fc_plans/`.
- Tests:
  - `analysis_code/tests/test_fc_forecast.py`: the kernel simulation equals an explicit parameter-space simulation to
    1e-9, with clipping, momentum, warmup, the partial step and vscale.
  - `ladder/tests/test_fc_gradients.py`, on the tiny Qwen:
    - the training unit equals the HF loss and its gradient;
    - both unit kinds linearise, with error shrinking like ε²;
    - battery units equal E0's masses;
    - the sketched chain matches exact frozen-feature training.

## 10. Rules

- No real-model gradient, sketch or forecast before this note and the code are committed and pushed.
- The constants in sections 2 to 6 are fixed: rank, A seed, units, optimiser, preconditioner, sketch size and seed,
  readouts, plans and thresholds.
- An interrupted sketch pass resumes from its saved chunks. A computation error found later is fixed in a dated
  section, and both results are reported.

## 11. Cost

- Sketch passes: one forward and backward per unit. That is about 9,000 units on the 3B and about 4,900 on each other
  base; roughly 1 to 1.5 GPU hours on the 3B and about 2 on the 7B.
- Pilot training: about 35 minutes.
- Disk: about 1.9 GB of sketches for the 3B and 0.9 GB for each other base. Sketches are not committed.

## 12. What was known when this was written

- Every Phase 1 outcome is in the paper and the committed outputs: k and cw@0.8 per arm on all four bases, including
  the 7B's R2 and C (`PREREG_NOTE_D3_QWEN7B.md` section 12). The cross-base pattern was noticed after the fact (base
  overconfidence against R2's slope: 3B 1.29, InternVL 0.73, 7B 0.62 to 0.84, Qwen3-VL 0.55).
- On the tiny model, the linearisation error shrinks quadratically and sketched kernels are within 0.2 to 0.8% of
  exact. Nothing about a real model.
- The pilot run and Phase 2 have no outcome.

## 13. Sketch pass and pilot forecast, 16 December 2026 (before the pilot trains)

Sections 1 to 12 are unchanged. Registration commit: `a3f7ff5`.

**Sketch pass (Qwen2.5-VL-3B).** `fc_gradients.py` ran once to completion: 9,014 units (5,543 training rows, 3,471
battery items), in 71 chunks, with 1.9 GB of sketches (not committed).
- The B matrices hold 16.5M parameters in 252 tensors.
- Preconditioner (`outputs/fc/qwen25vl_3b/preconditioner.json`): 31 reference batches; every batch gradient had norm
  of at least 1 and was clipped, so ref_norm2 is 1.00. 5.5% of parameters sit at the floor.

**The units read E0's instrument exactly.** Against the base's committed predictions (R0; no fine-tuned output read):
- binary log-odds: correlation 1.0, largest difference 0.0 over 2,574 items;
- multiple-choice choices: 897 of 897 agree;
- coverage at 0.8: 0.3523 both ways.

**Pilot forecast** (`fc_driver.py forecast --phase pilot`; `outputs/fc/qwen25vl_3b/forecasts/FCP500.json`). This is
the registered forecast for FCP500, fixed before it trains:

| quantity | forecast | sketch standard error |
|---|---|---|
| k | 1.206 | 0.019 |
| coverage at 0.8 (κ) | 0.505 (base 0.352) | 0.005 |
| cw_pred = E_b(κ) | 9.48% | 0.23 points |
| cw_direct | 10.86% | 0.06 points |
| loss by epoch | 0.493, 0.024 (base loss on the draw 2.56) | |

The run takes 63 steps, 10 of them clipped. Knob slope 0.21, knob R² 0.06.

**Sketch-noise rule (section 4): passes.** se(cw_pred) = 0.23 ≤ 0.5 points and se(k) = 0.019 ≤ 0.05, so there is no
re-sketch.

**Noted before the outcome exists.** The forecast loss falls to 0.024 by epoch 2. The paper reports roughly 0.9 at the
end of the 500-item rungs. The linearised model may fit its training rows much faster than real training. This is no
rule and changes nothing above; it is recorded so that the reading after the pilot cannot be adjusted to it.

**How the pilot runs.** `train_draw.py --config configs/fc_pilot.json --rung FCP500 --draw draws/FCP500.json --seed 0`,
with `--set run_consistency=false --set run_verbalised=false`. The evaluation keeps the constrained instrument, the
only one the gate reads, as the D3 runs did.

## 14. Pilot result, 16 December 2026

Sections 1 to 13 are unchanged. The forecast was pushed in `7b68526` before FCP500 trained.

**The run matches its registration.** Its `train.json`: seed 0, 500 rows, 2 epochs, 63 optimizer steps, composition
PathVQA 449, SLAKE 50, VQA-RAD 1; `first_ids` equal the draw's first three ids. The evaluation used the constrained
instrument only (section 13). Outputs: `ladder/outputs/ladder/qwen25vl_3b/FCP500/`. Scored once with
`fc_driver.py score` (`outputs/fc/qwen25vl_3b/score_summary.json`, `score_runs.csv`).

**Pilot gate (section 6): passes.**

| rule | limit | result |
|---|---|---|
| Spearman of forecast against observed change of z, binary items | ≥ 0.30 | 0.466 |
| abs(k_pred − k_obs) / k_obs | ≤ 0.30 | 0.057 (1.206 against 1.279) |

**Descriptive (no rule).**

| quantity | forecast | observed |
|---|---|---|
| coverage at 0.8 | 0.505 | 0.498 |
| cw@0.8, CT route (primary) | 9.48% | 9.19% |
| cw@0.8, direct route | 10.86% | 9.19% |
| training loss, epochs 1 and 2 | 0.493, 0.024 | 1.476, 0.903 |

On this one run the CT-route forecast misses by 0.29 points. The comparators miss by more: no change by 5.19 (4.00%),
K's law with the run's own observed loss ratio by 3.51 (5.68%), and the passes-only rival by 1.09 (8.10%).
Accuracy: base 0.662, pilot 0.672.

**Reading.** As noted in section 13 before the outcome, the forecast fits its training rows far faster than real
training (loss 0.024 against 0.903 after two epochs). Yet it forecasts the battery's stretch, coverage and confident
errors closely. One run cannot say why. Phase 1 (31 runs with known outcomes, partly blind) is next, then the other
three bases. Phase 2 is specified in a dated section before any of its runs trains. Section 8 gives what each outcome
means; one passing pilot is not yet a result for the paper.

## 15. Phase 1 on four bases, 17 December 2026

Sections 1 to 14 are unchanged.

**What was run.**
- Sketch passes for InternVL3.5-2B, Qwen3-VL-2B and the 7B ran once each to completion: 4,930 units per base, 31
  reference batches, all clipped.
- Their units reproduce E0's base predictions. Binary log-odds have correlation 1.0, median difference 0.000 and
  largest 0.25. Multiple-choice choices agree on at least 896 of 897 items. Coverage at 0.8 matches within 0.0003.
- Forecasts came from `fc_driver.py forecast --phase 1 desc`, then one scoring per base (`fc_driver.py score`), in
  `outputs/fc/<model>/score_summary.json`, `score_arms.csv` and `score_runs.csv`.
- Rates are cw@0.8 in points, on arm means over seeds 0 to 2.

**Phase 1 (section 5): fails on all four bases.**

| base | FC1 k within 20% | FC2 direction | FC3 MAE (≤ 2.0) | FC4 MAE of no change / K law (oracle loss) / passes rival | pass |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B (11 arms) | 6 of 11 | right in 11 of 11 moved arms | 4.13 | 5.98 / 3.33 / 3.10 | no |
| InternVL3.5-2B (2 arms) | 0 of 2 | right (1 moved arm) | 5.75 | 7.46 / 2.53 / 4.30 | no |
| Qwen3-VL-2B (2 arms) | 0 of 2 | wrong (C) | 12.46 | 8.15 / 4.86 / 6.05 | no |
| Qwen2.5-VL-7B NF4 (2 arms) | 1 of 2 | right (1 moved arm) | 3.76 | 6.08 / 1.83 / 3.85 | no |

FC2 is weak evidence: every moved 3B arm rose, so any forecast that rises passes it.

**Where it fails.**
- **The 10-epoch control fails on every base.**

  | base | k forecast | k observed | cw forecast | cw observed |
  |---|---|---|---|---|
  | Qwen2.5-VL-3B | 1.31 | 2.91 | 9.98 | 22.62 |
  | InternVL3.5-2B | 0.34 | 2.07 | 14.93 | 24.00 |
  | Qwen3-VL-2B | 0.38 | 1.59 | 14.14 | 31.52 |
  | Qwen2.5-VL-7B | 0.45 | 1.85 | 15.59 | 22.72 |

- **Other large 3B misses:**
  - PATH500: 4.22 against 13.07;
  - S1000: 12.93 against 5.42;
  - R3 (descriptive): 15.01 against 8.47.
- **The 500-item, 2-epoch arms are closer, but not uniformly:**
  - 7B R2: 12.00 against 11.62;
  - 3B MIX500: 9.23 against 8.82;
  - 3B LRB500: 17.66 against 16.78;
  - 3B R2's three seeds: 14.22 against 10.45, a miss of 3.8 on the recipe whose fresh draw the pilot hit within 0.3;
  - Qwen3-VL R2: forecast k −0.25 against 0.55.

**Descriptive (section 7).**
- **The epoch sweep.** On the 3B, the forecast stretch saturates while the observed one keeps growing. Forecast k by
  epoch 1, 2, 3, 5, 7, 10 is 0.96, 1.44, 1.38, 1.45, 1.51, 1.54; observed k is 0.89, 1.27, 1.59, 2.05, 2.61, 2.81.
  Forecast cw plateaus near 15% while observed cw reaches 23.7%. InternVL's EPGI does the same: forecast k 0.10, 0.70,
  0.77, 0.93 against observed 0.42, 0.67, 1.57, 1.90.
- **Training loss.** The forecast drives the training loss to nearly zero in every arm (0.00 to 0.31 at the last
  epoch), against the logged 0.00 to 1.32.
- **vscale off does not rescue it.** MAE is 3.66 (3B), 5.73, 12.6 and 4.45 points (`vscale_off_runs.csv`).

**Reading (section 8).**
- The pilot passed, but no base passes Phase 1. Section 8 then runs Phase 2 only on passing bases, which is none, so
  no Phase 2 run trains and the track stops.
- Training linearised around the untrained adapter fits its rows far too fast and then stops sharpening, while the
  real models keep sharpening with revisits. The heavy-revisit stretch is therefore not a kernel-regime effect of the
  untrained adapter. It needs dynamics the frozen-feature model lacks.
- The pilot's close hit was not representative of the same recipe on other seeds.
- This is a registered negative result. It is reported as such and adds no claim to the paper beyond it.
