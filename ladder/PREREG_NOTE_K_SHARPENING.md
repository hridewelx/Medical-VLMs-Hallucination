# K: an equation for the sharpening, and a label-free fix

Registered 14 December 2026, before any run of this block was trained and before any number in sections 4 to 6 was
computed. Model Qwen2.5-VL-3B unless stated. Battery: the frozen 3,471 items (items_sha c8413f31), constrained instrument.
Results will be added as dated sections at the end; nothing above them is edited after this commit.

## 1. Why

The supervisor asked for "an equation, or a modification of an existing one, based on the characteristics, or a solution".
The project already has the pieces:

- **A1:** on binary items, the fine-tuned log-odds of "yes" are close to a multiple of the base's, z_ft ≈ k·z_b + b. Over
  five seeds, k is 1.29 for R2 and 2.76 for C, and b is not resolvable from zero.
- **T2:** revisiting the same items drives the rise.
- **T3-LS:** label smoothing is the fix that works best.

What is missing is a law-like link from the training run to k, and from k to the confident-error rate, tested on runs it was
not fitted on.

**The theory that motivates the form.** Cross-entropy on a training set the model can fit has no finite minimiser. Gradient
descent keeps the direction of the solution and grows its scale, roughly with the log of the loss reduction (Soudry et al.
2018, *The implicit bias of gradient descent on separable data*). If that carries over to LoRA fine-tuning, it predicts:

- confidence rises while the ranking barely moves;
- the rise follows how far the training loss falls, not the number of steps;
- label smoothing, whose loss has a finite minimum, stops the growth.

It is a motivation, not a proof. A LoRA-adapted VLM is not a linear model.

## 2. The equations (fixed now)

Notation, on the battery:
- z is the signed log-odds of "yes" from `pred_c` and `conf_norm` on binary items (`analysis_code/common.py`,
  `signed_logit_yes`, clipped as there).
- u is the logit of `conf_norm` for the chosen answer, on any item, with the same clipping.
- Subscripts: b for the base (R0), ft for a fine-tuned run.

1. **Sharpening (Eq. 1).** z_ft = k·z_b + b. The observed k is the OLS slope over all binary battery items, the same fit as
   A1 (`a1_scale_vs_prior.py`, `stat`). No labels are used.
2. **Loss relation (Eq. 2).** k = 1 + β·x, with x = ln(L_1 / L_E).
   - L_1 is the mean training loss over the first epoch.
   - L_E is the mean over the last epoch the adapter has seen: `last_epoch_loss` for a finished run, and that epoch's entry
     of `epoch_losses` for a checkpoint.
   - A run of one epoch has x = 0, so k = 1. One parameter, β.
3. **Forward prediction (Eq. 3).** The confident-error rate at τ = 0.8 is predicted from the base model and k alone:
   - cw_hat = (1/N) Σ_i 1[base answer i is wrong] · 1[σ(k·u_b,i) ≥ τ].
   - It assumes the answers do not change and the confidences scale by k.
   - On binary items it follows exactly from Eq. 1 with b = 0. On multiple-choice items it is an approximation.

## 3. New runs (GPU; the user runs them)

All are on the same 500 items as R2, EP1, EP10 and LSA, the same draw for each seed (checked: `first_ids` and pool hash
match).

| block | config | runs | epochs evaluated | queue |
|---|---|---|---|---|
| EPG: plain LoRA, 10 epochs | `configs/K_epg.json` | EPG, EPGs1, EPGs2 | 1, 2, 3, 5, 7, 10 | `queue_K_epg.json` |
| LSG: label smoothing at cap 0.7755 (LSA's), 10 epochs | `configs/K_lsg.json` | LSG, LSGs1, LSGs2 | 2, 5, 10 | `queue_K_lsg.json` |
| EPGI: plain LoRA on InternVL3.5-2B, 10 epochs | `configs/K_epg_internvl.json` | EPGI (seed 0) | 1, 2, 5, 10 | `queue_K_internvl.json` |

- **Evaluation:** greedy only, full battery. Rough time: EPG 7 h, LSG 5 h, EPGI 2 h.
- **Code changes in this commit:**
  - `pilot/src/cli.py` now records `epoch_losses` (and `epoch_loss` on each checkpoint). Logging only; nothing feeds back
    into training. Older runs keep only `first_epoch_loss` and `last_epoch_loss`, which is all Eq. 2 needs for them.
  - `analysis_code/train_labelsmooth.py` accepts `--save-epochs` and passes it to `train_rung.py` unchanged. Without the
    flag nothing changes.
- **Replicate check:** EPG at epochs 1, 2, 5 and 10 should reproduce the EP10K checkpoints, because training is
  deterministic. Where it does not, both are reported, and EPG is used.

## 4. Tests

Fitting set: the 18 EPG checkpoint evaluations (3 seeds × 6 epochs). β is fitted by least squares through the origin on
(x, k_obs − 1).

Held-out set: twelve plain cross-entropy LoRA arms on Qwen2.5-VL, all seeds on disk.

| arm | what differs from the fitting runs | seeds |
|---|---|---|
| R1 | 100 items, 2 epochs, 13 steps | 3 |
| R3 | 2,000 items, 2 epochs | 5 |
| R4 | 10,000 items, 2 epochs | 3 |
| C | 100 items, 10 epochs | 5 |
| S500 | 500 SLAKE items, random draw | 3 |
| S1000 | 1,000 items, 1 epoch | 3 |
| MIX500 | 500 items, half SLAKE | 3 |
| PATH500 | 499 PathVQA items and 1 VQA-RAD | 3 |
| RADB500 | 500 SLAKE items, stratified draw | 3 |
| RADC500 | 500 SLAKE items, concentrated draw | 3 |
| LRA500 | learning rate 5e-5 | 3 |
| LRB500 | learning rate 2e-4 | 3 |

R2, EP1, EP10 and EP10K are left out. They train on the same items in the same order as the fitting runs and are
near-copies of EPG checkpoints, so they cannot test anything.

- **P1, k from the training loss (primary).** For each held-out arm, k_pred comes from Eq. 2, using each seed's own losses
  and then the seed mean; k_obs comes from Eq. 1, as a seed mean.
  - Pass if |k_pred − k_obs| ≤ 0.20·k_obs for at least 10 of the 12 arms, and for C.
- **P2, the confident-error rate from the base model and the training loss (primary).** For each held-out arm, cw_hat on
  binary items comes from Eq. 3 with k_pred (per seed, then the seed mean), against the observed cw@0.8 on binary items
  (seed mean).
  - Pass if the mean absolute error across the 12 arms is at most 2.0 points and the Spearman correlation is at least 0.80.
  - Also reported: the same with k_obs in place of k_pred, which separates the errors of Eq. 2 from those of Eq. 3.
- **P3, label smoothing stops the growth (primary).** Let Δk be k at epoch 10 minus k at epoch 2, as a seed mean.
  - Pass if Δk for LSG is less than half of Δk for EPG.
- **P4, the label-free fix (primary).** For R2 and C, five seeds each:
  - Split the battery images into two folds, with fold = int(sha256(image_key), 16) mod 2.
  - For each fold, estimate k̂ by the Eq. 1 fit on the binary items of the other fold. No labels are used.
  - Rescale every item of the fold as u → u / k̂, which is `apply_temperature(conf, k̂)` in `common.py`. Answers do not
    change.
  - Removed share = (cw_ft − cw_fixed) / (cw_ft − cw_base) for cw@0.8 on all items, computed from seed means.
  - Pass if the removed share is at least 0.70 for both R2 and C.
  - Reported beside it: out-of-fold temperature scaling with labels (`temperature_xfit`) and the A12 floor.

## 5. Secondary and descriptive (no pass rule)

1. **Fit quality of Eq. 1** (R², residual SD) for every run used.
2. **P2 on all items**, with the multiple-choice approximation.
3. **A passes-only rival:** k = 1 + β_E·ln E, fitted on EPG and scored on the held-out arms like P1. Exploratory: it shows
   whether the loss beats the epoch count.
4. **InternVL3.5-2B.** β_I is fitted on EPGI's four checkpoints, then k and cw are predicted for InternVL's R2 and C (seeds
   0-2) from their own losses. Qwen3-VL-2B's R2 and C are predicted with Qwen2.5-VL's β, as a transfer check.
5. **P4 on the other models and on the unexposed set:**
   - P4 on InternVL and Qwen3-VL, R2 and C, seeds 0-2.
   - Across datasets: k̂ estimated on the OM7 predictions (E1; R2RT, R2s1RT, R2s2RT, CRT, C1RT, C2RT) and applied to the
     battery predictions of R2, R2s1, R2s2, C, C1 and C2, and the reverse.
   - Only R2RT has battery predictions of its own. The other retrains pass `check_retrain.py` (same draws, schedule and
     recorded losses), and R2RT reproduced R2's battery metrics to every printed digit (`PREREG_NOTE_E1_OM7.md`), so each
     original stands in for its retrain.
6. **A loss budget.** From Eqs. 2-3 and the base predictions: the largest x for which cw_hat stays within 1 point of the base,
   and the loss L_1·exp(−x) it implies as a stopping rule. It is compared with the EPG checkpoints.
7. **cw@0.8 by epoch** for LSG against EPG.

## 6. What each outcome means for the paper

| outcome | paper |
|---|---|
| P1 and P2 pass | Eqs. 1-3 are presented as a one-parameter description, fitted on one epoch sweep, that predicts the sharpening and the confident-error rate of twelve held-out arms. It is called a model, not a law, with the theory as motivation |
| P1 passes, P2 fails | k is predictable, but the mapping to confident errors is not; the paper says where Eq. 3's assumptions break |
| P1 fails | The loss relation does not hold, and the paper reports it as a negative result; rival forms stay exploratory |
| P3 passes | The mechanism for why label smoothing works: it stops the growth of the scale. If it fails, the paper says label smoothing works for another reason |
| P4 passes | Label-free rescaling is offered as the post-hoc fix, with Luo et al. 2025 (arXiv 2505.16690) as prior art for text LLMs. If it fails, labelled temperature scaling stays the post-hoc option |

## 7. Rules

- No result in section 4 is computed before every EPG and LSG run is evaluated. P4 uses existing runs, so it may be computed
  after this commit.
- No run is stopped, extended or re-seeded because of an interim number. A crashed run is rerun once, and the rerun is
  recorded.
- No other functional form for Eq. 2 is fitted and reported as confirmatory. Alternatives are labelled exploratory.
- Every number in the results section comes from committed predictions and `train.json` files.

## 8. What was already known when this was written

- **cw@0.8 on all items** for every existing arm, from the paper and the committed tables.
- **k** for R2, C and DIST500 only (A1). No other arm's k has been computed.
- **Labelled temperatures** for the ladder arms (`temperature_table.csv`), including R2's 1.15.
- **Training losses:**
  - First- and last-epoch losses were seen for R2 (1.5049 to 0.9174) and EP10K (1.5049 to 0.0075; seed 1, 1.4889 to
    0.005).
  - From R2 alone, Eq. 2 would give β of about 0.6. β is fitted only on EPG.
  - No other arm's losses were looked at for this design.
- **R1's cw@0.8 rise** is small (about 1 point against R2's 6.3). That is why Eq. 2 uses the loss reduction and not the
  number of epochs.

## 9. Commands

From `ladder/`, one queue at a time:

```powershell
py run_queue.py --jobs queue_K_epg.json --greedy-only
py run_queue.py --jobs queue_K_lsg.json --greedy-only
py run_queue.py --jobs queue_K_internvl.json --greedy-only
```

The analysis script (`analysis_code/k_sharpening.py`, with CPU tests) follows in a separate commit, before any EPG or LSG
result exists.

## 10. Results, 14 December 2026: P4 (the label-free fix)

Computed after the analysis script was committed (`d174974`). P1 to P3 wait for the EPG and LSG runs. Command, from the
repository root: `py analysis_code/k_sharpening.py p4`. Outputs: `ladder/outputs/k/p4_runs.csv`, `p4_arms.csv` and
`p4_summary.json`.

**Verdict: P4 fails.** The removed share is 0.42 for R2 and 0.53 for C, against the 0.70 required.

Qwen2.5-VL, cw@0.8 on all 3,471 items, five-seed means (%):

| arm | base | fine-tuned | label-free fix | labelled temperature (out of fold) | A12 floor | removed by the fix | by labelled temperature | by the floor |
|---|---|---|---|---|---|---|---|---|
| R2 | 4.00 | 10.33 | 7.66 | 2.45 | 4.77 | 0.42 | 1.25 | 0.88 |
| C | 4.00 | 23.50 | 13.20 | 2.86 | 5.85 | 0.53 | 1.06 | 0.91 |

**Estimates.** k̂ is 1.18 to 1.46 for R2 and 2.47 to 3.25 for C, across seeds and folds. That agrees with A1 (1.29 and 2.76),
so the estimate behaves as intended. The labelled temperatures fitted on the same folds are about twice as large: 1.84 to
2.64 for R2 and 4.83 to 7.63 for C.

**Where the fix falls short (diagnostic, not registered).** These are the contributions to cw@0.8 over all items, in points,
as five-seed means:

| arm | items | base | fine-tuned | fixed |
|---|---|---|---|---|
| C | binary (2,574) | 2.91 | 19.34 | 12.03 |
| C | multiple choice (897) | 1.09 | 4.15 | 1.18 |
| R2 | binary | 2.91 | 8.60 | 6.33 |
| R2 | multiple choice | 1.09 | 1.73 | 1.33 |

- **Multiple-choice items are fully corrected.** On binary items, the average slope k understates how far the most
  confident wrong answers were pushed.
- **A monotone map that removes about 90% exists** (the A12 floor). Dividing by the mean slope is not that map.
- **The same scatter around Eq. 1 may matter for Eq. 3 (P2).** That is not computed yet.

**Secondary 5 (descriptive).**
- **InternVL3.5-2B.** For C, the cw@0.8 goes from 9.97 to 24.00 to 19.76: 0.30 removed. R2 has k̂ of 0.67 to 0.80, below 1.
  Its average log-odds flatten rather than sharpen, so dividing by k̂ raises cw@0.8 (10.85 to 15.01); a share is not
  meaningful for a rise of 0.9 points.
- **Qwen3-VL-2B.** For C, 18.73 to 31.52 to 29.54: 0.15 removed. R2 has k̂ of 0.50 to 0.61, and its cw@0.8 is below the
  base's (15.21 against 18.73). The fix raises it to 22.21. This is the yes-rate shift recorded in D2, not a sharpening.
- **Across datasets, battery to OM7.** k̂ is estimated on the battery's binary items and applied to the same adapters' OM7
  predictions.
  - R2: 3.43 to 5.09 to 3.18 (share 1.15). C: 3.43 to 16.27 to 3.48 (share 1.00).
  - OM7 is all multiple choice, which fits the split above.
- **OM7 to battery** cannot run, because OM7 has no binary items for the Eq. 1 fit.

**What this means (section 6).** Labelled temperature scaling stays the post-hoc option. The label-free version, dividing by
the A1 slope, is reported as a registered negative result. The sharpening is not a single scale on binary items: the
confident tail moves further than the average.

## 11. Results, 15 December 2026: P1 to P3 and the secondaries

All EPG, LSG and EPGI runs were evaluated and committed before the fit: EPG and EPGI in `1131917`, LSG in `d79721f`.
Command, from the repository root: `py analysis_code/k_sharpening.py fit`. Outputs: `ladder/outputs/k/fit_summary.json`,
`fit_epg_points.csv`, `fit_lsg_points.csv`, `heldout_runs.csv`, `heldout_arms.csv` and `by_epoch.csv`.

**Correction and rerun (rule 7).** Section 3 names the wrong file. The queue runs `ladder/train_labelsmooth.py`, and the
`--save-epochs` flag had been added to the older `analysis_code/` copy. The first LSG attempt therefore stopped at argument
parsing, before any training (`queue_log.jsonl`, 15 Dec 09:10). Fixed in `11926ab`: the ladder copy now takes
`train_rung.py`'s flags, a test checks every label-smoothing queue job, and the `analysis_code/` edit was reverted, so its
hash again matches the committed Qwen LSA runs. Each LSG run was then run once, with no other change.

**Replicate check (section 3).** EPG reproduces EP10K exactly at every checkpoint both have: epochs 1, 2, 5 and 10 for seed
0, and epochs 1 and 10 for seeds 1 and 2. Answers and confidences are identical on all 3,471 items.

**β = 0.395**, fitted through the origin on the 18 EPG points. Section 8's guess from R2 alone was about 0.6.

| test | result | rule | verdict |
|---|---|---|---|
| P1, k from the loss | 11 of 12 arms within 20%, C within (16%) | ≥ 10 of 12, and C | **pass** |
| P2, cw from the base and the loss (binary items) | MAE 4.06 points, Spearman 0.38 | MAE ≤ 2.0 and ρ ≥ 0.80 | **fail** |
| P2 with k_obs in place of k_pred | MAE 4.03 points, Spearman 0.65 | (reported) | would fail |
| P3, label smoothing stops the growth | Δk: LSG −0.50, EPG +1.54 | LSG < 0.5 × EPG | **pass** |

Held-out arms, seed means. cw@0.8 is on binary items, in %. The oracle column uses k_obs in Eq. 3.

| arm | epochs | x | k_obs | k_pred | error | Eq. 1 R² | cw observed | cw predicted | cw oracle |
|---|---|---|---|---|---|---|---|---|---|
| R1 | 2 | 0.45 | 0.96 | 1.18 | 22% | 0.96 | 5.2 | 5.9 | 3.8 |
| R3 | 2 | 0.46 | 1.17 | 1.18 | 1% | 0.80 | 11.1 | 5.9 | 6.1 |
| R4 | 2 | 0.45 | 1.19 | 1.18 | 1% | 0.71 | 11.5 | 5.9 | 6.1 |
| C | 10 | 5.57 | 2.76 | 3.20 | 16% | 0.67 | 26.1 | 19.5 | 17.5 |
| S500 | 2 | 0.58 | 1.24 | 1.23 | 1% | 0.90 | 6.7 | 6.5 | 6.3 |
| S1000 | 1 | 0.00 | 0.91 | 1.00 | 10% | 0.86 | 5.5 | 3.9 | 3.2 |
| MIX500 | 2 | 0.54 | 1.41 | 1.22 | 14% | 0.87 | 9.4 | 6.0 | 8.5 |
| PATH500 | 2 | 0.46 | 1.29 | 1.18 | 8% | 0.83 | 15.4 | 5.9 | 6.8 |
| RADB500 | 2 | 0.58 | 1.33 | 1.23 | 7% | 0.84 | 8.4 | 6.3 | 7.2 |
| RADC500 | 2 | 0.62 | 1.28 | 1.24 | 3% | 0.87 | 7.1 | 6.8 | 7.1 |
| LRA500 | 2 | 0.40 | 1.02 | 1.16 | 14% | 0.92 | 6.0 | 5.9 | 4.2 |
| LRB500 | 2 | 0.58 | 1.31 | 1.23 | 6% | 0.80 | 19.9 | 6.3 | 7.1 |

**Why P2 fails.**
- The two-epoch arms have nearly the same k (1.17 to 1.33) and nearly the same predicted rate (about 6%). Their observed
  rates still run from 6.0% to 19.9%: LRB500 19.9, PATH500 15.4, R4 11.5 and R3 11.1.
- With the observed k, the error barely changes (oracle MAE 4.03), so the gap comes from Eq. 3 and not from Eq. 2.
- Eq. 3 holds the answers fixed. The arms it misses most have the lowest Eq. 1 fit (R² 0.71 to 0.83): their answers
  change, not only their confidences. This is the same finding as P4. One scale describes the average sharpening but not
  the confident-error tail.

**P3 in detail.** Seed means by epoch (section 5.7):

| block | epoch | k | cw@0.8, binary (%) | cw@0.8, all items (%) | x |
|---|---|---|---|---|---|
| EPG | 1 | 0.89 | 4.5 | 4.4 | 0.00 |
| EPG | 2 | 1.27 | 11.7 | 10.4 | 0.49 |
| EPG | 3 | 1.59 | 20.5 | 17.5 | 0.95 |
| EPG | 5 | 2.05 | 23.7 | 20.9 | 2.21 |
| EPG | 7 | 2.61 | 25.1 | 22.8 | 3.56 |
| EPG | 10 | 2.81 | 26.1 | 23.7 | 5.16 |
| LSG | 2 | 0.59 | 1.5 | 2.3 | 0.40 |
| LSG | 5 | 0.35 | 0.8 | 2.8 | 1.43 |
| LSG | 10 | 0.08 | 1.0 | 3.4 | 1.90 |

- Under label smoothing, k falls instead of growing. By epoch 10 the binary log-odds hardly track the base's (k 0.08),
  because the cap holds the confidence near 0.78.
- Accuracy is not part of P3, but it is reported: at epoch 10 LSG's accuracy falls to 0.604, 0.651 and 0.567 (epoch 2:
  0.684, 0.665, 0.678). EPG at epoch 10 has 0.656, 0.657 and 0.676.

**Secondaries.**
1. **Eq. 1 fit.** For EPG, R² falls from 0.89 to 0.94 at epoch 1 to 0.69 to 0.72 at epoch 10. On the held-out arms it runs
   from 0.67 (C) to 0.96 (R1). The script reports R² only; the residual SD was not computed.
2. **P2 on all items:** MAE 3.54 points, Spearman 0.38.
3. **Passes-only rival:** β_E = 0.735, with 7 of 12 arms within 20%. The loss beats the epoch count, 11 to 7.
4. **Other models.**
   - **InternVL3.5-2B:** β_I = 0.204 from EPGI. Its k at epoch 1 is 0.42 (EPGI k by epoch: 0.42, 0.67, 1.57, 1.90).
     - R2: k_pred 1.10 against k_obs 0.73 (51% off). Its cw is 11.4% predicted against 11.7% observed.
     - C: k_pred 2.06 against k_obs 2.07. Its cw is 19.1% predicted against 26.1% observed.
   - **Qwen3-VL-2B, with Qwen2.5-VL's β:** the β does not transfer.
     - R2: k_pred 1.16 against k_obs 0.55. Its cw is 21.1% predicted against 16.1% observed.
     - C: k_pred 2.68 against k_obs 1.59. Its cw is 28.4% predicted against 33.4% observed.
   - **Not registered:** k after one epoch is below 1 on both models measured (Qwen2.5-VL 0.89, InternVL 0.42), while
     Eq. 2 fixes it at 1. Under rule 7, a free intercept could only be exploratory, and none was fitted.
5. **P4 on the other models and across datasets:** section 10.
6. **Loss budget.** cw_hat stays within 1 point of the base's binary rate (3.92%) up to x* = 0.27. That is k = 1.11, or an
   epoch loss of 0.76·L_1.
   - Every EPG seed passes that point during epoch 2: at epoch 2 the loss ratio is 0.61 to 0.62, and the binary cw is
     11.7%.
   - Because Eq. 3 under-predicts cw (P2), the budget is optimistic. As a stopping rule it is only an upper bound.

**What this means (section 6).**
- **P1 passes and P2 fails.** k is predictable from the training loss, but the mapping to confident errors is not. The
  paper says where Eq. 3 breaks: it holds answers fixed and assumes one scale, and arms with more data, other sources or a
  higher learning rate change answers and push the confident tail further than k.
- **P3 passes.** This is the mechanism for label smoothing: it stops the growth of the scale, and here reverses it.

## 12. Correction, 15 December 2026: why P2 failed (exploratory diagnostic)

Section 11 explains P2's failure by answers changing ("their answers change, not only their confidences"). An exploratory
diagnostic on the same 12 held-out arms does not support that as the main cause. P2's verdict is unchanged; only the
explanation is corrected.

**What was computed.** Each held-out run was paired with the base on the same items, seed means were taken, and three
predictors of the fine-tuned cw@0.8 were compared:
- Eq. 3 with the observed k. This is the base's errors at the coverage that k implies.
- The base's errors among its top-κ_f most confident items, where κ_f is the fine-tuned model's observed share of answers
  with confidence ≥ 0.8. No label of the fine-tuned model is used.
- The observed rate itself.

| predictor of the fine-tuned cw@0.8 (12 arms) | MAE (points) | Spearman |
|---|---|---|
| Eq. 3 with k_obs, binary items | 4.03 | 0.65 |
| Base errors at the observed fine-tuned coverage, binary items | 1.25 | 0.97 |
| The same, all items | 0.88 | 0.97 |

**The coverage that k implies is too low.** On binary items:

| arm | base | implied by k | observed |
|---|---|---|---|
| R3 | 30.7% | 36.8% | 48.5% |
| PATH500 | 30.7% | 38.7% | 55.5% |
| LRB500 | 30.7% | 39.5% | 61.9% |

**Reading.** The step that fails is k → coverage. One average slope under-predicts how many answers cross 0.8, because the
confident tail stretches more than the average (as in P4). Given the observed coverage, the fine-tuned model's confident
errors are close to the base's errors at that coverage, although 12 to 22% of answers flip. "Answers change" is not the main
cause.

**Status.** Exploratory: the 12 arms were already used for P2. The relation is registered as its own test on runs never used
for it, in `PREREG_NOTE_CT_COVERAGE_TRANSFER.md`.
