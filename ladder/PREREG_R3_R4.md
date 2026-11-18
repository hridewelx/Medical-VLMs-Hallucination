# Pre-registration: scale ladder (R3, R4), H1/H2 decisions

Written 2026-11-10, committed BEFORE any R3 or R4 run is trained. After the commit, nothing below is
edited; a change is a new dated section that says what changed and why.

## Frozen
Battery items_sha256 c8413f31...b4243 (3,471 items / 493 images); constrained instrument (`conf_norm`
against `correct_c`); greedy decoding, 8 new tokens; LoRA rank 16 on the language tower, lr 1e-4,
2 epochs, accum 16; seeds 0/1/2; pool mix 10% SLAKE; rung draws nested per seed (R1 < R2 < R3 < R4).
R3 = 2,000 items (250 optimizer steps), R4 = 10,000 items (1,250 steps), three seeds each.

## Primary endpoint (proposal 6.5)
Confidence-transplant decomposition, `transplant_decomp.py`, hallucination = cw@tau with tau = 0.8
(sensitivity at 0.7 and 0.9, reported in full, not selected). Components: conf_inflation, acc_loss,
fraction = conf_inflation / total. Image-cluster bootstrap for each run, seed t-intervals for each arm.
The fraction is reported as n/a when |H_ft - H_R0| < 0.005.

## H1 (proposal Table 2) -- predictions and kill criteria as written there
- Prediction: ECE rises monotonically with scale; fraction >= 0.5.
- Kill: median change in ECE across the ladder arms (R1, R2, R3, R4) < 0.02 while cw@0.8 still rises; or
  median conf_inflation < 0.01 (fraction < 0.2). "Median across arms" is my reading of the proposal's
  wording; the supervisor confirms or corrects it in the gate memo, before R4 results exist.

## What the 16 committed runs already say (stated so it cannot be claimed as a surprise later)
cw@0.8 arm means: R0 4.0%, R1 5.0%, S1000 5.4%, S500 6.8%, R2 10.5%, C 22.6%. R2's three-seed band is
10.08-10.89% (0.81 points). Accuracy moves by about +-0.02. Compared with R0, ECE is flat at R1 and rises
by 0.05-0.07 at R2 and 0.16-0.18 for C, so the expected fraction is high. That is the prediction being
tested again on R3/R4, not a result.

## New predictions for R3 and R4 (about steps and revisits)
Both rungs keep 2 revisits per item; only the number of unique items and optimizer steps grow.
Stop-rule logic reused from the S-arm contrast, band = R2's seed spread, 3x band = 2.4 points:
- R3 cw@0.8 (arm mean) inside 10.08-10.89%: inflation saturates with steps at 2 revisits.
- R3 more than 2.4 points above that band: inflation keeps growing with optimizer steps.
- In between: reported as inconclusive, no direction claimed.
The same three readings apply to R4 against R3's arm mean.
The R3/R4 AUROC claim stays "not resolvable" unless a per-arm seed interval excludes zero.

## H2 (needs the balance arms; operationalisation recorded in the gate memo before they run)
The pool has no condition labels, so "all-common vs balanced" is operationalised on SLAKE's modality x
location cells (make_draw.py): `stratified` (balanced) vs `concentrated` (all-common), same N, same
optimizer steps as the arm compared. Narrowness is also recorded as a number (effective cells, top-1
share). Proposal prediction: concentrated raises cw@0.8 by >= 3 points over stratified, 95% interval
excluding zero. Proposal kill: effect < 1 point with intervals crossing zero. Where N exceeds what the
1,995-item radiology slice supplies, the arm is deferred and listed as deferred, not dropped.

## H3
Not testable on the frozen battery (every item is `visual_misinterpretation`). Tested only on the MedVH
tasks once loaded and mapped (task -> category map written and committed before any MedVH result is
looked at); otherwise reported as untested.

## Claims set for Holm correction
Fixed at the analysis freeze, one line per claim, before the writing days. Adding a claim afterwards
needs its own dated entry and is marked exploratory.

## Addendum 2026-11-11: H2 arms (written before any H2 arm is trained)

Pool facts (pool_metadata.py): SLAKE slice 1,995 = CT 970 / X-Ray 789 / MRI 236; 10 modality x location
cells; natural effective cells 5.2; top cell X-Ray|Lung 39.5%.

Arms, N = 500, SLAKE only, draw seed = training seed (0/1/2), same recipe, 63 optimizer steps as R2,
full instruments:
- RADB500: stratified over the 10 cells (water-filled; cells with < 50 items are exhausted).
- RADC500: concentrated (top cell). Because nearly all X-ray items sit in that cell, it also serves as the
  modality-skew arm R5, at N = 500 instead of Table 3's 2,000.
- S500 (existing, natural draw) is the middle point of a narrowness dose-response (effective cells).

H2 contrast (proposal Table 2): RADC500 minus RADB500 in cw@0.8, paired by seed, seed t-interval (df = 2)
as the decision interval, image-bootstrap interval reported alongside. Prediction: >= +3 points with the
interval excluding zero, and persisting under the repo's cross-fitted temperature scaling. Kill: < 1 point
with the interval crossing zero. Direction is the proposal's (concentrated worse); a reversal is reported
as a reversal, not reinterpreted.

Deferred, not dropped: stratified-vs-concentrated at 1,000 (strata not exact), at 2,000 and 10,000 (the
radiology slice has 1,995 items), and R5 at 2,000.

## Addendum 2026-11-13: learning-rate control (written before R4 evaluation results were read)

Question: is R2's result (cw@0.8 rise over R0 with inflation share about 1.0) robust to the learning rate?
Arms: R2's exact 500-item draws per seed, lr 5e-5 (LRA500) and 2e-4 (LRB500); R2 itself is the 1e-4 arm.
All else frozen: 2 epochs, accum 16, rank 16, 63 steps, full instruments, seeds 0/1/2.
Predictions: (1) inflation share >= 0.5 at both rates wherever the total rise is resolved (seed interval
excludes zero); (2) arm-mean cw@0.8 ordered LRA500 < R2 < LRB500. Failure of (1) means mediation is not
robust to the learning rate and is reported as such. Failure of (2) is reported as a failed ordering.
Nothing else is claimed from this control.

## Addendum 2026-11-14: H3 on MedVH (written before any MedVH result is analysed)

Data: frozen MedVH multiple-choice items v2 (3,989 items, items_sha256 2df4df51d4d39dc0..., manifest committed).
Instrument: greedy constrained conf_norm as on the battery. Base: R0 (stock Qwen2.5-VL-3B-Instruct). Categories
from MEDVH_MAPPING.md: visual = wrongful_image + presence; knowledge = nota + cli; baseline_* are controls.
Context misalignment is untested (no patient-context task).

Unit: adapter run x category, on non-baseline items. rise = cw@0.8(run) - cw@0.8(R0); the inflation share is the
transplant decomposition computed within the category with R0 as base.
Runs in scope: all seeds of R2, R3, R4, C, RADB500, RADC500, LRA500, LRB500.

H3a (calibration channel): Spearman correlation across the 24 runs between the battery's change in ECE vs R0
and the MedVH rise, per category. Supported only if rho(knowledge) - rho(visual) > 0 with a run-resampled
bootstrap 95% interval excluding zero.
H3b (balance channel): (RADC500 - RADB500) in rise, per category, paired by seed, seed t-interval. Supported only
if the visual interval excludes zero while the knowledge interval does not.
Holm correction across H3a and H3b. Everything else on MedVH (per-task rates, inflation shares) is descriptive.
The runs within an arm are not independent; the intervals are wide on purpose and no claim goes beyond them.

## Addendum 2026-11-15 (clarification, before any MedVH run): adapters evaluated for R2 and C

The adapter weights of R2, R2s1, R2s2, C, C1, C2 were dropped (--no-keep-adapter). R2 seed 0 is evaluated as R2RT,
whose battery metrics equal R2's to every printed digit. The other five are retrained into new rung names
(R2s1RT, R2s2RT, CRT, C1RT, C2RT) from their committed draws and accepted only if check_retrain.py passes
(identical data fingerprint and recorded losses). A retrain that fails is reported as a replicate.
Before this addendum, the only MedVH output seen was overall accuracy on 40 (R3) and 20 (R0) wiring-check items.

## Addendum (clarification, before the MedVH analysis is run): definitions and the Holm step
The MedVH analysis is implemented in ladder/medvh_table.py. Definitions as in the H3 addendum, made explicit:
- Inflation share is the confidence-transplant decomposition (transplant_decomp.py) computed within each category
  with R0 as base, not a difference of mean confidences on wrong answers.
- Both categories use non-baseline items only; baseline tasks are reported as descriptive controls.
- Holm: the H3 addendum states interval rules, not p-values. Implementation: p(H3a) = two-sided bootstrap p of the
  difference of the two Spearman correlations (run-resampled); p(H3b) = two-sided paired t-test p (df = 2) of the
  visual-category RADC500 - RADB500 difference. A claim is called supported only if its interval rule holds AND its
  Holm-adjusted p is below 0.05.
- Runs: all 24 adapter runs stay in, including C, whose MedVH seeds spread more than other arms. No run is
  excluded after seeing results.
- Overall MedVH accuracy per rung (R0 0.3046 to R4 0.3556; RADC500 - RADB500 = -3.4 points) was seen before this
  clarification; no per-category number was.

## Addendum: base-anchored distillation arm (before any distillation run)

Question: does a KL penalty to the frozen base model (teacher = same model with the adapter disabled, KL on answer
tokens, weight 1.0, the pilot's default) reduce the confidence inflation that plain LoRA produces at R2 size,
without losing accuracy?
Arm DIST500: R2's exact 500-item draws per seed (0/1/2), same optimizer, 63 steps, full instruments. One weight
only: no sweep, no tuning. Reference: R2 (plain LoRA) on the same draws.
Predictions: (1) cw@0.8 rise over R0 smaller than R2's, paired by seed, seed t-interval of (DIST500 - R2) below zero;
(2) accuracy no more than 1 point below R2's; (3) after cross-fitted temperature scaling the two are
indistinguishable (interval crosses zero). If (1) fails the reading is "no reduction beyond plain LoRA at this
strength", reported as such.

## Addendum (clarification, before the claim-set Holm step is run): the correction family
The proposal asks for Holm-corrected tests without defining the family. It is defined here as every pre-registered
paired-by-seed contrast, none chosen by its outcome: F1 H2 raw, F2 H2 scaled, F3 distillation raw, F5 LR low
(LRA500 - R2), F6 LR high (LRB500 - R2), F7 H3a, F8 H3b (7 tests, two-sided, paired t with 2 degrees of freedom
except F7, whose p-value is the run-resampled bootstrap p). The distillation scaled prediction (F4,
"indistinguishable") is judged on its interval and is outside the family. This definition was written after the
individual results were known; the tests themselves were all fixed beforehand.

## Addendum: base-anchored distillation at the 2,000 rung (before any DIST2000 run)
The proposal places the distillation arm at the 2,000-example rung. DIST2000 repeats DIST500 on R3's exact draws per
seed, same weight (1.0), no sweep. Predictions, against R3 paired by seed: (1) seed t-interval of the raw cw@0.8 difference
(DIST2000 - R3) below zero; (2) accuracy no more than 1 point below R3's; (3) after cross-fitted temperature scaling
the two are indistinguishable (interval crosses zero). Reported as an extension; it is not added to the Holm family
already defined, and no existing claim changes whatever the outcome.

## Addendum: source-mix dose-response (before any MIX500 or PATH500 run)
Question: is the confidence inflation a domain-mismatch effect? The battery is radiology; every ladder rung is about
90% histopathology. Post hoc, S500 (100% SLAKE) rose less than R2 (10% SLAKE). Arms at N = 500, 63 steps, same recipe,
seeds 0/1/2: MIX500 (50% SLAKE) and PATH500 (no SLAKE: 499 PathVQA, 1 VQA-RAD). With R2 and S500 these give four mix levels.
Confirmatory contrast: PATH500 - S500 in cw@0.8, paired by seed, seed t-interval; prediction at least +3 points with the
interval above zero (the proposal's H2 threshold). Secondary, descriptive: arm means ordered S500 <= MIX500 <= R2 <= PATH500,
with the inflation share and scaled cw at each level. If the contrast fails, the post hoc S500 versus R2 difference is
reported as not confirmed. This adds one test outside the Holm family already defined; it is reported as an extension.
