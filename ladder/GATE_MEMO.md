# Gate report (proposal section 5.2 / 7.1, stage 10)

Student: Hridoy Chowdhury. Supervisor: Prof. Dr. Mohammad Motiur Rahman. Date: 2026-11-13.
Scope: R1-R3 (three seeds each), the matched-steps control C, the S500/S1000 arms, and the N = 500 H2
arms. R4 results are NOT used anywhere in this memo.

## 0. Timing deviation (stated first, on purpose)
The proposal requires this memo to exist before the 10,000-example results exist. It does not meet that
rule in full. R4 training was started on the evening of 2026-11-12 to use an idle GPU, with the plan to
commit this memo before the first R4 evaluation finished. That did not happen: the R4 outputs were
committed on 2026-11-13 at 00:09 (seed 0), 06:19 (seed 1) and 15:36 (seed 2), and this memo is committed
after them. Every statement below uses data that existed before R4 was launched.
No R4 evaluation result was read before this memo was written. Checking that R4 had run required opening
the R4 `train.json` and the non-result fields of `run_info.json` (item counts, pass timings, `partial`),
not any accuracy, ECE, cw@0.8 or AUROC value.

## 1. Evidence so far (constrained instrument, tau = 0.8, arm means over seeds 0/1/2)
Hallucination = wrong and confident (cw@0.8). Base R0: 4.0%, ECE 0.067.

| arm | cw@0.8 | change in ECE vs R0 | confidence-inflation share of the rise |
|---|---|---|---|
| R1 (100) | 5.0% | -0.002 | not resolved (total interval crosses zero) |
| R2 (500) | 10.4% | +0.062 | 1.00 |
| R3 (2,000) | 9.5% | +0.058 | 1.00 |
| C (matched-steps control) | 22.6% | +0.168 | 1.01 |
| S500 / S1000 (SLAKE only, post hoc) | 6.8% / 5.4% | smaller | - |

The accuracy-loss component of the rise is between -0.0021 and 0.0000 in every resolved arm, so accuracy
loss explains none of it. Source: `ladder/outputs/ladder/qwen25vl_3b/transplant_arms.csv`.

## 2. H1 against Table 2 and PREREG_R3_R4.md
- Prediction "fraction >= 0.5": met at R2, R3 and C (about 1.0).
- Kill (a) (median change in ECE across ladder arms < 0.02 while hallucination rises): not triggered;
  median over R1, R2, R3 is +0.058.
- Kill (b) (inflation < 0.01 or fraction < 0.2): not triggered; median inflation +0.055. I read both kill
  criteria as medians across the ladder arms. Supervisor to confirm or correct this reading.
- Prediction "ECE rises monotonically with scale": FAILS on the arm means (R2 +0.062, R3 +0.058), though the
  seed intervals overlap heavily.
- R3 against R2's seed band (10.08-10.89%): R3 is 9.5%, 0.6 points below the band and nowhere near the
  growth threshold (about 13.3%). The prereg listed readings for inside the band, more than 2.4 points
  above it, and in between, but had no below-band case. Reported as: no growth with steps and data at two
  revisits; not claimed as "inside the band".

## 3. H2 (prereg addendum 2026-11-11): concentrated minus stratified, N = 500, 63 steps, SLAKE only
| seed | stratified | concentrated | difference |
|---|---|---|---|
| 0 | 7.55% | 6.66% | -0.89 pts |
| 1 | 9.74% | 8.01% | -1.73 pts |
| 2 | 7.46% | 6.05% | -1.41 pts |

- Raw: mean -1.34 points, seed t-interval [-2.39, -0.30]: a reversal of the proposal's direction
  (prediction was at least +3).
- Cross-fitted temperature-scaled: mean -0.42 points, seed t-interval [-1.69, +0.85]: crosses zero,
  below 1 point, so the kill criterion applies and the effect does not persist under scaling.
- Reading: the raw reversal is a confidence-scale difference that one scalar per run removes. It is not
  evidence that narrow training makes the model worse, and it is not evidence that it helps.
- Narrowness table (exploratory, not a prediction): 6.9% (1 cell), 6.75% (S500, about 5.2 cells assumed
  from the pool mix), 8.3% (stratified, 9.5 cells): not monotone.
- Scope limits: one scale (500), radiology slice only, one cell against about ten.

## 4. H3
Not testable on the frozen battery (every item is tagged visual_misinterpretation). MedVH is in hand and
extracted but has no loader. H3 stays "untested" until a task-to-category map is committed before any
MedVH result is read.

## 5. Changes and clarifications to the pre-registration (all dated, none made after seeing results that they affect)
1. ECE sentence corrected before any run (R1 flat; +0.05-0.07 at R2, +0.16-0.18 for C).
2. R5 (X-ray only) and the concentrated arm are the same population (all 789 X-ray items sit in one
   cell); trained once as RADC500, at N = 500 instead of Table 3's 2,000.
3. "Persists under temperature scaling" operationalised as: same sign and the seed interval excludes zero
   (fixed before seeds 1 and 2 were seen).
4. Deferred, not dropped: balance arms at 1,000 (strata not exact), 2,000 and 10,000 (the radiology slice
   has 1,995 items), R5 at 2,000.

## 6. Remaining proposal items
Done: E0 matched pair (3 models), R0-R3 and arms, N = 500 H2 arms, decomposition, temperature probe,
memorisation checks, R4 training and evaluation (not read here).
Remaining: LP-FT, base-anchored distillation, abstention arm, decoding sensitivity, learning-rate sweep,
OOD transfer on OmniMedVQA, replication (MedGemma-4B-it, then LLaVA-Med-7B), MedVH loader and E1/E2,
judge audit on the open-ended subset, Holm correction, figures, results pack.
If the calendar forces cuts, my proposed order (first to go first): OOD transfer, LLaVA-Med-7B replication,
MedGemma-4B replication. I would keep MedVH E1/E2 and the intervention arms above those, because H3 and
the novelty defence against the text-domain studies rest on them. The proposal's minimum viable paper does
not include MedVH, so this ordering is my judgement and needs the supervisor's agreement.

## 7. Branch and venue (supervisor to select)
Proposed branch from section 6.8: mediation high, balance arm shows no effect that survives scaling, so the
headline is a confidence phenomenon, with H2 reported as a reversal and H3 as untested. Branch selected
from Figure 1: [SUPERVISOR].
Venue shortlist: ML4H and MIDL primary, TMLR the standing alternative. [Confirm current deadlines.]

## 8. Requests
1. Confirm or correct the median reading of kill (a) and (b).
2. Select the Figure 1 branch.
3. Agree the cut order in section 6.
4. Acknowledge the timing deviation in section 0.
