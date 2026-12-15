# CT: the coverage-transfer equation for confident errors

Registered 15 December 2026, before the equation is computed on any run listed in section 3. The analysis code follows in a
separate commit, tested on synthetic predictions only, and is committed before it touches a real run. Results go in dated
sections at the end; no text above them is edited afterwards.

## 1. Why

- **P2 of block K failed.** Eq. 3 predicted cw@0.8 from the base model and the slope k with an MAE of 4.06 points (Spearman
  0.38) across the 12 held-out arms.
- **A diagnostic located the failure** (`PREREG_NOTE_K_SHARPENING.md`, section 12). The k → coverage step fails: one average
  slope under-predicts how many answers cross 0.8.
- **Given the observed coverage, the fine-tuned model's confident errors are close to the base's errors at that coverage.**
  The error is 0.88 points on all items and 1.25 on binary items, with Spearman 0.97 both ways.
- **That diagnostic is exploratory.** It used the same 12 arms as P2. This note tests the relation on runs never used for it.

### Prior work (searched 15 December 2026)

- **Label-free accuracy estimation from unlabelled data**, for example Platanios et al. (agreement rates) and Donmez et al.
  ATC (Garg et al., ICLR 2022), DoC (Guillory et al., ICCV 2021) and agreement-on-the-line (Baek et al., NeurIPS 2022) are
  in the same family; the paper cites them only after checking them.
- **These methods estimate one model's accuracy under a distribution shift.** None found links a base model's labelled
  risk-coverage curve to its fine-tuned version's confident errors.
- **The A12 proposition is related but different.** It bounds what monotone maps of the fine-tuned confidences can remove.
  CT is an empirical claim about the error content of the fine-tuned ranking at every coverage.

## 2. The equation (fixed now)

Notation:
- τ = 0.8.
- κ_f(τ) is the share of items the fine-tuned model answers with confidence ≥ τ. It is computed without labels.
- E_b(q) is the base model's number of wrong answers among its ⌊q·n + 0.5⌋ most confident items, divided by n. It is the
  base's risk-coverage curve, in confident-error units, and needs the base's labels.

> **CT equation:** cw_f(τ) = E_b(κ_f(τ)).

The fine-tuned model makes the base model's confident errors, at the fine-tuned model's coverage.

**Cross-fitted estimator (primary).**
- Items are split into two image folds, fold = int(sha256(image_key), 16) mod 2, as in P4 and CM.
- For evaluation fold B, E_b is computed on the other fold A from the base's confidences and labels, and κ_f is measured on
  fold B from the fine-tuned confidences alone.
- The prediction for fold B is E_b^A(κ_f^B). The run-level prediction is the item-weighted mean over the two folds.
- No label of the fine-tuned model, and no label of fold B, enters the prediction.

**Baselines (all cross-fitted the same way where they use labels):**
1. **Self-confidence:** Σ over items with conf_f ≥ τ of (1 − conf_f), divided by n. It trusts the fine-tuned model's own
   calibration and uses no labels.
2. **Eq. 3 with a label-free slope.**
   - k̂ is fitted by the Eq. 1 fit on fold A's binary items.
   - κ̂ is the share of fold-B items with σ(k̂·|u_b|) ≥ τ, where u_b is the logit of the base confidence.
   - The prediction is E_b^A(κ̂). This is Eq. 3 written in the same form.
   - It is unavailable where there are no binary items (OmniMedVQA).
3. **No change:** the base's own cw@0.8 on the same items.

## 3. Data

**Never used for this equation.** Arms are seed means over the runs listed.

**Set Q, battery, Qwen2.5-VL-3B (29 arms):**

| arms | runs |
|---|---|
| R2 | R2, R2s1 to R2s4 |
| EP1 | EP1, EP1s1, EP1s2 |
| EP10 | EP10, EP10s1, EP10s2 |
| EPG at epochs 3, 5 and 7 | EPG, EPGs1 and EPGs2, checkpoints 3, 5 and 7 |
| DIST500 | 5 seeds |
| DIST2000 | 5 seeds |
| DISTC | 3 seeds |
| DISTL025, DISTL05, DISTL2 | 3 seeds each |
| DISTL4 | 5 seeds |
| LSA | 5 seeds |
| LSB | 3 seeds |
| M1, M1REG | 3 seeds each |
| LSG at epochs 2, 5 and 10 | LSG, LSGs1 and LSGs2 |
| Interpolation, α = 0.25, 0.5 and 0.75, for R2 | R2RT / R2s1RT / R2s2RT |
| Interpolation, α = 0.25, 0.5 and 0.75, for C | CRT / C1RT / C2RT |
| Interpolation, α = 0.25, 0.5 and 0.75, for DIST500 | DIST500 / DIST500s1 / DIST500s2 |

**Left out of set Q:**
- The 12 held-out K arms, used in the diagnostic.
- Exact or near copies of included runs: EP10K and the final EPG equal EP10's replicate; EPG at epochs 1 and 2 match EP1 and
  R2 to within 0.3 points; R2RT equals R2.

**Set O, unexposed OmniMedVQA set (1,225 items), against R0 on the same items (6 arms):**
- R2: R2RT, R2s1RT, R2s2RT.
- C: CRT, C1RT, C2RT.
- DIST500, DISTC, DISTL4 and LSA: 3 seeds each.

**Set D, the two other models (secondary):**
- InternVL3.5-2B: R2, C and LSA (3 seeds each), and EPGI at epochs 1, 2, 5 and 10.
- Qwen3-VL-2B: R2, C and LSA (3 seeds each).

**Known before this note:**
- cw@0.8 for every run.
- The diagnostic in K section 12.
- CM's results, including the A12 floor, for CM sets A and B and for the exploratory runs listed in the CM note (R2 and C on
  three models, the EPG and EPGI checkpoints, R2 on OmniMedVQA).
- The floor is a different quantity: the fine-tuned model's errors at the base's coverage. CT's prediction, the base's errors
  at the fine-tuned model's coverage, has not been computed for any run above.

## 4. Tests

The error is the arm-level absolute difference between predicted and observed cw@0.8 on all items, in points, with seed means
on both sides.

- **CT1 (primary).** Pass if the MAE is at most 2.0 points and the Spearman correlation is at least 0.80, in set Q and in set
  O. These are P2's thresholds, kept unchanged and not tuned to the diagnostic.
- **CT2 (primary).** Pass if the CT equation's MAE is lower than that of every applicable baseline, in set Q and in set O.

## 5. Secondary and descriptive (no pass rule)

1. Binary items only, as in P2.
2. τ = 0.7 and 0.9.
3. The in-sample version, which uses the base's labels on the same items.
4. Set D, per model.
5. Subsets of set Q: arms whose coverage fell below the base's (label smoothing, distillation and anchors) against arms whose
   coverage rose.
6. The five largest arm-level errors, with their coverage and flip rate.

## 6. What each outcome means for the paper

| outcome | paper |
|---|---|
| CT1 and CT2 pass | The CT equation is stated as the paper's quantitative form of "fine-tuning shifts the confidence level": the fine-tuned model makes the base's errors at its own coverage. It explains why CM works (restoring the base's coverage returns the base's errors) and why label smoothing lowers cw (it lowers coverage). It also gives a label-free audit: confident errors estimated from unlabelled images plus a labelled base evaluation |
| CT1 passes, CT2 fails | The relation holds, but a simpler estimator is as good; reported as such |
| CT1 fails | The diagnostic does not generalize. P2's corrected explanation stays exploratory |

## 7. Rules

- No CT number is computed on the runs in section 3 before this note and the code are committed and pushed.
- The arm lists, the fold rule, τ, the baselines and the pass rules are fixed here.
- A computation error found later is fixed in a dated note, and both results are reported.
- Quantile transport and agreement-stratified variants of CM, if pursued, get their own dated registration.

## 8. Commands

From the repository root, once the code is committed: `py analysis_code/ct_coverage_transfer.py`. Outputs go to
`ladder/outputs/ct/`.

## 9. Correction before any computation, 15 December 2026

Baseline 2 in section 2 writes the coverage as the share of items with σ(k̂·|u_b|) ≥ τ. Eq. 3 as registered in block K uses
σ(k·u_b), with no absolute value. The two agree on binary items, where the chosen answer's confidence is never below 0.5. On
multiple-choice items with confidence below 0.5, the absolute value would wrongly count uncertain answers as confident.

The code follows block K's definition, σ(k̂·u_b). This correction is committed before any CT number exists.
