# SW: why coverage transfer holds, and the fixes at matched coverage

Registered 16 December 2026, before any quantity defined in sections 2 and 3 is computed on a run listed in section 4. The
analysis code follows in a separate commit, tested on synthetic predictions only, and is committed before it touches a real
run. Results go in dated sections at the end; no text above them is edited afterwards.

This note has two parts. Part SW splits the error of the coverage-transfer equation (CT) into terms that say why CT holds.
Part MC reads the training-time fixes at the base model's coverage instead of at the fixed threshold. Neither part has a
pass rule except the two code checks SW0 and MC0. Each fixes in advance how its result will be read in the paper.

## 1. Why

- **CT passed** (`PREREG_NOTE_CT_COVERAGE_TRANSFER.md`): MAE 0.55 points over 29 battery arms and 0.39 over 6 OmniMedVQA
  arms. CT is exact when fine-tuning rescales the confidences monotonically and changes no answer. The runs change 2 to 39%
  of answers, and the paper gives no account of why CT holds beyond that exact case.
- **The committed K fits scatter widely around the affine map** (`ladder/outputs/k/fit_epg_points.csv`). The residual SD is
  0.43 to 0.61 log-odds at epoch 1, 0.95 to 1.05 at epoch 2 and 3.31 to 3.92 at epoch 10.
- **That scatter cannot be noise independent of correctness.** `analysis_code/sw_synthetic_check.py` (committed with this
  note; synthetic data only) simulates it.
  - With the base log-odds SD of 1.4 used in its sections 1 to 4, such noise would make CT miss by +1.3 to +4.7 points and
    cut AUROC by 0.055 to 0.090.
  - Section 5 uses the base spread implied by the committed fits: SD 1.927, from var(z_b) = R²·sd²/((1 − R²)·k²), identical
    in every fit row. There the miss is +1.1 to +2.7 points and the AUROC loss 0.043 to 0.071.
  - The committed CT errors are under 1 point in 24 of 29 battery arms (25 of 29 in-sample). EP1 and R2 lose 0.004 and
    0.017 of AUROC.
- **So one of three things holds, and each means something different for the paper:**
  - the reshuffle at the cut is small or local: a non-linear but monotone map, or noise away from the cut;
  - the reshuffle is large but carries information about correctness that offsets its cost;
  - CT's error is mostly answer changes inside the confident set.
- **The paper attributes CT's worst miss to answer rewrites** (LSG@10: 3.39% observed, 0.85% predicted). A composition shift
  is the alternative: smoothing touched yes/no rows only, with a cap below τ, so the confident set at 0.8 may have moved
  towards multiple-choice items.
- **The fixes table is read at τ = 0.8, where any fix that lowers coverage wins.** By the A12 proposition, every monotone
  recalibration of a fine-tuned model lands on its floor H_f* at the base's coverage. So H_f* is the fair comparison of
  fixes, and the table does not report it for most rows.

### Prior work (searched 15 and 16 December 2026)

- **Swap sets in credit scoring** compare an old and a new scorecard at the same approval rate through the accounts that
  only the new one approves (swap-ins) and only the old one approves (swap-outs) (Experian Insights, "Use of Swap Sets to
  Measure Impact of Model Changes", 7 January 2018). IN, OUT and S below are this analysis, at matched coverage.
- **Prediction churn** (Cormier, Milani Fard, Canini and Gupta, "Launch and Iterate: Reducing Prediction Churn", NeurIPS
  2016; author order to be checked against the proceedings before citing) and **negative flips** (Yan et al., CVPR 2021)
  measure disagreement between model versions. Neither splits a confident-error rate into swap, information and answer
  terms.
- **Garbling and sufficiency** (DeGroot and Fienberg, 1983). The sign result below is their ordering, read at fixed coverage.
- **Selective prediction** (El-Yaniv and Wiener, 2010; Geifman and El-Yaniv, 2017) defines risk-coverage curves and AURC.
- **ReliableNet** (arXiv 2608.09768, 2026) trains a classifier under a cap on the joint probability that an answer is both
  confident and wrong, the quantity this paper calls cw. It needs labels and is shown on small networks trained from
  scratch. It does not decompose anything.
- **MUSE** (arXiv 2602.11776, 2026) maps scores of each new model version onto a fixed reference distribution without
  labels, to keep alert rates stable.
- None found decomposes a fine-tuned model's confident errors against its base model's risk-coverage curve.

## 2. Part SW: the swap decomposition (fixed now)

Notation, per run of n items:
- The base gives answer a_b, confidence p_b and error e_b; the fine-tuned model gives a_f, p_f and e_f.
- At coverage q, m = ⌊q·n + 0.5⌋. T_b and T_f are the top-m items by p_b and by p_f, taken with the stable descending sort
  of `analysis_code/ct_coverage_transfer.errors_top`. At q = κ_f(τ), m equals the number of items with p_f ≥ τ, so
  E_f(κ_f) equals cw_f(τ) exactly.
- IN = T_f \ T_b and OUT = T_b \ T_f, so |IN| = |OUT|.
- s(i) is item i's base coverage position: its rank in that same sort of p_b, most confident first, divided by n.

Terms, all on the whole run (both folds together):
- **CT error, in-sample:** r(q) = E_f(q) − E_b(q), with E the number of errors in the top-m set divided by n. At q = κ_f(0.8)
  this is obs − ct_in_sample of the CT outputs.
- **Answer term:** Δ_ans = (1/n) Σ over T_f of (e_f − e_b). It is non-zero only where the answer changed.
- **Rank term:** Δ_rank = (1/n) [Σ over IN of e_b − Σ over OUT of e_b].
- **Identity:** r = Δ_ans + Δ_rank, exactly.
- **Base error curve, cross-fitted:** items are split into two image folds, fold = int(sha256(image_key), 16) mod 2, as in
  CT and CM. For each fold A, ρ̂_A is the non-decreasing (isotonic, pool-adjacent-violators) regression of e_b on position
  among fold A's items, where position is the rank by p_b within fold A divided by n_A. An item in fold B is assigned
  ρ̂_A at its whole-run position s(i). No item's own base label enters its ρ̂ value.
- **Stratified curve:** ρ̂_{A,g}, fitted the same way within stratum g, with positions still taken among all of fold A's
  items. Battery strata: binary items the base answered yes; binary items it answered no; every other item. Binary means
  `common.binary_mask`. OmniMedVQA has no binary items, so its stratified curve is the pooled one. A stratum with fewer than
  20 fold-A items uses the pooled curve.
- **Swap cost:** S = (1/n) [Σ over IN of ρ̂(s) − Σ over OUT of ρ̂(s)], computed with the stratified curve (S_strat) and the
  pooled one (S_pool).
- **Composition term:** C = S_strat − S_pool.
- **Information term:** I = S_strat − Δ_rank. I > 0 means the items that entered the confident set were right more often
  than their base positions predict, or the items that left were wrong more often.
- **Decomposition:** r = S_strat − I + Δ_ans, exactly.

Label-free descriptors:
- Turnover μ = |IN| / n.
- Mean swap distance D = [Σ over IN of (s − m/n) + Σ over OUT of (m/n − s)] / |IN|, and the ratio D/μ.
- Flip shares, each divided by n: φ_∩, items in T_f ∩ T_b whose answer changed; φ_in, items in IN whose answer changed.
- Second-order prediction Ŝ₂ = π·Ê′·μ², where Ê′ is the least-squares slope of e_b on s over the base items with
  |s − m/n| ≤ 0.05 (the base's labels, like E_b in CT).

Where each term is evaluated:
- At q = κ_f(0.8), CT's coverage, for the sets of section 4.
- At q = κ_b(0.8), the floor's coverage, for the floor arms and Part MC. There r(κ_b) is the not-removable part computed
  with the stable sort; A12 takes ties in expectation, and both are reported.

Propositions, stated in the paper with proofs:
- **Swap cost is non-negative.** If ρ is non-decreasing in s, then S ≥ 0 for every realisation, because every IN position
  lies below the cut and every OUT position above it.
- **Garbling gives no information.** If, given its base position, an item's base error is independent of whether
  fine-tuning moved it across the cut, then E[I] = 0.
- **Sign.** Without information and without answer changes in the confident set, CT can only under-predict, by S.
- **Second order.** If the reshuffle is additive symmetric noise of scale σ on a smooth score, with unit variance and no
  answer changes, then μ = O(σ), D/μ → c, and S = c·E_b″(q)·μ²·(1 + O(σ)), where c = E[ξ²] / (2·E[ξ⁺]²): π for Gaussian noise,
  about 3.4 for logistic and 4 for Laplace. Here E_b″(q) = ρ′(q), the slope of the base's error rate in coverage.
- The synthetic check confirms the identity to about 1e-17, E[I] ≈ 0 under garbling, and D/μ ≈ c. The second-order
  prediction c·E_b″·μ² is within 10% of S up to σ = 0.3 for all three noise shapes; at σ = 0.6 it runs up to 15% high for
  Gaussian, 19% for logistic and 26% for Laplace noise.

## 3. Part MC: the fixes at matched coverage (fixed now)

Arms, seeds 0 to 2, the rows of the paper's fixes table (`tab:fixes`):

| row | runs |
|---|---|
| R2 (plain LoRA) | R2, R2s1, R2s2 |
| One epoch | EP1, EP1s1, EP1s2 |
| Early stopping at epoch 1 | EPG, EPGs1, EPGs2, checkpoint at epoch 1 |
| Lower learning rate | LRA500, LRA500s1, LRA500s2 |
| KL anchor, λ = 1 | DIST500, DIST500s1, DIST500s2 |
| KL anchor, λ = 4 | DISTL4, DISTL4s1, DISTL4s2 |
| Class margin | M1REG, M1REGs1, M1REGs2 |
| Label smoothing, cap 0.776 | LSA, LSAs1, LSAs2 |
| Label smoothing, cap 0.641 | LSB, LSBs1, LSBs2 |
| Interpolation, α = 0.5 | R2RT_a050, R2s1RT_a050, R2s2RT_a050 |

The two post-hoc rows (temperature scaling of R2, and CM on R2) keep R2's ranking. By the A12 proposition their in-sample
rate at the base's coverage is R2's floor, so they get no new number.

Per run:
- **Matched-coverage rate (primary):** H_f*(τ), the fine-tuned errors among the k_b(τ) items it ranks most confident,
  divided by n, with ties in expectation, as `a12_recalibration_floor.split`. k_b(τ) is the number of items the base
  answers with p_b ≥ τ. τ = 0.8 is primary; 0.7 and 0.9 are secondary.
- **Not-removable part:** N = H_f*(0.8) − H_b(0.8).
- **AURC:** the mean, over k = 1 to n, of the expected selective risk among the top k items, with ties in expectation.
- **Cross-fitted CM rate (secondary):** the threshold is set on one image fold by `cm_coverage_match.matched_threshold` and
  applied to the other.
- Accuracy and AUROC are already known and are copied, not recomputed.
- The SW terms at q = κ_b(0.8).

Summaries: seed means with training-seed t-intervals (df = 2). Comparisons with early stopping pair runs by seed index, as
the paper's other seed comparisons do.

## 4. Data

Part SW, at q = κ_f(0.8), with seeds as listed in the CT note:
- Set Q: the 29 battery arms of CT.
- Set O: the 6 OmniMedVQA arms of CT.
- Set D (secondary): InternVL3.5-2B, 7 arms; Qwen3-VL-2B, 3 arms.

Part SW at q = κ_b(0.8):
- the A12 arms: R2 and C (five seeds), DIST500, DISTL4 and LSA;
- CM's set A (R3, R4, S500, MIX500, PATH500, RADB500, RADC500, LRB500) and C on OmniMedVQA;
- the Part MC arms.

Part MC: the arms of section 3. Secondary, the long-training and control regime: EP10 and LSG@10 (three seeds each), C (C,
C1, C2), DISTC (three seeds) and C at α = 0.5 (CRT_a050, C1RT_a050, C2RT_a050).

**Known before this note:**
- Every committed CT and CM output: per-arm cw@0.8, the CT predictions and their in-sample values (so r is known for every
  arm in sets Q, O and D, and its sign has been read), the CM rates and the floors of CM's sets.
- The A12 split for R2, C, DIST500, DISTL4 and LSA over five seeds; LSA's not-removable part is 0.00 points.
- The fixes table at τ = 0.8: cw, accuracy, AUROC and ECE for every Part MC row.
- The K fits (k, b, R² and residual SD), and the synthetic check of section 1.

**Not computed for any run:** μ, D, φ_∩, φ_in, ρ̂, S, C, I, Δ_ans, Δ_rank, Ê′ and Ŝ₂ at either coverage; H_f* and AURC for
EP1, early stopping, LRA500, M1REG, LSB, the interpolated R2 and the secondary arms; AURC for every arm; and the three-seed
floors of R2, DIST500, DISTL4 and LSA. Because r is known, every rule below that involves r splits a known total; it does
not predict it.

## 5. What is registered

- **SW0 (kill rule on the code).**
  - For every run, |r − (Δ_ans + Δ_rank)| < 1e-12 and |r − (S_strat − I + Δ_ans)| < 1e-12.
  - After seed averaging, r at κ_f(0.8) must match obs − ct_in_sample of `ladder/outputs/ct/ct_arms.csv` (sets Q and O) and
    `ct_arms_D.csv` (set D) to within 1e-9.
  - If either fails, nothing else is read until the code is fixed in a dated note.
- **MC0 (kill rule on the code).** H_f*(0.8) for CM's set A must match the `floor` column of
  `ladder/outputs/cm/cm_arms.csv` to within 1e-9. Same consequence.
- **SW1 (pre-specified reading of the mechanism; no pass or fail).** Set Q at q = κ_f(0.8), medians over the 29 arm means,
  in points. Rows are checked in order, and the first that matches applies:

| reading | rule | what the paper says |
|---|---|---|
| answer-driven | median abs(Δ_ans) ≥ 0.5 and larger than median S_strat | CT's error is mainly answer changes inside the confident set. |
| local reshuffle | median S_strat ≤ 1.0 and median abs(I) ≤ 0.5 | CT holds because fine-tuning reshuffles the confident set locally and without information about correctness. CT's error is a swap cost S ≥ 0, second order in turnover. |
| offsetting reshuffle | median S_strat > 1.0 and median I ≥ 0.5 | Fine-tuning reshuffles the confident set substantially, and the reshuffle carries information about correctness that offsets its cost. CT holds by offset, not by invariance, and "ranking barely moves" is rephrased. |
| mixed | anything else | The terms are reported, with no mechanism claim. |

  The 0.5-point limit is CT's own error scale, and 1.0 is twice that.
- **SW2 (CT's worst misses).** LSG@10 and LSG@5, at q = κ_f(0.8):
  - If Δ_ans ≥ r/2 in both and C < r/2 in either, the paper keeps "it breaks where fine-tuning rewrites many answers".
  - If C ≥ r/2 in both and Δ_ans < r/2 in either, it says "it breaks where fine-tuning moves confident mass between item
    types".
  - If both conditions hold in both arms, it names both. Otherwise it reports the terms as mixed.
- **SW3 (pre-specified reading of turnover; no pass or fail).** Among set-Q arms whose cw@0.8 rose by at least 3 points
  over the base:
  - if μ(κ_f) ≥ 2 points in at least 80% of them, the paper says the confident set changes substantially and CT holds
    despite it;
  - otherwise it says that in those arms CT holds partly because the confident set barely changes.
- **MC1 (per-fix reading).** For each Part MC row, the not-removable part N, with its t-interval:
  - below zero, if the interval lies entirely below zero: the fix ranks better than the base at the base's coverage;
  - above zero, if entirely above: it ranks worse;
  - otherwise it matches the base at the base's coverage.
- **MC2 (the paper's sentence on the fixes).**
  - If no row is below zero: "At the base's coverage no fix beats the base model. The fixes differ in how much coverage
    they add, which a label-free threshold removes."
  - Otherwise: "At the base's coverage [rows] make fewer confident errors than the base: they improve ranking, not only
    coverage."
- **MC3 (against early stopping).** For each training-time row, the seed-paired difference in H_f*(0.8) from early stopping
  at epoch 1, with its t-interval, and the difference in mean accuracy.
  - A row beats early stopping at matched coverage if the interval lies entirely below zero and its mean accuracy is no
    more than 0.5 points lower.
  - The paper lists the rows that do, or states that none does.
- **The fixes table** gains two columns, H_f*(0.8) and AURC, beside the unchanged column at τ = 0.8.

## 6. Secondary and descriptive (no pass rule)

1. Every SW term at q = κ_b(0.8) for the floor arms: each not-removable part split as S − I + Δ_ans.
2. Sets O and D, per model.
3. The second-order check: Ŝ₂ against S_pool, and D/μ against π, 3.4 and 4.
4. τ = 0.7 and 0.9.
5. Binary items only.
6. An in-sample variant, with ρ̂ fitted on all items of the run.
7. Spearman correlations of abs(r) with μ, φ_∩, φ_in, S_strat, C and the global flip rate, over the arms of set Q.
8. Part MC at τ = 0.7 and 0.9, the cross-fitted CM rates, and the secondary regime.

## 7. Rules

- No quantity of sections 2 and 3 is computed on a run of section 4 before this note and the code are committed and pushed.
- The strata, the minimum stratum size, the fold rule, the isotonic fit, the ±0.05 window, the thresholds of SW1 to SW3 and
  MC1 to MC3, and the arm and run lists are fixed here.
- A computation error found later is fixed in a dated note, and both results are reported.
- The readings of SW1, SW2, SW3 and MC2 are written into the paper as stated, whichever applies.

## 8. Commands

    py analysis_code/sw_swap_decomposition.py

Run from the repository root. Outputs go to `ladder/outputs/sw/`. Synthetic tests:
`analysis_code/tests/test_sw_swap_decomposition.py`.

## 9. Results, 16 December 2026

Run with `py analysis_code/sw_swap_decomposition.py` at commit `1c7c386`, after this note (`3f9d4de`) was pushed. Every
registered run was found. Outputs: `ladder/outputs/sw/`. Points are points of confident-wrong; arm values are seed means.

**Kill rules: both pass.**
- SW0: the two identities hold to 7e-18 in every run. r at κ_f(0.8) matches obs − ct_in_sample of the committed CT outputs
  in 45 of 45 arms (sets Q, O and D), to 1e-16.
- MC0: H_f*(0.8) matches the committed CM floors in 8 of 8 arms, to 9e-17.

**SW1: local reshuffle.** Medians over the 29 battery arms: abs(Δ_ans) 0.01, S_strat 0.52, abs(I) 0.27 and I +0.27 points.
The registered sentence applies: CT holds because fine-tuning reshuffles the confident set locally and without information
about correctness, and CT's error is a swap cost S ≥ 0, second order in turnover. The information term is positive in
the median, at about half of the 0.5-point limit, and is reported beside the sentence.

**SW2: mixed.** Neither rule holds in both arms, so the paper reports the terms and withdraws "it breaks where fine-tuning
rewrites many answers":

| arm | r | S_strat | I | Δ_ans | C |
|---|---|---|---|---|---|
| LSG@5 | 1.52 | 1.81 | 0.26 | −0.03 | 0.17 |
| LSG@10 | 2.49 | 2.35 | 0.27 | 0.41 | 0.11 |

**SW3: substantial.** Ten battery arms rose by at least 3 points. All ten have turnover of at least 2 points (4.1 to 11.7).
The registered sentence applies: the confident set changes substantially, and CT holds despite it.

**MC1 to MC3.** Three seeds, training-seed t-intervals (df = 2):

| row | cw@0.8 | H_f*(0.8) | N = H_f* − H_b | MC1 | AURC | accuracy |
|---|---|---|---|---|---|---|
| base | 4.00 | 4.00 | 0 | | 0.174 | 0.662 |
| R2 | 10.45 | 5.04 | +1.04 [−0.98, 3.05] | matches | 0.184 | 0.663 |
| one epoch | 4.25 | 3.90 | −0.11 [−0.58, 0.37] | matches | 0.164 | 0.682 |
| early stopping, epoch 1 | 4.43 | 4.05 | +0.05 [−0.42, 0.51] | matches | 0.165 | 0.682 |
| lower learning rate | 5.75 | 4.01 | +0.01 [−0.48, 0.50] | matches | 0.164 | 0.683 |
| KL anchor, λ = 1 | 5.11 | 4.74 | +0.74 [−0.10, 1.58] | matches | 0.184 | 0.662 |
| KL anchor, λ = 4 | 3.97 | 4.22 | +0.21 [−0.25, 0.67] | matches | 0.178 | 0.666 |
| class margin (M1REG) | 2.76 | 3.55 | −0.45 [−0.63, −0.27] | below | 0.169 | 0.667 |
| label smoothing, cap 0.776 | 2.24 | 4.07 | +0.07 [−0.82, 0.95] | matches | 0.172 | 0.677 |
| label smoothing, cap 0.641 | 1.31 | 4.24 | +0.23 [−1.57, 2.03] | matches | 0.179 | 0.670 |
| interpolation, α = 0.5 | 6.47 | 4.28 | +0.28 [−0.94, 1.50] | matches | 0.174 | 0.670 |

- **MC2:** one row is below zero, so the paper says that at the base's coverage the class-margin arm makes fewer confident
  errors than the base: it improves ranking, not only coverage.
- **MC3: no row beats early stopping.** The class margin is lower at matched coverage by 0.50 points [0.08, 0.92] but loses
  1.54 points of accuracy, beyond the 0.5-point limit. One epoch is lower by 0.15 [−0.08, 0.38], with an interval that
  includes zero.
- Both label-smoothing arms, the anchors and interpolation match the base at its coverage. Their advantage at τ = 0.8 is
  coverage.

**Secondary and descriptive (no rule).**
1. **The floor arms at κ_b(0.8), five seeds**, each not-removable part split as S − I + Δ_ans: R2 0.76 = 1.19 − 0.40 − 0.03;
   C 1.85 = 2.70 − 0.62 − 0.24; DIST500 0.47 = 0.47 − 0.00 + 0.00; DISTL4 0.03 = 0.10 − 0.07 + 0.00; LSA 0.00 = 0.55 −
   0.53 − 0.01. These reproduce the A12 split.
2. **Answer changes sit outside the confident set.** Changed answers among items both models rank confident (φ_∩) are
   0.00 points in 19 of the 29 battery arms and at most 5.2 (EP10). R2 flips 14.8% of its answers, of which 0.2 points lie
   in both top sets and 1.6 among the entering items.
3. **Turnover and its shape.** Median turnover is 4.2 points on the battery. The median D/μ is 3.50, between the logistic
   (3.41) and Laplace (4.0) values and above the Gaussian 3.14. The median Ŝ₂/S_pool is 0.81.
4. **Sets O and D** (medians). OmniMedVQA: r −0.37, S 0.36, I 0.82. InternVL3.5-2B: r −0.12, S 0.47, I 0.31, Δ_ans −0.32.
   Qwen3-VL-2B: r 1.33, S 1.08, I 0.17, Δ_ans 0.92.
5. **τ = 0.7 and 0.9** (battery medians): S 0.73 and 0.29; I 0.47 and 0.07.
6. **Binary items only** (battery medians): S 0.55, I 0.26, C 0.08.
7. **In-sample ρ̂** (battery medians): S 0.48, I 0.24.
8. **Spearman correlation of abs(r)** over the battery arms: turnover 0.61, S_strat 0.59, global flip rate 0.57, φ_in
   0.50, φ_∩ 0.41, C 0.29.
9. **The long-training and control regime at the base's coverage:** EP10 +2.01, C +1.42, DISTC +0.06 and C at α = 0.5
   −0.12. LSG@10 is +6.20 (H_f* 10.21% against 3.39% at τ = 0.8, accuracy 0.607). The cross-fitted CM rates are within 0.1
   points of H_f* in every Part MC row.
