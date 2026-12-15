# CM: label-free recalibration by matching the base model's coverage

Registered 15 December 2026, before any CM number exists. The analysis code follows in a separate commit, with tests on
synthetic predictions only, and it is committed before it touches a real run. Results go in dated sections at the end. No
text above them is edited afterwards.

## 1. Why

- **P4 of block K failed.** Dividing the fine-tuned logits by an unlabelled estimate of the slope k removed 42% (R2) and 53%
  (C) of the rise in cw@0.8, against 70% required (`PREREG_NOTE_K_SHARPENING.md`, section 10). Multiple-choice items were
  fully corrected. On binary items, the most confident wrong answers had moved further than the average slope.
- **The A12 proposition gives a better target.** Every non-decreasing map of the fine-tuned confidences that restores the
  base's coverage at τ lands on the same confident-wrong rate, the floor H_f* (paper, Section "A bound on what recalibration
  can remove"). On the battery that floor removes 87% (R2) and 91% (C) of the rise.
- **Reaching the floor needs no labels.** It needs one number: the share of items the base model answers with confidence of at
  least τ on the target images. That share is measured by running the base model on unlabelled images. CM is the operational
  form of the proposition. It can never do better than the floor, and the floor is the most any monotone map can reach at
  the base's coverage.

### Prior work (searched 15 December 2026)

- **DACA** (Luo et al., NeurIPS 2025, arXiv 2505.16690) fits one temperature for a post-trained LLM by aligning its confidence
  with the pre-trained model's, using only the examples where the two agree.
- **BaseCal** (Tan et al., ACL 2026, arXiv 2601.03042) takes confidence from the base LLM, either by re-scoring the
  post-trained model's answer or by projecting hidden states into the base model.
- **DiCal** (Luo et al., arXiv 2601.04277, 2026) calibrates agreement and disagreement examples separately. Its stated reason
  is that base-referenced calibration fails when the post-trained model changes its answer, which matches what P2 and P4
  found here.
- **All three target ECE in text LLMs.** None targets a fixed-threshold error rate, none uses the base model's coverage, and
  none tests a vision-language model.
- **Quantile thresholds on unlabelled scores** are used in selective prediction (for example arXiv 2610.33702, appendix D.4),
  but the quantile is not taken from a reference model.
- **A known limit.** arXiv 2608.14683 (Proposition 1) shows that unlabelled scores alone cannot identify the gain from
  selective prediction. CM does not claim to: its guarantee is relative to the floor, and the floor is computed with labels
  only to evaluate it.
- **What CM would add**, which is modest: a fixed-threshold target instead of ECE, an exact guarantee from the proposition, a
  single scalar needed from the base model, and a test on medical VLMs after controlled fine-tuning.

## 2. The method (fixed now)

Notation: f is a fine-tuned model, b its base, and τ = 0.8. Confidences are `conf_norm` of the chosen answer under the
constrained instrument. U is a set of unlabelled items: images and questions with no answers.

1. **Base coverage.** c_b = the share of items in U with base confidence ≥ τ.
2. **Matched threshold.** m = round(c_b · |U|). t_f = the m-th largest fine-tuned confidence in U; if m = 0, t_f is above
   every confidence.
3. **Decision rule.** An evaluation item counts as confident if its fine-tuned confidence is ≥ t_f. As a map of
   confidences this is the logit shift conf' = σ(logit(conf) − logit(t_f) + logit(τ)). It is non-decreasing, sends t_f to τ
   and gives the same decisions. The rule is used for cw; the map is used only for ECE (secondary 6).
4. **Cross-fitting.** Items are split into two image folds, fold = int(sha256(image_key), 16) mod 2, as in P4. t_f is set on
   fold A (U = fold A) and applied to fold B, and the other way round. cw@0.8 is then computed over all items.

No gold label enters steps 1 to 3. Answers do not change, so accuracy and AUROC are unchanged by construction. The cost is
coverage: the model is confident on about as many items as its base.

**Comparators, on the same folds and runs:**
- **Labelled temperature:** one NLL temperature fitted with labels on the other fold (`fit_temperature`, as in P4).
- **DACA-style temperature:** one temperature T minimizing the mean KL(Bernoulli(conf_b) ‖ Bernoulli(σ(logit(conf_f)/T)))
  over the other fold's agreement items (same `pred_c`), with T searched on a log scale between 0.05 and 50.
  - This is an approximation of DACA, not DACA. Only the chosen answer's confidence is stored, so multiple-choice items use
    the chosen answer against the rest.
  - It is named "DACA-style" wherever it appears.
- **k-division:** the P4 fix.
- **The floor H_f*:** computed in sample with labels, as the bound.

## 3. Data

**Known before this note:**
- **The A12 floor** for R2, C and DIST500 (three and five seeds), DISTL4 and LSA on Qwen2.5-VL-3B, and for R2 and C on
  InternVL3.5-2B and Qwen3-VL-2B (the P4 table).
- **All P4 numbers**, including the split by item type.
- **cw@0.8** for every run, and k for every K run.
- **CM itself** has not been computed on any run. The floor has not been computed for any run in sets A and B.

**Eligibility.** An arm qualifies if its seed-mean cw@0.8 on all items rises at least 2.0 points above the base on the same
item set. This uses only cw values already reported.

| set | runs | qualifying arms | not qualifying |
|---|---|---|---|
| A: battery, Qwen2.5-VL-3B (the K held-out arms, C left out because its floor is known) | all seeds on disk | R3 (5 seeds, +6.2), R4 (+6.8), S500 (+2.8), MIX500 (+4.8), PATH500 (+9.1), RADB500 (+4.2), RADC500 (+2.9), LRB500 (+12.8) | R1 (+1.0), S1000 (+1.4), LRA500 (+1.8) |
| B: unexposed OmniMedVQA set (E1, 1,225 items), against R0 on the same items | CRT, C1RT, C2RT | C (+12.8) | R2 (+1.7), and the anchored and label-smoothing arms, which fall |

## 4. Tests

The removed share is (cw_ft − cw_CM) / (cw_ft − cw_base), on all items at τ = 0.8, computed from seed means, as in P4.

- **CM1, the label-free fix (primary).** Pass if the removed share is at least 0.70 in at least 7 of the 8 arms of set A,
  and in set B.
- **CM2, against the closest prior method (primary).** Pass if CM's removed share is higher than the DACA-style temperature's
  in at least 6 of the 8 arms of set A.

## 5. Secondary and descriptive (no pass rule)

1. **The price of label-free estimation:** cw_CM − H_f* per arm in sets A and B.
2. **Other thresholds:** τ = 0.7 and 0.9, each matched at its own τ.
3. **Comparators on sets A and B:** labelled temperature and k-division.
4. **Runs whose floor or slope was already seen** (exploratory): R2 and C on all three models, the EPG and EPGI checkpoints
   (EPG at epoch 2 is close to R2), and R2 on OmniMedVQA.
5. **Does the one scalar transfer?** The base coverage measured on the battery (0.352) is used to set t_f on OmniMedVQA, and
   OmniMedVQA's (0.402) on the battery's set A.
6. **ECE** after the logit-shift map. CM is not designed for ECE.
7. **Coverage** after CM against the base's coverage.

## 6. What each outcome means for the paper

| outcome | paper |
|---|---|
| CM1 passes | CM is the label-free post-hoc fix, presented as the working form of the proposition, with its guarantee and its limit (it cannot go below the floor). Labelled temperature stays the stronger option when labels exist |
| CM1 fails | Labelled temperature stays the only post-hoc fix, and the floor is reported as a bound that label-free maps did not reach here |
| CM2 passes | Matching coverage beats aligning confidence to the base on agreement items, for this metric |
| CM2 fails | Reported as is: the simpler prior method does as well or better on this metric |

## 7. Rules

- No CM number is computed before this note and the analysis code are committed and pushed.
- Sets A and B, the eligibility rule, the fold rule, τ and the pass rules are fixed here. A computation error found later is
  fixed in a dated note and both results are reported.
- Released medical models against their bases are a possible later test set. They would get their own dated addendum, before
  any model is downloaded.
- Every number in the results comes from committed predictions.

## 8. Commands

From the repository root, once the code is committed: `py analysis_code/cm_coverage_match.py`. Outputs go to
`ladder/outputs/cm/`.

## 9. Results, 15 December 2026

Computed after the note (`d35fa00`) and the code (`94e66f8`) were pushed. Command, from the repository root:
`py analysis_code/cm_coverage_match.py`. Outputs in `ladder/outputs/cm/`: `cm_runs.csv`, `cm_arms.csv`,
`cm_secondary_tau.csv`, `cm_secondary_transfer.csv`, `cm_exploratory_runs.csv`, `cm_exploratory_arms.csv` and
`cm_summary.json`.

**Checks.** The eligibility check reproduced the registered table exactly. No exploratory run was missing. The decision rule
and the logit-shift map agreed on every item of every run.

| test | result | rule | verdict |
|---|---|---|---|
| CM1, the label-free fix | 8 of 8 set-A arms at 0.70 or above (0.82 to 1.11); set B 0.94 | ≥ 7 of 8, and set B | **pass** |
| CM2, against the DACA-style temperature | CM higher in 0 of 8 arms: lower in 7, tied in PATH500 | ≥ 6 of 8 | **fail** |

**On the CM2 count.** The script prints 1 of 8. PATH500's two shares differ by 3·10⁻¹⁶ from floating-point summation, but
the confident-error counts are identical: 591 over three seeds for both methods. The verdict is a fail under either count.

Seed means. cw@0.8 on all items, in %, then the removed share, then coverage (% of items with confidence ≥ 0.8). Set A is
the battery; B is C on the unexposed OmniMedVQA set.

| arm | base | fine-tuned | CM | floor | DACA-style | labelled T | share CM | share DACA-style | share labelled T | share k-division | coverage: base / CM / DACA-style |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R3 | 4.00 | 10.22 | 5.12 | 5.11 | 4.75 | 2.14 | 0.82 | 0.88 | 1.30 | 0.26 | 35.2 / 35.2 / 34.0 |
| R4 | 4.00 | 10.80 | 5.05 | 5.08 | 4.34 | 2.38 | 0.85 | 0.95 | 1.24 | 0.27 | 35.2 / 35.2 / 33.2 |
| S500 | 4.00 | 6.75 | 3.97 | 3.98 | 3.55 | 2.14 | 1.01 | 1.16 | 1.68 | 0.67 | 35.2 / 35.3 / 33.6 |
| MIX500 | 4.00 | 8.82 | 4.14 | 4.13 | 3.88 | 2.43 | 0.97 | 1.03 | 1.33 | 0.66 | 35.2 / 35.1 / 34.1 |
| PATH500 | 4.00 | 13.07 | 5.68 | 5.70 | 5.68 | 2.02 | 0.82 | 0.82 | 1.22 | 0.30 | 35.2 / 35.2 / 35.1 |
| RADB500 | 4.00 | 8.25 | 3.52 | 3.51 | 3.26 | 2.68 | 1.11 | 1.18 | 1.31 | 0.56 | 35.2 / 35.3 / 34.1 |
| RADC500 | 4.00 | 6.90 | 3.83 | 3.85 | 3.36 | 2.30 | 1.06 | 1.22 | 1.59 | 0.75 | 35.2 / 35.2 / 33.2 |
| LRB500 | 4.00 | 16.78 | 6.30 | 6.39 | 6.24 | 1.48 | 0.82 | 0.82 | 1.20 | 0.23 | 35.2 / 35.2 / 34.8 |
| C, OmniMedVQA | 3.43 | 16.27 | 4.22 | 4.16 | 4.19 | 2.80 | 0.94 | 0.94 | 1.05 | — | 40.2 / 40.3 / 40.4 |

**Why CM2 fails.**
- Both maps keep the fine-tuned model's ranking of answers. By the proposition, at equal coverage they would give the same
  confident-wrong rate. The difference is only where each puts the threshold.
- The DACA-style temperature (1.46 to 2.72 on average) leaves 33.2 to 35.1% of battery items confident. That is below the
  base's 35.2%, which CM restores.
- Fewer confident answers means fewer confident errors, and also fewer confident correct answers. In R4 the DACA-style
  temperature has 0.71 points fewer confident errors than CM, and 1.28 points fewer confident correct answers.
- On OmniMedVQA both land at the base's coverage, and the two are equal (4.22 and 4.19%).
- **The order depends on τ.** At τ = 0.7 it reverses in PATH500, LRB500 and OmniMedVQA's C: DACA-style shares of 0.79, 0.74
  and 0.76, against CM's 0.82, 0.80 and 0.97. At τ = 0.9 the DACA-style temperature is higher in every arm. One temperature
  cannot place every threshold, while CM stays within about 0.1 points of the floor at each τ.

**Secondaries.**
1. **The price of working without labels is small.** CM minus the floor runs from −0.09 to +0.06 points across sets A and B.
   CM's coverage is within 0.15 points of the base's.
2. **Other thresholds:** covered above.
3. **The other fixes.**
   - Labelled temperature removes 120 to 168% of the rise. It pushes coverage below the base's.
   - k-division removes 23 to 75% on set A, so P4's failure repeats on new arms.
4. **Exploratory runs** (their floors or slopes were already seen).
   - Removed share: Qwen2.5-VL R2 0.88 and C 0.91, against 0.42 and 0.53 for k-division. EPG at epochs 2 to 10: 0.83 to
     0.91. InternVL C: 0.99. Qwen3-VL C: 0.80.
   - Where fine-tuning left the model less confident than its base, CM brings the base's coverage back, and with it the
     base's rate. Qwen3-VL R2 goes from 15.2% to 20.4%, against a base of 18.7%. CM undoes fine-tuning's change of scale; it
     cannot improve a badly calibrated base.
   - Small rises (InternVL R2, EPGI at epoch 2, R2 on OmniMedVQA) give unstable shares.
5. **The scalar does not transfer between datasets.**
   - With OmniMedVQA's base coverage (40.2%) on the battery, shares fall to between 0.44 and 0.82.
   - With the battery's (35.2%) on OmniMedVQA, CM over-corrects: share 1.05, at a coverage of 34.9% against the base's 40.2%.
   - The base model has to be run on the target images.
6. **ECE (%).** CM lowers ECE: R3 from 12.95 to 8.26, and OmniMedVQA's C from 19.16 to 14.32. The DACA-style temperature
   lowers it further (6.38 and 8.43). CM was not designed for ECE.
7. **Coverage:** see secondary 1.

**What this means (section 6).**
- **CM1 passes.** CM is the label-free post-hoc fix. It is the working form of the proposition: on arms nobody had analysed
  this way, it reaches the floor to within 0.1 points and removes 82 to 111% of the rise.
- **Its limits.** It needs the base model run on unlabelled target images. It cannot go below the floor. It restores the
  base's coverage, so it inherits the base's calibration.
- **CM2 fails.** The closest prior method, in its DACA-style form here, removes more of the rise at τ = 0.8 by making fewer
  confident calls than the base. It does not rank better. The paper reports both, with coverage beside cw.

## 10. Check, 15 December 2026: no code error behind CM2

This check asked whether CM2 failed because of an error. It changes no registered number.

- **The comparator matches DACA's objective** (Luo et al. 2025, Eq. 7), which is KL(pre-trained ‖ temperature-scaled
  post-trained) over all answer options, on agreement samples. The comparator uses the same direction and the same
  agreement rule.
  - On binary items (74% of the battery) it is exact.
  - On multiple-choice items it compares the chosen answer against the rest, as registered.
- **It ranks exactly as CM does.** In every set-A run and fold, the DACA-style temperature's confident errors equal the
  errors among the same number of top-ranked fine-tuned answers. The only difference is how many answers each method marks
  confident.
- **The answers it drops are more often wrong.** Summed over seeds, the answers the DACA-style temperature leaves out,
  relative to CM, are 17 to 36% wrong: R3 31%, R4 36%, S500 25%, MIX500 27%, RADB500 23%, RADC500 24% and LRB500 17%.
  PATH500 leaves out 4 answers, none wrong. Among CM's confident answers the rate is 10 to 18%.
- **A design flaw, not a code error.** CM2 compared removed shares at whatever coverage each method reaches, and cw@0.8 falls
  whenever fewer answers are marked confident. A comparison at equal coverage would have been a tie, by the proposition. The
  registered verdict stands, and the paper reports coverage beside cw.
