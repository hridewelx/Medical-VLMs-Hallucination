# E1M: the unexposed set on the three added models

Registered 23 December 2026, before any added model has answered an item of this set. The runner, analysis and tests are
committed with this note. Results go in a dated section at the end; no text above it is edited afterwards.

## 1. Why

- InternVL3.5-2B, Qwen3-VL-2B and Qwen2.5-VL-7B (4-bit) replicated the confidence shift on the battery only, and 492 of the
  battery's 493 images are in a public training split.
- The unexposed OmniMedVQA set (`PREREG_NOTE_E1_OM7.md`) was run on Qwen2.5-VL-3B only. The paper lists this as not run.
- Every adapter already exists, so this is evaluation only. Nothing is trained.

## 2. Items, instrument and runs (all unchanged)

- **Items:** the frozen 1,225 items of E1, seven modalities, one item per image, hash `48a1697bc664a3e8...`. The deduplication
  covers these models too, because all arms draw from the same training pool.
- **Instrument:** E1's evaluator, prompt and constrained confidence (`eval_e1.py`), with each model's own config.
- **Runs, 27:**

| model | runs |
|---|---|
| `internvl35_2b` | R0; C, C1, C2; R2, R2s1, R2s2; LSA, LSAs1, LSAs2 |
| `qwen3vl_2b` | the same ten |
| `qwen25vl_7b_nf4` | R0; C, C1, C2; R2, R2s1, R2s2 |

## 3. Gate, per model

On R0: at least 10% of items are wrong and below 0.8 (room for a rise), mean confidence is at most 0.90, and at most 5% of
answers fail the format check. A model that fails is "not testable" on all three rules, which is neither a pass nor a fail.

## 4. Registered rules, read on each model separately

- **M1, the effect (E1's rule, unchanged).** Pass: pooled C minus R0 is at least 5.0 points, the 95% item-bootstrap interval
  excludes zero, and the sign is positive in at least 5 of 7 modalities. Fail: below 2.0 points. Anything else is partial.
- **M2, coverage transfer (D3-2's rule).** The cross-fitted CT prediction has a mean absolute error of at most 2.0 points over
  the model's fine-tuned runs, and is below no change and below the model's own confidence. The third baseline of D3-2 needs
  yes/no items, which this set does not have.
- **M3, coverage matching (D3-3's rule).** For each of C and R2 whose seed-mean rate rises by at least 2.0 points, cross-fitted
  coverage matching removes at least 70% of the rise.

These are outside the confirmatory family. All nine verdicts are reported, whatever they are.

## 5. Descriptive, no rule

R2 and LSA against R0, per seed and per modality; accuracy, mean confidence, AUROC and coverage of every run.

## 6. What is already known, and what each outcome means

- **Known:** the battery results of all these runs, and E1 on the 3B (+12.84 points; CT 0.39 over arms and 0.68 over runs;
  matching removes 94%). On the battery, CT's error was 0.58 on InternVL, 1.46 on Qwen3-VL and 0.96 on the 7B.
- **M1 passes on a model:** its replication extends to unexposed images. **Partial or fail:** the paper says that model's
  replication is shown on the battery only, and gives the numbers.
- **M2 or M3 fails on a model:** the paper reports it and narrows the claim to the models where it holds.

## 7. Rules

- No result is read until all 27 runs finish. `e1m_analysis.py` refuses to print before that. An interrupted run resumes from its
  saved answers.
- Items, runs, thresholds and code are fixed here.
- If some runs are not finished by 5 January 2027, the finished ones are reported, and a rule with missing runs is "not
  completed".

## 8. Left out on purpose

- **Anchored arms on the added models.** They need new training. Label smoothing, which beat the anchor in every seed
  comparison, already replicated on both 2B models.
- **Label smoothing on the 7B, and more seeds.** They need new 7B training and no claim in the paper depends on them.
- **The open-ended test on the added models.** It stays a one-model result and the paper says so.

## 9. Commands and cost

From `ladder/`: `py run_e1m.py` (GPU, about 3 hours, estimated from these models' battery timings). From the repository root:
`py analysis_code/e1m_analysis.py`. Tests: `analysis_code/tests/test_e1m_analysis.py`. Applied to the committed 3B runs, the
analysis reproduces E1's published numbers.

## 10. Results, 23 December 2026

All 27 runs finished, 1,225 answers each, with no item skipped. The note, runner, evaluator and analysis are unchanged since
registration (26d20dd). Output: `outputs/e1/e1m_summary.json`, `e1m_runs.csv` and one folder per run.

**Gate on R0.** The 7B passes. Both 2B models fail, because their base is already very confident on this set.

| model | wrong and below 0.8 (at least 10%) | mean confidence (at most 0.90) | format failures (at most 5%) | gate |
|---|---|---|---|---|
| InternVL3.5-2B | **7.7%** | **0.907** | 0.0% | fail |
| Qwen3-VL-2B | 10.8% | **0.913** | 0.0% | fail |
| Qwen2.5-VL-7B | 28.9% | 0.741 | 0.0% | pass |

**The nine verdicts.** Three pass, and six are not testable, which section 3 defines as neither a pass nor a fail.

| model | M1, effect | M2, coverage transfer | M3, coverage matching |
|---|---|---|---|
| InternVL3.5-2B | not testable | not testable | not testable |
| Qwen3-VL-2B | not testable | not testable | not testable |
| Qwen2.5-VL-7B | **pass** | **pass** | **pass** |

- **M1 on the 7B:** C minus R0 is +14.91 points [+13.14, +16.68], positive in 7 of 7 modalities, +17.2 / +14.7 / +12.8 by seed.
- **M2 on the 7B:** mean absolute error 0.86 points over six runs (0.62 over arms), against 8.00 for no change and 11.41 for the
  model's own confidence.
- **M3 on the 7B:** matching takes C from 20.63% to 6.59%, against the base's 5.71%, and removes 94% of the rise. R2 rose by 1.1
  points, below the 2.0 needed, so it is not eligible.

**The same numbers for the models that failed the gate.** These are descriptive and carry no verdict.

| model | C minus R0, points | modalities above zero | by seed | CT error (no change / own confidence) | rise removed by matching |
|---|---|---|---|---|---|
| InternVL3.5-2B | +5.17 [+4.11, +6.26] | 7 | +6.6 / +3.2 / +5.7 | 1.35 (2.32 / 6.33) | 74% |
| Qwen3-VL-2B | +7.13 [+5.58, +8.71] | 7 | +10.0 / +5.6 / +5.8 | 0.79 (6.78 / 12.35) | 87% |

**Every arm** (seed means; R0 is one run):

| model | arm | cw@0.8, % | accuracy, % | mean confidence | AUROC | minus R0, points [95%] |
|---|---|---|---|---|---|---|
| InternVL3.5-2B | R0 | 6.94 | 85.4 | 0.907 | 0.847 | |
| | R2 | 7.02 | 83.1 | 0.889 | 0.850 | +0.08 [−0.71, +0.84] |
| | C | 12.11 | 83.3 | 0.956 | 0.816 | +5.17 [+4.11, +6.26] |
| | LSA | 5.39 | 83.3 | 0.870 | 0.850 | −1.55 [−2.31, −0.84] |
| Qwen3-VL-2B | R0 | 16.65 | 72.6 | 0.913 | 0.795 | |
| | R2 | 11.24 | 73.2 | 0.854 | 0.787 | −5.41 [−6.94, −3.95] |
| | C | 23.78 | 72.9 | 0.968 | 0.762 | +7.13 [+5.58, +8.71] |
| | LSA | 8.84 | 73.1 | 0.817 | 0.782 | −7.81 [−9.41, −6.26] |
| Qwen2.5-VL-7B | R0 | 5.71 | 65.4 | 0.741 | 0.780 | |
| | R2 | 6.80 | 64.7 | 0.751 | 0.768 | +1.09 [+0.03, +2.12] |
| | C | 20.63 | 64.5 | 0.884 | 0.769 | +14.91 [+13.14, +16.68] |

**Checked after the verdict, not registered.** A separate script recounted every rate, contrast and gate value from the per-item
files, and recomputed coverage transfer and matching without cross-fitting. The rates and the in-sample coverage-transfer values
match exactly. In-sample and cross-fitted matching differ by at most 0.7 points. The correctness flag agrees with the
constrained answer on every item of every run.

**Reading.**
- At 7B the shift, its prediction and the label-free fix all hold on images unexposed to the training splits and to the battery.
- On both 2B models the rate rises in every seed and every modality, but the set could not test them as registered. The gate was
  fixed before any run and is not changed here.
- Accuracy under C changes by −0.8 points on the 7B, +0.3 on Qwen3-VL and −2.0 on InternVL. On InternVL the lost accuracy may
  account for part of the 5.2-point rise.
- Why the 2B bases are so sure on this set was not tested. Their pretraining may include these public sources, which stays open.

**What the paper may say:** on the unexposed set, a registered test at 7B passed all three rules (+14.9 points [13.1, 16.7],
seven of seven modalities; prediction error 0.86 points; 94% of the rise removed). InternVL3.5-2B and Qwen3-VL-2B failed the
registered gate because their base was already too confident. Their rates rose by 5.2 and 7.1 points, reported as description only.
