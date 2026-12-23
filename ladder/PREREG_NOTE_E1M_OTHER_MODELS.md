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
