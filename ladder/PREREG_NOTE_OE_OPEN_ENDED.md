# OE: does the confidence shift hold for open-ended answers?

Registered 22 December 2026, before any model has answered an open-ended evaluation item. The items, scoring rules, code
and tests are committed with this note. Everything here was designed from the questions and reference answers only.
Results go in dated sections at the end; no text above them is edited afterwards.

## 1. Why

- Every test in the paper is closed-ended (3,471 yes/no and multiple-choice items). The paper names this as a limit: a
  confident closed-ended error is "a proxy for open-ended hallucination".
- The training pool is 47% open-ended answers, so training and testing do not match in format.
- The test was requested by the supervisor.

## 2. Items (fixed; ids and content hash in `ladder/oe/item_ids.json`)

| set | items | images | rule |
|---|---|---|---|
| `slake` | 1,014 | 180 | every English, OPEN, image-based (`base_type` "vqa") SLAKE question on the battery's 180 SLAKE images |
| `vqarad` | 870 | 265 | every VQA-RAD question (both public splits) whose reference is not yes/no, has at most 3 words and is not "not sure" or "maybe" |

- Content hash: `f227c3e5917970d8732c052e686b4163f6717962f39349e6f5142e3723d9d22b`.
- **No leakage.** No SLAKE image is in the training pool. VQA-RAD images in the pool, or within dHash distance 4 of a pool
  image, are removed (one image), and so are repeated questions on the same image.
- **Left out by design:** SLAKE's 190 knowledge-graph questions (they do not need the image and have long free-text
  answers), and VQA-RAD references longer than 3 words (rules cannot score them reliably).
- **Other datasets checked and not used:**
  - PathVQA: questions generated from captions, many only "what is present?", with the same templates in training;
  - MedHEval open-ended: needs MIMIC-CXR images, which we do not hold;
  - MedVH text tasks: report writing and justification, not short answers;
  - OmniMedVQA: multiple choice only.
- **Known overlap.** 67% of the SLAKE questions use wording that also occurs in the training pool, on other images.

## 3. Models and instrument

- **Runs (Qwen2.5-VL-3B):** R0; the control C (`CRT`, `C1RT`, `C2RT`) and R2 (`R2RT`, `R2s1RT`, `R2s2RT`), seeds 0 to 2.
  These are the retrained adapters already used for the unexposed set. Nothing is trained.
- **Answer.** Greedy decoding, at most 32 new tokens, with the prompt used in training ("Answer with a single word or short
  phrase.").
- **Confidence (primary).** Ten more answers are sampled at temperature 1, with a seed fixed per item. Confidence is the
  share that match the greedy answer under section 4's rules, so at least 8 of 10 is confident at tau = 0.8. This measures
  certainty about the meaning. The probability of the exact text would also measure habits of wording, which fine-tuning
  changes. Ties are ranked by the answer's sequence probability, which can never move an answer across the threshold.

## 4. Scoring (fixed; `oe_lib.py`)

- The model's answer and the reference go through the same function: lower case, listed synonyms and spellings, word order
  and articles ignored, and words already in the question dropped, unless it offers alternatives with "or".
- When an answer names both sides, each side stays tied to its level, so "left, lower right" is not "right, lower left".
- **Strict (primary):** the two sets of content words are equal.
- **Lenient (secondary):** one contains the other, and the answer adds at most 3 words.
- **Hand check.** 100 answers (per set, 25 from R0 and 25 from C seed 0, about half scored right) go to an author without the
  model name or the automatic score. The author marks whether the answer means the same as the reference. If agreement with
  the strict score is below 90%, every OE result is described as unreliable.

## 5. Registered tests

Both are read on each set separately, at tau = 0.8, with errors counted over all items as elsewhere in the paper.

- **Gate.** On R0, at least 10% of all items are wrong and below the threshold (room for a rise), and at most 5% of answers
  are empty. If a set fails, its tests are "not testable", which is neither a pass nor a fail.
- **OE1 (the shift).** C minus R0 is at least 5.0 points in 3 of 3 seeds. This is the rule used for every replication.
- **OE2 (coverage transfer).** The cross-fitted CT prediction, computed by `ct_coverage_transfer.ct_run`, has a mean absolute
  error of at most 2.0 points over the six fine-tuned runs. That error is also below both computable baselines: no change,
  and the model's own confidence.

## 6. Descriptive, with no pass rule

- R2's rise, and image-clustered bootstrap intervals for both rises.
- Per run: accuracy (strict and lenient), mean confidence, coverage, AUROC, the rate at the base's coverage, the share of
  answers unchanged from the base, and the rate with lenient scoring and with sequence probability as the confidence.

## 7. What each outcome means for the paper

| outcome | the paper says |
|---|---|
| OE1 passes on both sets | the shift also holds for short open-ended answers; the "proxy" limit is narrowed to long text |
| OE1 passes on one set | it holds on that set only, and both results are given |
| OE1 fails on a testable set | the shift is not shown for open-ended answers there, and the claim stays closed-ended |
| OE2 passes / fails | coverage transfer extends to open-ended answers / its scope is stated as closed-ended |

Every outcome is reported. These are short answers scored by rule, not long reports, and the clinician severity rating is
still needed.

## 8. Rules

- No model answers any item before this note, the item list and the code are committed and pushed.
- Items, scoring rules, sampling, runs and thresholds are fixed here. The scoring rules are not changed after answers exist.
  If the hand check shows a fault, it is reported, and any corrected scoring is a separate, labelled exploratory analysis.
- No result is read until all seven runs finish. An interrupted run resumes from its saved answers.

## 9. Commands and cost

From `ladder/`: `py run_oe.py` (GPU; seven runs of 1,884 items, an estimated 2 to 4 hours in all). From the repository root:
`py analysis_code/oe_analysis.py score`, then `sheet` and, after marking, `agree`. Tests: `ladder/tests/test_oe.py`,
`analysis_code/tests/test_oe_analysis.py`.
