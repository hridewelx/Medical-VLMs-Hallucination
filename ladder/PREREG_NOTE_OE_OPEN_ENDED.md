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

---

## Results, 23 December 2026

All seven runs finished (1,884 answers each, content hash as registered) before any result was read. The items, scoring and
analysis code are unchanged since the registration commit. Numbers are in `ladder/outputs/oe/summary/`.

**The hand check (section 4) is not done yet.** Until it is, both passes below rest on the automatic scoring alone. If
agreement is below 90%, every result here is described as unreliable.

| set | gate: at risk / empty | OE1: C minus R0, seeds 0, 1, 2 (limit 5.0) | OE2: CT error (limit 2.0) | own confidence / no change |
|---|---|---|---|---|
| `slake` | pass: 44.6% / 0.0% | **pass:** +14.6, +13.7, +15.4 | **pass:** 1.80 | 9.80 / 8.73 |
| `vqarad` | pass: 63.3% / 0.2% | **pass:** +10.5, +10.5, +18.6 | **pass:** 1.71 | 9.34 / 6.99 |

**Descriptive (section 6), no pass rule.** Percent of all items unless stated; C and R2 are means of three seeds.

| | `slake` R0 | C | R2 | `vqarad` R0 | C | R2 |
|---|---|---|---|---|---|---|
| wrong with confidence at least 0.8 | 4.5 | 19.1 | 6.8 | 4.6 | 17.8 | 5.3 |
| 95% interval of the rise |  | 12.6 to 16.5 | 1.0 to 3.6 |  | 11.1 to 15.2 | -0.7 to 2.1 |
| accuracy, strict | 50.9 | 49.4 | 54.7 | 32.1 | 26.9 | 31.6 |
| answers with confidence at least 0.8 | 36.3 | 61.0 | 42.7 | 15.5 | 35.8 | 17.1 |
| of those, share wrong | 12.5 | 31.3 | 15.9 | 29.6 | 49.1 | 31.0 |
| AUROC | 84.5 | 78.9 | 84.1 | 79.7 | 79.2 | 80.6 |
| rate at the base's coverage | 4.5 | 8.7 | 4.6 | 4.6 | 6.1 | 4.6 |
| rise, lenient scoring |  | +12.3 | +1.9 |  | +12.7 | +1.7 |
| rise, sequence probability |  | +9.4 | +1.6 |  | +9.3 | +1.3 |

**What limits the two passes.**
- **CT passes with little room, and leans one way.** It predicts too low in all six C runs, by 1.1 to 5.3 points. The largest
  miss is C seed 2 on `vqarad` (17.9 against 23.2). R2 seed 2 on `slake` misses the other way (6.7 against 3.6).
- **On `slake` the rise is not only a shift in confidence.** At the base's coverage C still makes 8.7% confident errors
  against 4.5%, so coverage matching removes 72% of the rise there and 89% on `vqarad`. AUROC falls by 5.6 points on `slake`.
- **Accuracy is not constant on `vqarad`.** C loses 5.1 points, so "the same errors" does not describe that set exactly.
- **R2's rise is small:** +2.3 points on `slake`, and +0.7 on `vqarad` with an interval that includes zero.

**Check of the computation.** Separate code that reads the raw answers gives the same rise in every run. One run differed by a
single item: an answer of "with" has no word to score, and the registered code gives such answers zero confidence.

**Reading (section 7), subject to the hand check.** The shift also holds for short open-ended answers on both sets, and
coverage transfer extends to them. Long free text is still untested.

## Hand check, 23 December 2026

**It passes: the author's marks agree with the strict score on 98 of 100 answers (limit 90).** The two passes above therefore
stand as read. Marks by item id are in `ladder/outputs/oe/summary/handcheck_marks.csv`.

- **Two marks were corrected after the first comparison with the score.** The author has no clinical training and had marked
  "Transverse" for "axial" as different (H008, H038). They are two names for one plane. The check passes with or without the
  correction.
- **The two that remain** are "Left" for "left side" (H061) and "Right" for "right side" (H064), which the author left as marked.
- **Scored wrong: 52 of 52 agree.** No answer counted as an error was judged to mean the same as its reference.
- **Second pass, not registered.** An AI assistant judged all 100 rows before the key was opened and differed from the author's
  original marks on those four rows only. It also wrote the scoring rules, so this is not independent evidence.
- **Borderline rows.** Seven answers scored wrong are broader than the reference or close to it: H028, H046, H050, H073, H075,
  H077 and H094, for example "Kidney" for "Left Kidney". If all seven counted as the same, agreement would be 91.
- **Scope.** This checks the scoring against the reference answers. It does not check that the references are clinically right.

## Scoring review, 23 December 2026 (exploratory, not registered)

**Why.** After the hand check, a search for an example found confident "errors" that are right answers the strict rule missed,
for example "Male" for "man". The 100-row sample had caught none.

**What.** An AI assistant read every distinct confident error of all seven runs (633 combinations of question, reference and
answer), shuffled and without the model's name, and tagged each as right, debatable (broader, partial or arguable) or wrong. No
clinician checked the tags. The registered scoring and results above are unchanged. Script: `analysis_code/oe_scoring_review.py`.

| set | errors counted | R0 | C, mean | rise, mean (95% interval) | smallest seed |
|---|---|---|---|---|---|
| `slake` | as registered | 4.5 | 19.1 | 14.6 (12.6 to 16.5) | 13.7 |
| | right answers removed | 4.5 | 18.9 | 14.3 (12.4 to 16.3) | 13.4 |
| | debatable ones removed too | 2.3 | 12.2 | 9.9 (8.4 to 11.5) | 9.6 |
| `vqarad` | as registered | 4.6 | 17.8 | 13.2 (11.1 to 15.2) | 10.5 |
| | right answers removed | 1.5 | 13.6 | 12.1 (10.2 to 14.0) | 8.9 |
| | debatable ones removed too | 1.0 | 9.5 | 8.5 (7.0 to 10.0) | 6.3 |

- **OE1 holds under every reading:** each seed stays above 5 points on both sets.
- **The strict rule is harsh on `vqarad`.** Two thirds of the base's 40 confident errors there are right answers, and 17 to 31% of C's.
  The registered levels overstate the true rates, most of all for the base.
- **OE2 was not re-read this way.** It needs the base's errors at every confidence, and only confident errors were reviewed.
