# Pre-registration note, 2026-12-03: M1 margin level, normalisation, weight and comparators

Status: a new dated note. It does not edit `ladder/PREREG_ADDENDUM_2026-12.md` (tag `prereg-addendum-2026-12`, commit `045d5a1`), which stays as frozen. It was written before any M1 training run or evaluation exists. `ladder/train_margin.py` and the package `ladder/m1/` are committed with this note, and every run records a `script_sha256` that covers `train_margin.py` and every file in `ladder/m1/`.

## 1. What this note changes

The addendum defines the M1 margin at token level and leaves the loss normalisation, the weight and the comparator rule open. This note fixes four implementation definitions and one selection rule. Nothing else moves.

## 2. What this note does not change

The pass thresholds and pass rule in the addendum; the endpoint (raw cw@0.8 on the frozen 3,471-item battery); the battery hash; seeds 0, 1, 2; the 500-item R2 draw and its 63 optimizer steps; the LoRA and optimiser settings; the other T arms; prediction P1.

## 3. Definitions

**3.1 Margin, class level.** The addendum writes m = log p(gold) - max_other log p(other). Here "answer" means a label class, the set of token ids that `Runner._label_ids` (`e0_medvlm/e0/model.py`) returns for the label. With z the raw logits at the answer position and C(y) the class of label y:

    m = log sum_{i in C(gold)} exp z_i  -  max_{y' != gold} log sum_{i in C(y')} exp z_i

For yes/no there is one competing class. For MC letters the maximum runs over the other letters. Reason: the endpoint's confidence is `conf_norm = mass[pc] / sum(mass)` with `mass[label] = sum of probability over C(label)`, so m is the log-odds of the quantity the endpoint reads. An id-level margin is read by nothing in the evaluation, and it changes with casing alone (a student that learns to write "yes" where the base writes "Yes" would be penalised for it). This reading of "gold" and "other valid answer" was chosen from how the endpoint is defined. No M1 result exists, so no result informed it. The log-softmax normaliser cancels in the difference, so raw and renormalised log-probabilities give the same m.

**3.2 Answer rows.** Position: the first supervised token, which is the position the evaluation reads (step-0 logits). A sequence is an answer row only if its supervised span is exactly [answer token, `<|im_end|>`] and the answer token belongs to a class. All other sequences, including open-ended answers, receive cross-entropy only. The run records how many rows were counted, skipped, and why. The run exits if no row was counted, or if a single-token answer whose text is a label (yes, no, a letter) matched no class.

**3.3 Normalisation.** The penalty is divided by the number of supervised tokens in the micro-batch, the denominator of the HF cross-entropy and of the anchor's KL (`F.kl_div(..., reduction="batchmean")` on the supervised-token tensor in `train_distill.py`):

    loss = CE + weight * ( sum_over_answer_rows max(0, m_theta - m_base)^2 ) / n_supervised_tokens

so a weight of 1 means the same per-token weight for the anchor and for M1.

**3.4 Teacher.** The same network with the adapter disabled, recomputed at every step, as in the anchor arm. The pass runs in training mode unless dropout is found in the base path (none is expected for Qwen2.5-VL; LoRA dropout is bypassed when the adapter is disabled). If any is found the pass runs in eval mode and the run records it.

**3.5 Weight.** lambda = 0.10, one value, no sweep. Rule: the token-normalised M1 weight whose mean equilibrium gold-class share over the 232 PathVQA closed training items equals the anchor's mean equilibrium share at lambda = 1, both computed from the base model's per-item class masses (gold class, other class) at the answer position. The computed value was 0.1002 and is rounded to 0.10 before any M1 run. The reason not to use 1: for one item with a two-class base share of 0.55, M1 at lambda = 1 settles at share 0.599 where the anchor settles at 0.775; for a base share of 0.25 it settles at 0.319 where the anchor reaches 0.625, so at lambda = 1 M1 could not correct items the base gets wrong.

## 4. Comparators and seeds

- Best fixed-lambda anchor: the anchor arm at R2's setting (lambda in {0.25, 0.5, 1, 2, 4}) with the lowest three-seed mean raw cw@0.8 among those whose mean accuracy is at least R0's minus 0.01 (the floor M1 must also meet). Ties go to the smaller lambda.
- Matched-cap label-smoothing arm: the same rule applied to the two caps.
- The pass rule uses seeds 0 to 2 only, paired by seed. Seeds 3 and 4, if run, are reported as supplementary and do not enter the rule. This is fixed before any M1 result exists.
- The selection uses the same battery and seeds as the comparison, so the comparators are chosen optimistically. This is conservative for M1 and is stated in the paper.

## 5. Information available when this note was written

The T3-0 measurement on the 232 training items (base, R2RT and DIST500 aggregates, training-item quantities only), the A1 and A12 results, and the anchor's battery results. No M1 battery result exists. The lambda in 3.5 used the base masses from T3-0 and nothing from any M1 run.
