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

## 6. Erratum, 2026-12-03, recorded after seed 0 and before seeds 1 to 2

Status: this note is not edited in place. The original text above stands as written; the corrections below supersede it.
The frozen addendum is untouched at tag `prereg-addendum-2026-12` (commit `045d5a1`). No code, config or queue changed,
so seed 0's `script_sha256 08072a9cfdff3f66` still pins it.

1. **Line 7 is false about the addendum.** The addendum fixes the normalisation at `mean_over_answers` (line 162), the
weight at **lambda = 1.0** (lines 169 to 170 and 204), and the comparator at the lowest mean cw@0.8 among lambda in
{0.25, 0.5, 2, 4} with DIST500 (lambda = 1) in the set (lines 182 to 183). This note changes all three, so they were
not open.

2. **Line 29 misattributes the teacher's mode.** The addendum specifies only that `m_base` comes from the same network
with the adapter disabled (lines 165 to 166); it names no mode. The run records `teacher_in_eval_mode: false` and
`base_dropout_found: []`, i.e. the teacher pass ran in training mode. Numerically identical here because the base path
contains no dropout.

3. **Sections 3.5 and 5, population.** The penalised set is 506 rows over the two epochs, 253 per epoch, not the 232
PathVQA closed items quoted above; about 21 rows per epoch are non-PathVQA binary items from the draw. The penalty
denominator is not recorded in `train.json`. It is bounded: `pilot/src/common.py:87-90` supervises exactly
`answer + <|im_end|>` per sequence, so all 1,000 sequences contribute at least 2 supervised tokens and `n_sup >= 2,000`
over the two epochs. The registered formula weights each answer row at `1/506`; the run weights it at `0.1/n_sup`, so
its per-row coefficient is `n_sup/50.6 >= 39.5x` smaller — roughly 45 to 50 times once multi-token answers are counted.
`0.1002` therefore cannot be re-derived from the 232-item numbers quoted here. `n_sup` is not added to the `margin`
block: that would change `report.py` and hence the pin. The exact value is replayable offline from the pinned draw
(`pool_sha256`, seed), and the same number applies to seeds 1 and 2, since the draw and code are identical.

4. **Section 4, comparator selection.** The `0.6518` accuracy floor that the addendum applies to M1's own pass (lines
188 to 189) is moved into the comparator's selection (lines 182 to 183), where the addendum states no floor. This can
only raise the selected comparator's cw@0.8.

## 7. Decision, 2026-12-03: T3 main is cut; the addendum's fallback baselines apply

T3 main is cut by the user. Per addendum line 185, baseline (a) is DIST500 (lambda = 1) and baseline (b) is `LSA` at
the lambda = 1 cap. `LSB` is not run, so (b) is the fallback LSA alone and is labelled that way wherever it is cited.

Rationale: seed 0 of the 0.10 arm already misses (a) by 1.4981 pp against the 2.0 pp bar, so that arm cannot pass
whatever (b) turns out to be; the T3 sweep is 15 jobs and 40 to 54 h per PENDING_ARMS.md, against roughly 31 min for
LSA seed 0; and the only live question is whether full conformance has a reachable bar, which needs (b) alone.

Cap: the queue cap is 0.7755. RESULTS_step0_A1_A12.md:121 gives `p_bar = 0.551` from the R2 training half and calls
the resulting cap 0.776, saying not to treat it as final until T3-0 runs. The exact 0.551002 is not recorded anywhere.
The cap is provisional and is cited as the queue cap, not as a derived exact value.

Scope: this is closed-form LSA, not the registered LSA. The 500 rung contains no MC letter records (answer_rows_by_label
is yes/no only), so only yes/no rows are smoothed and the addendum's per-token multi-token clause is unimplemented.
The smoothing's valid-token sets are a strict subset of evaluation's (' YES' = 14080 and ' NO' = 5664 missing); every
missing id is a variant of its own class, so class-level mass is unchanged, and `label_smoothing.answer_rows == 506`
is the tripwire for any row it actually costs. The LSA run's own block records cap, answer_rows, tokenizer and
script_sha256 in `LSA/train.json`.

## 8. LSA run, 2026-12-03 (recorded 2026-12-04): fallback (b) measured, conformance foreclosed

The LSA run completed: training wrote at 23:31 and the greedy eval at 23:47, battery 3471/3471, `partial: false`.
An earlier attempt that evening died during model load (the terminal shows KeyboardInterrupt and then a missing
adapter and train.json); the completed run followed it. Nothing was lost to the power cut.

Train (`LSA/train.json`): 500 examples, 2 epochs, composition {PathVQA 449, SLAKE 50, VQA-RAD 1}, `pool_sha256`
identical to M1's, `label_smoothing` = cap 0.7755, `answer_rows` 512, `script_sha256` 4353da1463f8cde3.

The gate came back 512, not 506. The counters differ in one condition: `m1/margin.py:47` requires the supervised
span to be exactly [answer token, <|im_end|>], while `train_labelsmooth.py:100-110` only requires the first
supervised token to be in the valid set. The six extra rows are therefore multi-token answers whose first token is a
class token, which the registered instrument excludes; rows whose gold token is a variant missing from the smoothing
set (' YES' 14080, ' NO' 5664) pull the other way, so the net +6 understates the multi-token count. Six rows in
1,000 cannot move a 1.93% cw@0.8 by 2 pp, and the eval measures the trained adapter on all 3,471 items regardless.
The run is used as fallback (b) with this caveat; no re-run.

Constrained instrument, `LSA/eval/report_overall.csv`, row `token_prob_constrained` (n = 3,471): acc 0.687986,
mean conf 0.687174, cw@0.8 0.019303, AUROC 0.714954.

Against this, the 0.10 arm's 0.037453 is 1.815 pp worse. The conformance targets are min(0.052434, 0.019303) -
0.02 = -0.0007 for seed 0 and min(0.051090, LSA_mean) - 0.02 < 0 for the mean, since LSA_mean is at most the
seed-0 value. A negative target cannot be met, so full conformance is foreclosed and no further GPU work is
warranted. `LSB` cannot change this: (b) is the lower of the two arms, so an unrun LSB can only lower the target.

M1 closes as a declared-deviation pilot. It beats plain CE (R2RT) by 7.145 pp and DIST500 by 1.498 pp, but label
smoothing at the same cap beats it by 1.815 pp, and the pass rule's 2 pp bar against both baselines is not met.
Acc 0.669548 and AUROC 0.725835 clear their floors (0.6518, 0.7121); the per-seed comparison does not.
