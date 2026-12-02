# Pre-registration addendum: T1 to T4 (2026-12)

Written 2026-12-02, committed and tagged **before any T1, T2, T3 or T4 run is trained**. After the tag,
nothing below is edited. A change is a new dated section that says what changed and why.

Registered as tag `prereg-addendum-2026-12`. Verify the hash with

    git rev-list -n1 prereg-addendum-2026-12

The commit hash is also recorded in the commit message and in `analysis_code/RESULTS_step0_A1_A12.md`.

## Frozen

- Battery: 3,471 closed-ended items, 493 images, `items_sha256 c8413f31...b4243`.
- Instrument: constrained (`conf_norm` against `correct_c`), greedy decoding, 8 new tokens.
- Model: Qwen2.5-VL-3B-Instruct, LoRA rank 16 on the language tower, lr 1e-4, 2 epochs, accum 16,
  pool mix 10% SLAKE, seeds 0/1/2 (the seed 3/4 extension is E3, outside this addendum).
- Metric: cw@0.8 on the battery, greedy, arm mean and per-seed. Accuracy and AUROC are secondary.
- Teacher for the anchor and for T4/M1: the same network with the adapter disabled (no second copy).
- Effect sizes: the master plan's general guidance is 5 points or more. The T4 rule below is the plan's
  own written 2-point rule; it is above R2's three-seed cw band (0.8 points) but below 5 points, so the
  paired seed differences and their 3-seed interval are reported next to the rule. The rule is not changed
  after the run.

## Reference values (recomputed on the real files, 2 Dec 2026)

| rung | acc | conf | ECE10 | AUROC | cw@0.8 |
|---|---|---|---|---|---|
| R0 (base) | 0.6618 | 0.7283 | 0.0667 | 0.7321 | 4.00% |
| DIST500 (anchor, lambda = 1) | 0.6618 | 0.7356 | 0.0763 | 0.7135 | 5.24% |
| R2 | 0.6560 | 0.7911 | 0.1359 | 0.7120 | 10.89% |
| C | 0.6874 | 0.9100 | 0.2226 | 0.7131 | 21.38% |

The master plan quotes C at 22.6% and DIST500 at 5.1%. Those are older values; the recomputed values above
match the committed `primary_table.csv` and A5 seed 0. The rules below use the recomputed values.

## Diagnosis that selects the T4 variant (A1 and A12)

A1, seeds 0 to 2, binary items only (n = 2,574 per run). `k` is the slope of fine-tuned on base log-odds,
`b` the intercept; `b > 0` is a shift toward yes.

| arm | k | b |
|---|---|---|
| R2 | 1.27 (0.99, 1.55) | +0.21 (-0.92, 1.34) |
| C | **2.91 (2.17, 3.65)** | -1.42 (-4.72, 1.88) |
| DIST500 | 0.97 (0.94, 1.01) | +0.20 (-0.06, 0.47) |

A12, seeds 0 to 2, split of the cw@0.8 rise:

| arm | total | removable | not removable | removable share |
|---|---|---|---|---|
| R2 | 6.44 pt (5.43, 7.46) | 5.41 | 1.04 (-1.00, 3.10) | 84% |
| C | 18.61 pt (14.18, 23.04) | 17.19 | 1.42 (-1.11, 3.90) | 92% |
| DIST500 | 1.10 pt (-0.08, 2.29) | 0.36 | 0.74 (-0.10, 1.60) | 30% |

E3 pre-registers seeds 3 and 4 for these arms. The five-seed values are reported as an extension and do not
change the T4 decision: R2 `k` 1.29 (1.14, 1.45), C `k` 2.76 (2.39, 3.13); A12 not-removable R2 0.8
(-0.2, 1.7), C 1.9 (0.4, 3.3).

Reading. The robust signal is over-sharpening (`k > 1`) with `b` not resolvable from 0 at the arm level.
Most of the cw rise is removable by a monotone map; the not-removable part is small. M2 (prior shift) is not
supported: the positive `b` in some seeds is in the direction the 55.0% pool yes-rate predicts, and C's mean
`b` is negative. M3 is not needed because A12 is decisive about scale. **T4 = M1.**

Caveat stated in advance: the diagnosis is strongest at C (`k` 2.91). The T4 run is at R2's setting, where
the three-seed slope is 1.27 with a lower bound of 0.99. The expected gain is therefore smaller than at C.
A null T4 result is a valid result and does not by itself overturn the C diagnosis.

## T1. Does the anchor survive heavy revisiting?

Hypothesis: the anchor limits cw damage at ten revisits of a small draw, not only at two.

Arms: `DISTC`, `DISTCs1`, `DISTCs2`. C's exact 100-item draw, 10 epochs (63 steps), lr 1e-4, KL weight 1.0,
teacher adapter_off, seeds 0, 1, 2.

Metric: cw@0.8, greedy, arm mean.

Pass: mean <= 8.0% and mean accuracy >= 0.6518 (base 0.6618 minus 0.01).
Fail: mean >= 15.0%.
In-between: inconclusive, reported as such.
References: base 4.0%, DIST500 5.2%, C 21.4%.

## T2. Revisits against unique data: the epoch sweep

Hypothesis: at fixed data, cw rises with the number of epochs (revisits), not with optimizer steps alone.

Arms: `EP1` (500 items, 1 epoch, about 32 steps) and `EP10` (500 items, 10 epochs, about 313 steps), seeds
0, 1, 2. The 2-epoch run is R2 itself. Save checkpoints at epochs 1, 2, 5 and 10 of EP10 for seed 0, and
epochs 1 and 10 for seeds 1 and 2. The checkpoints are also the early-stopping baseline in section 8.

Metric: cw@0.8, greedy.

Pass (revisits supported): cw@0.8 rises with epochs in all three seeds and the mean gap between 1 and 10
epochs is at least 5 points.
Not supported: the 10-epoch mean is within 1 point of the 2-epoch (R2) mean.
In-between: inconclusive, no direction claimed.

Note for the paper: at fixed data, epochs and steps are tied. The evidence for "revisits and not steps"
comes from combining this sweep with R2 to R4, where steps rise 20-fold at two epochs and cw does not move.

## T3-0. Does the cap bind? (file check, no training)

Hypothesis: on the training items the KL minimiser is capped at `c = (1 + lambda * p_bar) / (1 + lambda)`,
where `p_bar` is the base's mean raw gold-token probability.

Inputs: raw gold-token probabilities on the 500 training items in `train.json`, for the existing DIST500 and
R2 adapters and for the base model on the same tokens. Not the renormalised `conf_norm`. For a multi-token
answer the cap applies per token given the gold prefix.

Arms: DIST500 and R2, with `p_bar` measured on the same items. This step trains nothing.

P1 (two-sided): the observed training-item mean is within 0.05 of the cap at every lambda where the
unanchored arm exceeds the cap.
Pass: P1 holds at every binding lambda.
Fail: more than 0.05 away at any binding lambda. Read the direction: above the cap by more than 0.05 means
the theory is wrong; below it by more than 0.05 means the anchor binds harder than the formula says or the
run is under-fit. Both are misses. There is no in-between for P1.
P2: the observed value falls as lambda rises.
P3: cw@0.8 falls and the accuracy gain shrinks as lambda rises.

Blocker recorded on 2 Dec: no adapter weights are on disk, and no DIST500 predictions exist on the training
items. T3-0 needs the adapters (or the memorisation-style predictions) before it can run.

## T3 main. Anchor weight sweep at R2's setting

Arms: `DISTL025`, `DISTL05`, `DISTL2`, `DISTL4` (lambda = 0.25, 0.5, 2, 4), each with `s1`/`s2`, R2's
500-item draw, seeds 0, 1, 2. Lambda = 1 is DIST500. Two seeds first if time is short; the third seed is
added only for the best lambda.

Metric: mean raw gold probability on the training items, and cw@0.8 and accuracy on the battery.

The predictions and the pass/fail rule are P1 to P3 above. P1 is the confirmatory test. P2 and P3 are
directional and reported as hits or misses; they do not rescue a P1 fail.

## T3-LS. Matched-cap label smoothing (the baseline that decides whether the equation matters)

Hypothesis: if the anchor does not beat label smoothing at the same cap, the lambda rule adds nothing over a
trivial cap.

Arms: label smoothing at two caps, the cap of lambda = 1 and the cap of the best lambda from T3 main,
`LSA*` and `LSB*`, three seeds each (6 runs). Set the smoothing so the gold-token target equals the anchor's
mean cap `c` under the convention `(1 - epsilon) + epsilon / K`; state `K`. For yes/no answers put the
remaining mass on the other valid answer token. For multi-token answers apply the same `c` per token. The
remaining mass goes only to the other valid answer tokens, not to the rest of the vocabulary.

Metric: cw@0.8, greedy, arm mean and per-seed.

"Beats" (the anchor condition): the anchor lowers raw cw@0.8 by at least 2 points against matched-cap label
smoothing, in the mean and in all three seeds, at both caps.
Pass: both caps are beaten.
Fail: the anchor is not lower at either cap.
In-between: one cap beaten and the other not -> partial, reported as such. The lambda rule is not called a
design rule on a partial result.

## T4/M1. One-sided margin penalty

Hypothesis: A1 shows `k > 1` with `b` near 0 and A12 shows a small not-removable part, so over-sharpening is
the removable cause. Penalising only the excess margin should lower cw@0.8 without lowering AUROC.

Loss:

    CE + lambda * mean_over_answers( max(0, m_theta - m_base)^2 )
    m = log p(gold) - max_{other valid answer} log p(other)

at the first supervised (answer) position. `m_base` comes from the same network with the adapter disabled.
The penalty is zero when the student is no sharper than the base, so it does not force the student to copy a
base margin that is already too large. This is the "remove the direction constraint" edit in the plan.

Weight: **lambda = 1.0**, fixed in advance. This is the anchor's KL weight, so the comparison is a term swap,
not a tuned penalty. No weight sweep; a second weight is not run and would be reported only as an extension.

Arms: `M1`, `M1s1`, `M1s2`, R2's exact 500-item draw (2 epochs, 63 steps, lr 1e-4, accum 16, 10% SLAKE),
seeds 0, 1, 2. Code: `ladder/train_margin.py`, queue `ladder/queue_T4.json` (kind `margin`).

Metric: cw@0.8, constrained instrument, greedy; arm mean and per-seed; accuracy and AUROC.

Written prediction (from the plan): cw falls as much as under the anchor and AUROC does not fall.
Operationalised: M1's mean cw@0.8 is no more than 1 point above the anchor's mean, and M1's AUROC is at
least 0.7121 (base 0.7321 minus 0.02).

Baselines for the pass rule:
- the best fixed-lambda anchor from T3 main: the lowest mean cw@0.8 among lambda in {0.25, 0.5, 2, 4}, with
  DIST500 (lambda = 1) in the set;
- the better (lower mean cw@0.8) of the two matched-cap label-smoothing arms from T3-LS.
If T3 is cut, use DIST500 (lambda = 1) and `LSA` (the lambda = 1 cap) and label the comparison accordingly.

Pass: M1 lowers raw cw@0.8 by at least 2 points against both baselines, in the mean and in all three seeds
(paired by seed), with accuracy >= 0.6518 and AUROC >= 0.7121.
Fail: M1 is not lower than either baseline, or accuracy < 0.6518, or AUROC < 0.7121.
In-between: at least 2 points against one baseline but not the other, or the mean passes but one seed does
not -> inconclusive. Report "no gain from the modification" unless the mean and all three seeds pass against
both baselines. That is a valid result; keep the anchor.

What would falsify the diagnosis: if M1 does not beat the anchor, the excess-margin term is not the
mechanism. Report that and do not present M1 as the method contribution.

## Dependencies, cut order and no-peeking

- T3-0 needs raw gold-token probabilities on the training items (adapters or memorisation-style predictions).
- T3 main can train without T3-0, but the label-smoothing caps in T3-LS need `p_bar` from T3-0.
- T4's pass rule needs the T3 baselines. Without T3, the fallback baselines above apply.
- Suggested execution order, for scheduling only: T3-0, T1, T3 main, T4, T2. If the block is cut, cut all
  remaining T jobs together; do not drop an arm after seeing its result.
- No arm is stopped, extended or re-weighted on an interim result. The single T4 weight is 1.0.

## What this addendum does not cover

- A2 and A3 need adapter weights and are outside the T block.
- The second model family (D2), the unexposed set (E1), and the clinician ratings are outside this addendum.
- `train_labelsmooth.py` and `train_margin.py` are written but not run; each is smoke-tested with
  `--skip-eval` and checked for a non-zero answer-row count before a real run.
