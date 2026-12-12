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

## Results, 10 December 2026

Status: a new dated section. It reports what the runs gave under the rules above and changes none of them. Everything above this
heading is untouched.

How to read the numbers. Arm values are cw@0.8 in percent (confident-wrong: `conf_norm >= 0.8` and `correct_c == 0`) on the frozen
3,471-item battery, greedy decoding, taken from per-arm summaries of `eval/predictions.csv`; they were not recomputed when this
section was written. R2's per-seed values come from the committed `paired_table.csv` (0.1089, 0.1037, 0.1008). Per-seed values are
rounded to two decimals, so a mean of them can differ from the quoted mean in the last digit (DISTC: 4.93 against 4.94).
Intervals called "seed t-interval" were computed by arithmetic from those rounded per-seed values, paired by seed (draw seed equals
training seed), df = 2, t = 4.303. They are not a substitute for a table regenerated from the predictions. The committed
`paired_table.csv` holds only R1, C and R2 against R0 and has no T arm, so there is no committed paired interval to cite for the
comparisons below.

All arms use R2's budget (500-item draw, 2 epochs, 63 optimizer steps, lr 1e-4, accum 16, rank 16, 10% SLAKE, teacher adapter_off,
seeds 0/1/2) except T1 (10 epochs on C's 100-item draw) and T2 (1 and 10 epochs). LSA exists for five seeds; only seeds 0 to 2 are
used here, as the addendum specifies three.

| arm | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| base R0 | 4.00 | | | 4.00 |
| `DISTC` (T1) | 5.21 | 4.52 | 5.07 | 4.94 |
| `EP1` (T2) | 3.92 | 3.80 | 5.04 | 4.25 |
| `R2` | 10.89 | 10.37 | 10.08 | 10.45 |
| `EP10` (T2) | 25.24 | 22.79 | 23.08 | 23.70 |
| `DISTL025` | | | | 7.73 |
| `DISTL05` | | | | 6.10 |
| `DIST500` (lambda 1) | 5.24 | 5.50 | 4.58 | 5.11 |
| `DISTL2` | | | | 4.30 |
| `DISTL4` | 3.83 | 3.89 | 4.18 | 3.97 |
| `M1` (T4, as run) | 3.75 | 3.98 | 3.31 | 3.68 |
| `LSA` (cap 0.7755) | 1.93 | 2.48 | 2.30 | 2.24 |
| `LSB` (cap 0.6408) | 1.33 | 1.38 | 1.21 | 1.31 |

### T1: Pass

Rule: "Pass: mean <= 8.0% and mean accuracy >= 0.6518 (base 0.6618 minus 0.01)." "Fail: mean >= 15.0%."

DISTC mean cw@0.8 is 4.94% (5.21, 4.52, 5.07) against the 8.0% bar, and mean accuracy is 0.6665 against the 0.6518 floor. The
15.0% fail line is not approached. At the same draw and the same 63 steps, C reaches 22.62% (three-seed mean of C, C1, C2: 21.38,
21.81, 24.66), so the anchored arm sits about 17.7 points below it. The reference line above lists C at 21.4%; that is C's seed 0
value, and 22.62% is C's three-seed mean, which is the figure to compare with the DISTC mean.

Undecided: nothing under this rule.

### T2: Pass (revisits supported)

Rule: "Pass (revisits supported): cw@0.8 rises with epochs in all three seeds and the mean gap between 1 and 10 epochs is at least 5
points." "Not supported: the 10-epoch mean is within 1 point of the 2-epoch (R2) mean."

Per seed, EP1 -> R2 -> EP10: seed 0 3.92 -> 10.89 -> 25.24; seed 1 3.80 -> 10.37 -> 22.79; seed 2 5.04 -> 10.08 -> 23.08. It
rises in all three seeds. Means are 4.25 -> 10.45 -> 23.70. The 1-to-10 gap is 19.45 points (seed t-interval [15.26, 23.64])
against the 5-point bar, and EP10 is 13.26 points above R2, nowhere near the 1-point line.

The note in this addendum still applies and is not extended here: at fixed data, epochs and steps are tied, so this sweep shows cw
rising with more epochs at fixed data. The reading "revisits and not steps" rests on combining it with R2 to R4.

Checkpoints. The addendum asks for checkpoints of EP10 at epochs 1, 2, 5, 10 (seed 0) and 1, 10 (seeds 1, 2). EP10, EP10s1 and
EP10s2 were trained before the option existed and have none. The checkpoints come from the replicate runs EP10K, EP10Ks1 and
EP10Ks2: same config, new rung names, `--save-epochs 1,2,5,10` for seed 0 and `1,10` for seeds 1 and 2. cw@0.8 of the seed 0
checkpoints is 4.18 (epoch 1), 10.77 (2), 24.20 (5), 25.24 (10). At epoch 1, seeds 1 and 2 give 3.89 and 5.21. The EP10K runs are
replicates, not extra arms. For each seed, the committed `train.json` of the EP10 run and its EP10K run agree on first-epoch and
last-epoch loss (seed 0: 1.5049 / 0.0075; seed 1: 1.4889 / 0.0050; seed 2: 1.4638 / 0.0165), on 5,000 micro-steps and 313
optimizer steps, and on the first three draw ids. Final cw@0.8 is also the same (25.24% for seed 0); that comparison comes from
the per-arm summaries, not from `train.json`.

A checkpoint holds the weights after the optimizer steps completed by that epoch: floor(e * n / accum) = 31, 62 and 156 steps for
e = 1, 2, 5 (n = 500, accum = 16), with 4, 8 and 4 micro-batches still pending in the accumulation buffer. Epoch 10 is the final
adapter at 313 steps; it includes the closing partial step, so it is not floor(5000 / 16) = 312. The epoch-1 and epoch-2
checkpoints are therefore one partial step short of EP1 (32 steps) and R2 (63 steps). The cw gaps are +0.26 points at epoch 1
(4.18 against EP1 seed 0, 3.92) and -0.12 at epoch 2 (10.77 against R2 seed 0, 10.89). Both are smaller than the seed spread of
those arms (EP1: 3.80 to 5.04; R2: 10.08 to 10.89), and they have opposite signs. The step difference is documented; it was not
isolated as the cause of either gap.

Undecided: nothing under this rule.

### T3-0: Fail (P1 missed at lambda = 1); P2 undecided

Rule: "P1 (two-sided): the observed training-item mean is within 0.05 of the cap at every lambda where the unanchored arm exceeds
the cap." "Fail: more than 0.05 away at any binding lambda." "Both are misses. There is no in-between for P1."

Measurement (committed in `ladder/CLAIMS.md`, G1 section; transcript `ladder/outputs/t3_cap_check_lam1.txt`, run 2026-12-08, 232
binary training items from `memorization_R2`): base mean gold probability p_bar = 0.5510, so the lambda = 1 cap is 0.7755. The
unanchored adapter (R2RT) is at 0.9260, so the cap binds. The anchored adapter (DIST500anch) is at 0.7114, which is 0.0641 below
the cap and outside the 0.05 tolerance. That is a miss in the direction "the anchor binds harder than the formula says, or the run
is under-fit". One miss at a binding lambda is a Fail under the rule. `CLAIMS.md` calls the miss preliminary because the other
lambdas were not measured; those lambdas can add misses but cannot remove this one.

Deviations from the registered input: the check ran on 232 binary items, not the registered 500 training items (the 500-item check
was not run), and the anchored adapter has 0.073 of its mass outside the valid answer tokens, so the raw gold mass understates the
gold class mass on its wrong items (16 of 232).

Undecided: P1 at lambda 0.25, 0.5, 2 and 4 was not measured, because no per-lambda CSV of those adapters on the training items
exists. P2 ("the observed value falls as lambda rises") needs the same files and is undecided.

### T3 main: P3 hit on its cw half; P1 failed (T3-0); P2 and the accuracy half of P3 undecided

Rule: "P1 is the confirmatory test. P2 and P3 are directional and reported as hits or misses; they do not rescue a P1 fail." P3:
"cw@0.8 falls and the accuracy gain shrinks as lambda rises."

Mean cw@0.8 for lambda = 0.25, 0.5, 1, 2, 4 is 7.73, 6.10, 5.11, 4.30, 3.97, a monotone fall. That is a hit on the cw half of P3.
It does not rescue the P1 fail. The lowest mean is at lambda = 4, the largest value in the registered grid, so the sweep did not
find an interior minimum. By the pre-registered choice (lowest mean cw@0.8) the best lambda is 4; its cap, (1 + 4 * 0.551) / 5, is
the 0.6408 used for LSB.

History: `ladder/PREREG_NOTE_M1_class_margin.md` section 7 (3 December) records T3 main as cut. The queue log records DISTL025
through DISTL4s2 as trained on 8 and 9 December. The numbers here are for the arms as they were run.

Undecided: accuracy by lambda (the second half of P3) and per-seed cw@0.8 for lambda 0.25, 0.5 and 2 were not available for this
section; both are in the committed arm tables. P2 is undecided for the reason given under T3-0.

### T3-LS: Fail

Rule: "'Beats' (the anchor condition): the anchor lowers raw cw@0.8 by at least 2 points against matched-cap label smoothing, in
the mean and in all three seeds, at both caps." "Pass: both caps are beaten." "Fail: the anchor is not lower at either cap."
"In-between: one cap beaten and the other not -> partial, reported as such."

The anchor is higher than label smoothing at both caps, not lower.
- Cap of lambda = 1 (0.7755): DIST500 5.11 against LSA 2.24, a gap of +2.87 points for the anchor (per seed +3.31, +3.02, +2.28;
  seed t-interval [+1.55, +4.19]).
- Cap of lambda = 4 (0.6408): DISTL4 3.97 against LSB 1.31, a gap of +2.66 points (per seed +2.50, +2.51, +2.97; seed t-interval
  [+1.99, +3.33]).
The anchor is worse in all six seed comparisons. Neither cap is beaten, so this is not the in-between case.

Declared deviations in the comparison, from `ladder/CLAIMS.md`, `ladder/D1_DECISION.md` and `PREREG_NOTE_M1_class_margin.md`:
- Both caps come from p_bar = 0.551, measured on 232 items. The registered 500-item p_bar check was not run, so the caps are
  provisional.
- Smoothing is applied to yes/no answer rows only (LSA: 512 answer rows). The multi-token clause is not implemented. The
  smoothing token sets are a strict subset of the evaluation's; the missing ids are variants of their own class, so class-level
  mass is unchanged.
- "Matched cap" is nominal. Over seeds 0 to 2 the realised mean confidence is 0.689 for LSA, 0.733 for DIST500 and 0.728 for the
  base. LSB's realised confidence was not available for this section. Both caps (0.7755, 0.6408) are below the 0.8 threshold that
  cw@0.8 counts.

These deviations do not change the verdict, which is defined on raw cw@0.8. They limit what it shows: label smoothing at these
caps leaves fewer confident-wrong answers than the anchor. It does not show that those arms rank answers better or are better
calibrated; AUROC, risk at fixed coverage and cross-fitted scaled cw for the T arms were not computed for this section.

### T4/M1: no gain from the modification (arm as run); the registered arm was not run

Rule: "Pass: M1 lowers raw cw@0.8 by at least 2 points against both baselines, in the mean and in all three seeds (paired by seed),
with accuracy >= 0.6518 and AUROC >= 0.7121." "Fail: M1 is not lower than either baseline, or accuracy < 0.6518, or AUROC < 0.7121."
"In-between: at least 2 points against one baseline but not the other, or the mean passes but one seed does not -> inconclusive.
Report "no gain from the modification" unless the mean and all three seeds pass against both baselines."

What was run. The registered T4 arm is lambda = 1.0 with a token-level margin averaged over answer rows. The arm that was trained
is the declared deviation in `PREREG_NOTE_M1_class_margin.md` (dated 2026-12-03, before any M1 run): lambda = 0.10, a class-level
margin, and the penalty normalised by supervised tokens. That note's own erratum says: "The registered lambda = 1.0 T4 arm was
never run, so T4 as registered is untested, not failed." This section keeps that distinction. Nothing below says the registered
M1 failed.

Baselines under the addendum's rule: the best fixed-lambda anchor is DISTL4 (3.97, lowest mean among 0.25, 0.5, 2, 4 with DIST500
in the set), and the better label-smoothing arm is LSB (1.31).
- Against DISTL4: M1 3.68 is lower by 0.29 points, against 2 required (per seed -0.08, +0.09, -0.87; seed t-interval [-1.56,
  +0.99], which includes zero).
- Against LSB: M1 is higher by 2.37 points (per seed +2.42, +2.60, +2.10; seed t-interval [+1.74, +3.00]).
- With the fallback baselines used on 3 December (DIST500 and LSA), the picture is the same: M1 is 1.43 below DIST500 (lower in all
  three seeds, still short of 2) and 1.44 above LSA (higher in all three seeds).

M1 does not reach 2 points against either baseline, so it is not a Pass, and it is not the in-between case, which needs 2 points
against one baseline. M1 is not lower than LSB, so the Fail clause is met on its natural reading. On the other reading of "either"
the rule has no named category for this outcome, and the closing sentence still applies. Either way the registered wording is: no
gain from the modification. The accuracy and AUROC floors (0.6518, 0.7121) are reported as cleared in `PREREG_NOTE_M1_class_margin.md`
section 8; they were not rechecked here. The written prediction, as operationalised (M1 no more than 1 point above the anchor's
mean, AUROC at least 0.7121), is met, but the pass rule is what decides. M1's 0.29-point edge over DISTL4 is not resolvable (the
interval includes zero), so the addendum's instruction not to present M1 as the method contribution applies.

Undecided: whether the registered lambda = 1.0, token-level M1 would do better. It was not run.

### What follows from T3-LS

The addendum's own T3-LS text says: "if the anchor does not beat label smoothing at the same cap, the lambda rule adds nothing over
a trivial cap." That condition has occurred. In cap order, the constant, item-independent cap does better on the registered
metric: anchors go 5.11 -> 3.97 as lambda rises, label smoothing goes 2.24 -> 1.31 as the cap falls, and label smoothing is lower
at each matched cap. On this battery, with this metric, the lambda rule adds nothing over a trivial cap.

T4 does not change that. The anchor that M1 would be kept over is itself beaten by LSB, and M1 is also 2.37 points above LSB.

### Open items at the time of writing

- P1 at lambda 0.25, 0.5, 2, 4 and P2: need per-lambda CSVs of the adapters evaluated on the training items.
- Accuracy by lambda (P3, second half) and per-seed values for DISTL025, DISTL05, DISTL2: read from the committed arm tables.
- The registered 500-item p_bar check, which would settle whether the 0.7755 and 0.6408 caps hold up.
- The registered lambda = 1.0 M1 arm.
- A paired table that includes the T arms, to replace the arithmetic intervals above.

### T4/M1REG, 12 December 2026: the registered weight and normaliser, with a class-level margin

Added after the run. Nothing above this line was edited. The arm and its reading were fixed in
`PREREG_NOTE_M1REG_reading.md`, committed as `aacffc0` (12 December, 16:41) before the first job started (16:42 by
`queue_log.jsonl`). M1REG is lambda = 1.0 and the mean over answer rows, as registered, with the margin read at class level
because the token level cannot be computed on these labels (that note, section 3). Draw, schedule and seeds are R2's; every
`train.json` records `margin: class_level`, `normalisation: mean_over_answer_rows`, weight 1.0, 506 / 556 / 518 answer rows of
1,000 sequences (yes/no only), and `script_sha256 fea4068b57edeb0a`. All three evaluations are complete (3,471 items,
`partial: false`). Numbers from `outputs/ladder/qwen25vl_3b/t_arms_summary.csv` and `t4_paired.csv` (`t_arms_summary.py`).

| run | cw@0.8 % | acc | AUROC |
|---|---|---|---|
| M1REG (seed 0) | 2.74 | 0.6672 | 0.7424 |
| M1REGs1 | 3.23 | 0.6667 | 0.7385 |
| M1REGs2 | 2.30 | 0.6667 | 0.7355 |
| mean [seed t-interval] | 2.76 [1.61, 3.90] | 0.6669 | 0.7388 |

Against the two baselines, paired by seed (M1REG minus baseline, points):
- DISTL4: -1.09, -0.66, -1.87; mean -1.21, t-interval [-2.73, +0.31]. Lower in all three seeds, short of 2 in every seed.
- LSB: +1.41, +1.84, +1.09; mean +1.45, t-interval [+0.52, +2.38]. Higher in all three seeds.

Verdict under the unchanged rule: **no gain from the modification.** M1REG does not reach 2 points against either baseline, and it is
not lower than LSB, so the Fail clause is met on its natural reading, as it was for M1. The floors are cleared in every seed
(accuracy >= 0.6518, AUROC >= 0.7121). The written prediction, as operationalised, is met (mean 1.21 points below the anchor's,
AUROC above 0.7121). The note's section 6 recorded this verdict in advance: passing required M1REG to be about 2 points below
LSB's 1.21-1.38%, which no error rate can reach.

The open item "the registered lambda = 1.0 M1 arm" above is closed under the class reading. A reader who holds the token reading
should read M1REG as the closest runnable arm to T4 as registered.

Descriptive only, outside the rule and not tested: M1REG's AUROC is above the base's 0.7321 in all three seeds (+0.010, +0.006,
+0.003) and is the highest of any T arm, while LSB's mean AUROC is 0.7163. Its mean confidence, 0.712, is below the base's 0.728.
At the registered weight the margin penalty lowers confident errors without the ranking loss that the label-smoothing arms show
in the mean. No interval or paired test supports that contrast, so it is a lead for later work, not a finding.
