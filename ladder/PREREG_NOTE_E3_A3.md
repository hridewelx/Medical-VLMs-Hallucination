# E3 (DISTL4 seeds 3-4) and A3 (interpolation toward the base), registered 13 December 2026

Status: a dated note, committed before any run it describes. At the time of writing, `outputs/ladder/qwen25vl_3b/DISTL4s3`
and `DISTL4s4` do not exist. The 27 interpolated adapters exist as weights only; none has been evaluated. All numbers below
are Qwen2.5-VL-3B, the constrained instrument, cw@0.8 in percent, on the frozen battery (3,471 items).

## 1. E3: DISTL4 seeds 3 and 4

**Decision.** Run them. The master plan offered two options: run DISTL4s3 and DISTL4s4, or say that the lambda sweep is
three-seed throughout. The user chose to run them on 13 December. No seed 3 or 4 output of DISTL4 existed when this was
decided, so no interim number informed it.

**Recipe.** As DISTL4 seeds 0-2 (`configs/T3_DISTL4.json`, `queue_T3.json`): `train_distill.py` with `--kl-weight 4`, 500
items, 10% SLAKE, R2's schedule, greedy pass only (seeds 0-2 were evaluated with `--greedy-only`). Config
`configs/seeds34_distl4.json`, queue `queue_E3_distl4.json`. The draws equal DIST500s3 and DIST500s4 (checked on CPU: same
first ids and composition).

**Reporting.** As for the other E3 arms (`PREREG_ADDENDUM_2026-12.md`): five-seed values are an extension, reported beside
the three-seed ones with df 4 and t 2.776. They do not change any registered T3 or T4 decision, which stays at seeds 0-2.
The five-seed comparisons reported are DISTL4 minus DIST500, DISTL4 minus LSA and DISTL4 minus R2, because those arms have
seeds 0-4. LSB, M1 and M1REG have three seeds, so comparisons with them stay three-seed.

## 2. A3: interpolation toward the base

**Sources.** The R2 and C retrains (`R2RT`, `R2s1RT`, `R2s2RT`, `CRT`, `C1RT`, `C2RT`) and DIST500 seeds 0-2. The original
R2 and C seed 0-2 folders have no weights on disk. All six retrains pass `check_retrain.py` (same draws, schedule and recorded
losses), and R2RT reproduced R2's battery metrics to every printed digit, so the retrains stand in for the originals.

**Method.** `analysis_code/make_interpolated_adapters.py` multiplies every `lora_B` tensor by alpha, which gives
W + alpha * (B A) exactly. alpha is 0.25, 0.5 and 0.75. alpha = 0 is the base (E0's R0), and alpha = 1 is the existing seed
0-2 evaluation of R2, C and DIST500. On CRT, lora_A is unchanged and lora_B equals alpha times the source with zero error.
Each new folder's `train.json` carries an `interpolation` block (source run, alpha, source weights hash).

**Evaluation.** The greedy pass only, `queue_A3.json` (27 jobs, alpha 0.5 first for all nine sources, then 0.25, then 0.75).
Reported per source arm and alpha: cw@0.8, accuracy, AUROC and ECE, three seeds, with seed t-intervals (df 2, t 4.303).

**No pass rule.** A3 is a baseline row in table F, not a test. Fixed now, before any result:

- **Table F's row** is R2 at alpha = 0.5. All three alphas are reported for R2, C and DIST500 in the appendix as curves from
  alpha 0 to 1. No alpha is chosen after seeing the results.
- **The label-smoothing comparison** in the plan ("if alpha = 0.5 matches label smoothing, say so") is R2 at alpha = 0.5
  minus LSA, per seed 0-2, with its t-interval. The paper says interpolation matches label smoothing only if that interval
  contains zero. Accuracy is reported beside it, because shrinking toward the base can also give back the accuracy fine-tuning
  gained.
- The C curve answers a descriptive question: how far toward the base C has to move before its cw@0.8 falls to R2's level.

## 3. GPU time and commands

DISTL4s3 and DISTL4s4: about 27 minutes each (seeds 0-2 took 27.2 to 27.3). A3: 27 greedy evaluations at about 15 minutes
each, about 7 hours. One GPU job at a time. From `ladder/`:

```powershell
py run_queue.py --jobs queue_E3_distl4.json --greedy-only
py run_queue.py --jobs queue_A3.json --greedy-only
```

Do not add `--eval-only` to the A3 command. With it, `run_queue.py` re-evaluates every job on each call, finished ones
included. Without it, each interpolated folder (adapter and `train.json` present) resumes at evaluation and is skipped once
evaluated, so after a power cut the same command continues where it stopped.

## 4. Results, 14 December 2026

Added after the runs. Nothing above this heading was edited.

**Provenance.**
- DISTL4s3 was trained at 00:09 on 14 December. Its in-process evaluation then ran out of GPU memory while loading the base
  model (`queue_log.jsonl`: rc 1, 12.6 minutes). DISTL4s4 trained and evaluated in one job (rc 0).
- `run_queue.py` was then changed (`7d44a9f`) to evaluate these trainers in a new process after training exits. DISTL4s3 was
  evaluated that way from its saved adapter (00:56, rc 0, no retraining).
- Seeds 3 and 4 record the same recipe as seeds 0-2: kl weight 4.0, 63 optimizer steps, pool hash `d8d53724`, and
  `script_sha256 60361480d4b8e523`.
- A3: 26 of the 27 evaluations finished (rc 0). `DIST500s2_a050` failed 0.5 minutes in, before `run_info.json` was written,
  so it failed while loading. Its adapter file reads back intact (504 tensors). The cause was not recovered because the
  terminal output had scrolled away. Re-running the same queue command re-evaluated only that job: 09:25 on 14 December,
  rc 0, 3,471 items, `partial: false`. Its cell below was filled in afterwards; no other number changed.
- Every new evaluation covers 3,471 items with `partial: false` and items_sha `c8413f31`, and records its own folder's
  adapter.

**Where the numbers come from.** The constrained instrument's row of each run's `eval/report_overall.csv`. cw@0.8 was
recomputed from `predictions.csv` (`conf_norm >= 0.8` and `correct_c == 0`) on six of the new runs and matched exactly. The
seed-0 to 2 values of R2, LSA, DIST500 and DISTL4 equal those in `PREREG_ADDENDUM_2026-12.md`. Intervals are seed
t-intervals of the paired per-seed differences, computed from unrounded values. Base (E0 R0): cw@0.8 4.00, accuracy 66.18,
AUROC 0.732, ECE 0.067.

### 4.1 E3: DISTL4, five seeds (extension; no T3 or T4 decision changes)

| arm | s0 | s1 | s2 | s3 | s4 | five-seed mean [t-interval] |
|---|---|---|---|---|---|---|
| R2 | 10.89 | 10.37 | 10.08 | 7.89 | 12.42 | 10.33 [8.30, 12.36] |
| DIST500 | 5.24 | 5.50 | 4.58 | 4.35 | 4.52 | 4.84 [4.22, 5.46] |
| DISTL4 | 3.83 | 3.89 | 4.18 | 3.80 | 3.63 | 3.87 [3.62, 4.11] |
| LSA | 1.93 | 2.48 | 2.30 | 2.30 | 3.83 | 2.57 [1.66, 3.48] |

Paired by seed, DISTL4 minus each arm, in points (accuracy in points, AUROC and ECE as fractions):

| comparison | cw@0.8 per seed | five seeds | three seeds (0-2) | accuracy, five seeds | ECE, five seeds |
|---|---|---|---|---|---|
| DISTL4 - DIST500 | -1.41 -1.61 -0.40 -0.55 -0.89 | -0.97 [-1.63, -0.32] | -1.14 [-2.75, +0.47] | +0.29 [-0.18, +0.76] | -0.010 [-0.017, -0.003] |
| DISTL4 - LSA | +1.90 +1.41 +1.87 +1.50 -0.20 | +1.30 [+0.22, +2.37] | +1.73 [+1.05, +2.41] | -0.88 [-2.12, +0.37] | +0.032 [+0.011, +0.052] |
| DISTL4 - R2 | -7.06 -6.48 -5.91 -4.09 -8.79 | -6.47 [-8.59, -4.34] | -6.48 [-7.91, -5.05] | +0.18 [-0.67, +1.04] | -0.068 [-0.090, -0.046] |

AUROC differences contain zero in all three comparisons (DISTL4 - DIST500 +0.006 [-0.001, +0.013]).

What the five seeds add:
- The weight-4 anchor is below the weight-1 anchor in all five seeds. At three seeds that interval contained zero; at five it
  does not.
- Label smoothing at the weight-1 cap (LSA) is still lower than DISTL4 in the mean and in four of five seeds. Seed 4 is the
  exception (-0.20), where LSAs4 is LSA's highest seed (3.83).
- DISTL4 sits at the base's level (3.87 against 4.00) and has the smallest seed spread of the four arms.

As registered, these are an extension. T3-LS (Fail) and T4 (no gain from the modification) are decided at seeds 0-2 and stand.

### 4.2 A3: interpolation toward the base (three seeds; alpha 0 = base, alpha 1 = the existing seed 0-2 runs)

cw@0.8, per seed and three-seed mean [t-interval, df 2]:

| source | alpha 0.25 | alpha 0.5 | alpha 0.75 | alpha 1 |
|---|---|---|---|---|
| R2 | 5.13 4.90 4.44; 4.82 [3.95, 5.70] | 6.86 6.45 6.11; **6.47 [5.54, 7.40]** | 8.76 8.41 8.18; 8.45 [7.73, 9.17] | 10.89 10.37 10.08; 10.45 |
| C | 7.52 7.23 7.69; 7.48 [6.90, 8.06] | 12.22 12.39 13.68; 12.76 [10.77, 14.76] | 17.08 17.03 19.59; 17.90 [14.26, 21.54] | 21.38 21.81 24.66; 22.62 |
| DIST500 | 3.95 4.00 3.92; 3.96 [3.85, 4.07] | 4.29 4.41 3.89; 4.20 [3.52, 4.87] | 4.55 4.87 4.24; 4.55 [3.76, 5.34] | 5.24 5.50 4.58; 5.11 |

Accuracy %, AUROC and ECE, three-seed means:

| source | alpha | accuracy | AUROC | ECE | mean conf |
|---|---|---|---|---|---|
| R2 | 0.25 | 67.1 | 0.724 | 0.068 | 0.738 |
| R2 | 0.5 | 67.0 | 0.723 | 0.086 | 0.756 |
| R2 | 0.75 | 66.7 | 0.722 | 0.108 | 0.774 |
| R2 | 1 | 66.3 | 0.715 | 0.129 | 0.791 |
| C | 0.25 | 67.3 | 0.735 | 0.097 | 0.770 |
| C | 0.5 | 68.0 | 0.725 | 0.146 | 0.823 |
| C | 0.75 | 67.7 | 0.719 | 0.197 | 0.874 |
| C | 1 | 67.9 | 0.695 | 0.234 | 0.913 |
| DIST500 | 0.25 | 66.3 | 0.728 | 0.065 | 0.728 |
| DIST500 | 0.5 | 66.4 | 0.721 | 0.066 | 0.729 |
| DIST500 | 0.75 | 66.3 | 0.717 | 0.068 | 0.731 |
| DIST500 | 1 | 66.2 | 0.711 | 0.072 | 0.733 |

**The label-smoothing comparison, as registered.** R2 at alpha 0.5 minus LSA, per seed 0-2: +4.93, +3.98, +3.80 points; mean
**+4.24 [+2.73, +5.74]**. The interval does not contain zero, so **interpolation does not match label smoothing**. LSA's
confident-wrong rate is lower in every seed. Reported beside it, R2 at 0.5 minus LSA: accuracy -0.70 points [-3.46, +2.06],
AUROC +0.003 [-0.012, +0.019], ECE +0.065 [+0.049, +0.081].

Table F's row (R2, alpha 0.5): cw@0.8 6.47 [5.54, 7.40], accuracy 67.0, AUROC 0.723, ECE 0.086. Against R2 it is 3.98 points
lower [3.83, 4.12], with accuracy +0.67 [-1.59, +2.94]. Against the base it is 2.47 points higher [1.54, 3.40], with accuracy
+0.82 [-0.14, +1.77].

**The C curve (descriptive, as registered).** C's cw@0.8 falls to its seed's R2 value between alpha 0.25 and 0.5. Linear
interpolation between those two grid points puts the crossing at alpha 0.43, 0.40 and 0.35 for seeds 0, 1 and 2. C at 0.5 keeps
C's accuracy (68.0 against 67.9). By 0.25 its AUROC is back at the base's (0.735 against 0.732).

Descriptive only, outside the registered comparison:
- Every R2 grid point is above the base in every seed: +0.82 at 0.25 (interval [-0.06, +1.69] includes zero), +2.47 at 0.5
  and +4.45 at 0.75. LSA is below the base, at 2.24. No grid point comes near LSA; even at 0.25, R2 minus LSA is +2.58
  [+1.21, +3.95].
- Shrinking R2 toward the base does not give back accuracy. R2's own accuracy is within a point of the base's, and the
  three-seed mean accuracy at every alpha is above both.
- DIST500 changes little along its curve (3.96, 4.20, 4.55, 5.11), as expected for an arm that is already near the base.
