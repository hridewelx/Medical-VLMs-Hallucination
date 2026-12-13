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
