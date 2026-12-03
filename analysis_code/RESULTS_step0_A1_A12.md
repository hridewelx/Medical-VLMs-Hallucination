# Step 0 + A1 + A12 on the real files (2 Dec 2026)

Run from the repository root with Python 3.14.6. Outputs: `out/step0`, `out/a1` (3 seeds),
`out/a1_seeds5`, `out/a12` (3 seeds), `out/a12_seeds5`.
All other no-GPU analyses (A4, A5/A7, A6, A8, A9, A11) were also run once to catch real-data
assumptions; their outputs are in `out/a4` ... `out/a11`.

## Step 0

- GPU: NVIDIA RTX 5070 Ti, 16,303 MiB, driver 610.88; torch 2.11.0+cu128, CUDA 12.8, bf16.
- 63 run folders under `ladder/outputs/ladder/qwen25vl_3b`.
- Every folder has `train.json`; all but the two memorization folders, `CRT`, `C1RT`, `C2RT`,
  `R2s1RT` and `R2s2RT` have `eval/predictions.csv` with all required columns. `R0` is not a
  folder; the base predictions fall back to `e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv`
  (3,471 rows), which A1 uses.
- **No run folder keeps adapter weights.** A2, A3 and T3-0 need them; T1 to T3 do not.
- Training records: dtype `torch.bfloat16`, `sec_per_example` median 0.66 (0.50 to 1.17).
  This is the current card, not the proposal's T4. The bridge check is unnecessary.
- Retrain cost at the recorded rate: 500-item arms 0.18 to 0.25 h each; R3 0.73 h; R4 3.67 h.
  The plan's instruction stands: retrain only the 500-item arms needed (R2, C, DIST500, seeds 0 to 2).

## A1: rescaling or yes-shift? (binary items, n = 2,574 per run)

`k` is the slope of fine-tuned on base log-odds, `b` the intercept; `b > 0` is a shift toward
yes. The plan pre-registers seeds 0 to 2. Seeds 3 and 4 also exist after the pull; E3
(`prereg_E3.md`) pre-registers them for R2, C and DIST500 with a five-seed mean and df = 4
interval, and says the three-seed result stays as the original analysis. Both are reported;
the qualitative reading is the same in both.

| arm | k, 3 seeds | b, 3 seeds | k, 5 seeds | b, 5 seeds | FT yes-rate, 5 seeds |
|---|---|---|---|---|---|
| R2 | 1.27 (0.99, 1.55) | +0.21 (-0.92, 1.34) | **1.29 (1.14, 1.45)** | +0.03 (-0.60, 0.66) | 0.524 |
| C | **2.91 (2.17, 3.65)** | -1.42 (-4.72, 1.88) | **2.76 (2.39, 3.13)** | -0.53 (-2.66, 1.61) | 0.514 |
| DIST500 | 0.97 (0.94, 1.01) | +0.20 (-0.06, 0.47) | 0.98 (0.96, 1.00) | +0.13 (-0.09, 0.36) | 0.565 |

Base yes-rate is 0.530. The training pool is 55.0% yes while the battery is 41.0% yes
(`out/a11/a11_priors.json`), so a positive `b` is in the direction the pool prior predicts.
With five seeds, C and R2 both have `k` intervals above 1; C's `b` is unstable across seeds
(-2.9 to +1.9) and its interval includes 0, so there is no robust directional shift. Per-seed
bootstrap intervals (which condition on one run) exclude 0 for C's `b`; the seed-to-seed spread
is why the arm-level interval is wide. C's seed 4 is positive on *both* gold-yes and gold-no
shifts, which is over-confidence, not a prior shift.

The separate gold-group fits (added to the script, as the master plan asks) give arm means:
C `k` = 2.36 on gold-yes and 2.85 on gold-no, with `b` = +0.42 and -0.82; R2 is 1.27/1.26 and
+0.18/-0.09; DIST500 is 0.99/0.96 and +0.14/+0.10. C's mean shift is much larger in magnitude on
gold-no items (A1's `shift_gold_no` is -3.06 vs +1.21 on gold-yes), so the added confident errors
are false-yes. A9 confirms: C raises false-yes by 8.6 to 13.2 points and false-no by 7.2 to 14.6
points, so this is over-confidence on a yes-biased base, not a uniform yes prior.

## A12: removable floor split

Five seeds (the three-seed values are in `out/a12/a12_summary.csv`):

| arm | total cw rise | removable | not removable | removable share |
|---|---|---|---|---|
| R2 | 6.3 pt (4.3, 8.4) | 5.6 | 0.8 (-0.2, 1.7) | 87% |
| C | 19.5 pt (17.2, 21.8) | 17.6 | 1.9 (0.4, 3.3) | 91% |
| DIST500 | 0.8 pt (0.2, 1.5) | 0.4 | 0.5 (-0.2, 1.1) | 63% |

C's rise is overwhelmingly removable by a monotone map. With five seeds the not-removable
(ranking) part of C is small but resolvable, about 1.9 points of a 19.5-point rise. R2 is
mostly removable; DIST500's rise is tiny and mostly ranking.

**Caveat fixed in the script:** the printed temperature-scaled cw is measured at the fixed
threshold tau, which after scaling sits at 0.23 to 0.30 coverage instead of the base's 0.352.
It can therefore fall below `H_floor` without violating the bound. Compare at equal coverage;
`coverage_temperature_scaled` is now written to `a12_runs.csv`, and the footer says this.
(Hence the plan sentence "temperature scaling should not beat the floor by much" needs a
coverage qualifier.)

## T4 decision

**M1 (one-sided margin penalty).** The robust A1 signal is over-sharpening: C's `k` is about
2.8 (5-seed interval 2.39 to 3.13) and R2's is 1.29 (1.14 to 1.45). A12 says 91% of C's rise and
87% of R2's is removable by a monotone map; C keeps a small ranking part (1.9 points). M1 is the
variant written for a scale problem. M2 is not supported: `b` is not resolvable from 0 at the
arm level once seeds 3 and 4 are included, and the positive `b` in some seeds is in the direction
the 55% pool yes-rate predicts. M3 is the fallback when A1 and A12 are inconclusive; here A12 is
decisive about the scale.

Written prediction (from the plan): cw falls as much as under the anchor and AUROC does not fall;
pass if raw cw@0.8 is at least 2 points lower than both the best fixed-lambda anchor and the
matched-cap smoothing arm, in the mean and all three seeds, with accuracy at least base - 0.01.

Caveat: M1 is to be run at R2's setting (500 items), where the effect is milder (3-seed `k` 1.27,
lower bound 0.99; total cw rise 6.4 points) than at C's setting (`k` 2.91, rise 18.6 points).
The five-seed R2 interval excludes 1, so the test is not unpowered in principle, but the expected
gain is smaller. The pre-registration states in advance that the diagnosis comes from C and the
test is at R2.

The run is pre-registered in `ladder/PREREG_ADDENDUM_2026-12.md` (tag `prereg-addendum-2026-12`):
R2's setting, seeds 0 to 2, weight 1.0, 2-point pass rule against the best fixed-lambda anchor and
the better matched-cap smoothing arm. Code is `ladder/train_margin.py`, queue `queue_T4.json`.
Tag `prereg-addendum-2026-12` points at `045d5a1`.

## Integration changes

- `ladder/run_queue.py`: added `kind: "labelsmooth"` (calls `train_labelsmooth.py`, forwards
  `--cap` from `extra`) and `kind: "margin"` (calls `train_margin.py`, forwards `--margin-weight`).
- `ladder/train_labelsmooth.py` and `ladder/train_margin.py`: copied from `analysis_code/`.
- `analysis_code/make_t_configs.py`: now writes `ladder/queue_T1.json`, `queue_T2.json`,
  `queue_T3.json` and `queue_T4.json` in the repository's queue format (30 jobs for T1, T2, T3,
  T3-LS and T4/M1), as the master plan says, so the repository runner is the only runner.
  `analysis_code/run_queue.py` (the duplicate launcher) was removed.
- `analysis_code/make_interpolated_adapters.py`: now takes `--ladder-dir` and writes the scaled
  adapters, `ladder/configs/A3_interp.json` and `ladder/queue_A3.json` for
  `run_queue.py --eval-only`, matching the master plan. It skips runs whose adapter is missing.
- `analysis_code/tests/test_analysis.py`: updated the queue assertions to the JSON format and added
  the one-sided margin test. `ladder/tests`: 52 passed, 7 skipped.

## Still blocked

- A2/A3 need adapter weights (none on disk). A3 also needs the repo evaluation entry point for a
  new folder name. A2's column guesses also need one flag: `temperature_xfit_table.csv` uses
  `rung`, not `run`, so pass `--run-col rung --t-col T_nll`.
- A11's pool guesses did match: `ladder/outputs/ladder/pool/train_pool.jsonl` has `question` and
  `answer`; 19,987 records, 10,566 yes/no, pool yes-rate 0.550.
- T3-0 (P1) needs anchored predictions on the training items; only `memorization_R2` has
  `predictions_R0.csv`/`predictions_R2RT.csv`, no DIST500 anchored training predictions.
  A first estimate of `p_bar` from the R2 training half is 0.551 (232 binary items), which would
  give a lam=1 label-smoothing cap of 0.776; do not treat it as final until T3-0 runs.
