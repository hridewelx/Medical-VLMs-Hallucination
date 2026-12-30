# Step 0, A1 and A12 (2 December 2026)

## Step 0: what is on disk

- 63 run folders under `ladder/outputs/ladder/qwen25vl_3b`, all with `train.json`. No adapter weights were kept at that date.
- Training: bf16 on an RTX 5070 Ti, median 0.66 s per example. Retraining takes about 0.2 h for a 500-item arm, 0.73 h for R3
  and 3.67 h for R4.

## A1: rescaling or a shift toward "yes"?

Fit of the fine-tuned on the base log-odds over 2,574 binary items. `k` is the slope and `b` the intercept, with seed
t-intervals. Seeds 0 to 2 are the registered analysis; seeds 3 and 4 came later (`prereg_E3.md`).

| arm | k, 3 seeds | b, 3 seeds | k, 5 seeds | b, 5 seeds |
|---|---|---|---|---|
| R2 | 1.27 (0.99, 1.55) | +0.21 (-0.92, 1.34) | 1.29 (1.14, 1.45) | +0.03 (-0.60, 0.66) |
| C | 2.91 (2.17, 3.65) | -1.42 (-4.72, 1.88) | 2.76 (2.39, 3.13) | -0.53 (-2.66, 1.61) |
| DIST500 | 0.97 (0.94, 1.01) | +0.20 (-0.06, 0.47) | 0.98 (0.96, 1.00) | +0.13 (-0.09, 0.36) |

C and R2 sharpen (`k` above 1). No arm shows a resolvable shift. C raises confident false-yes by 8.6 to 13.2 points and
false-no by 7.2 to 14.6, so the change is over-confidence in both directions.

## A12: how much of the rise can recalibration remove?

Five seeds, in points of `cw@0.8`:

| arm | rise | removable | not removable | removable share |
|---|---|---|---|---|
| R2 | 6.3 (4.3, 8.4) | 5.6 | 0.8 (-0.2, 1.7) | 87% |
| C | 19.5 (17.2, 21.8) | 17.6 | 1.9 (0.4, 3.3) | 91% |
| DIST500 | 0.8 (0.2, 1.5) | 0.4 | 0.5 (-0.2, 1.1) | 63% |

The temperature-scaled rate can fall below the floor, because scaling also lowers coverage (0.23 to 0.30 against the base's
0.352). Compare at equal coverage.

## Decision for T4

The signal is over-sharpening, so the one-sided margin penalty (M1) was chosen and registered in
`ladder/PREREG_ADDENDUM_2026-12.md` (tag `prereg-addendum-2026-12`, commit `045d5a1`). A first estimate of the base's gold
probability on R2's 232 binary training items is `p_bar = 0.551`, which gives a cap of 0.776 at lambda 1.
