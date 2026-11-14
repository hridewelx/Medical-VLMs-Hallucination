# R4 reading note (separate from the gate memo)

This note is deliberately not part of the gate memo. The memo covers R1-R3 and the N = 500 H2 arms and
states that no R4 evaluation result was read before it was written; this note is written after R4 was
evaluated and must not be folded back into it.

## What was run

R4 = 10,000 items drawn from the same pool with the same 10% SLAKE quota, 2 epochs, accum 16, rank 16,
lr 1e-4, seeds 0/1/2. Composition per seed: PathVQA 8,997 / SLAKE 1,000 / VQA-RAD 3. Optimizer steps
1,250 (2 x 10,000 / 16). Recorded training cost 0.88 / 0.75 / 0.58 s per example, i.e. 5.0 / 4.2 / 3.2 h
of training, plus ~30-35 min of evaluation per seed.

## R4 against R0 (constrained instrument, tau = 0.8)

| seed | cw@0.8 | acc | ECE | dECE vs R0 | T_full | scaled cw@0.8 |
|---|---|---|---|---|---|---|
| 0 | 10.89% | 0.6442 | 0.1465 | +0.080 | 2.46 | 2.05% |
| 1 | 8.82% | 0.6560 | 0.1252 | +0.058 | 2.21 | 2.55% |
| 2 | 12.71% | 0.6442 | 0.1615 | +0.095 | 2.81 | 2.16% |
| arm mean | 10.81% | 0.6481 | - | +0.078 | 2.49 | 2.25% |

Decomposition at tau = 0.8 (arm means): total +0.0680, inflation +0.0664,
accuracy loss +0.0016, fraction 0.98. R4 is the first ladder arm whose accuracy-loss term is positive,
which is why its fraction is slightly below 1.0 rather than above.

## Scale comparisons, using the pre-registered rules

The ladder arms now present are R1, R2, R3, R4 (three seeds each). The prereg's R3 rule is reused here
unchanged: R2's seed band is 10.08-10.89%, and "growth with optimizer steps" needed more than 2.4 points
above that band (about 13.3%).

- **R4's arm mean, 10.81%, is inside R2's band.** So the arm-mean reading is "no growth beyond R2",
  consistent with the R3 reading of saturation at two revisits.
- **But the R4 seed spread is 3.9 points** (8.82-12.71%) against R2's 0.81. One seed is below the band,
  one sits on its upper edge, one is above it and still under the 13.3% growth threshold. The "no growth"
  statement is therefore a statement about the mean, not about any individual seed, and the prereg
  contains no per-seed rule. This is the weakest link in the R4 reading and should be said out loud
  rather than buried.
- **R4 has the lowest accuracy of the ladder arms** (mean 64.8% against 66.4% for R3 and 66.3% for R2),
  so the extra data and steps bought no accuracy. This is the same pattern as R2 -> R3.

## H1 across four ladder arms

Arm means over seeds 0/1/2 at tau = 0.8:

| arm | cw@0.8 | dECE vs R0 | inflation | accuracy loss | fraction |
|---|---|---|---|---|---|
| R1 | 5.0% | -0.002 | +0.0126 | -0.0025 | 1.25 (total interval crosses zero) |
| R2 | 10.4% | +0.062 | +0.0646 | -0.0002 | 1.00 |
| R3 | 9.5% | +0.058 | +0.0553 | -0.0002 | 1.00 |
| R4 | 10.8% | +0.078 | +0.0664 | +0.0016 | 0.98 |

- Prediction "fraction >= 0.5": holds at R2, R3 and R4 (0.98-1.00). Mediation is not weakened by scale.
- Kill (a) (median dECE < 0.02 while hallucination rises): not triggered; median over R1-R4 is +0.060.
- Kill (b) (median inflation < 0.01 or median fraction < 0.2): not triggered; median inflation +0.0599.
- Prediction "ECE rises monotonically with scale": FAILS, unchanged by R4. The sequence is
  -0.002, +0.062, +0.058, +0.078: R3 dips below R2 before R4 rises above both.

## Temperature behaviour

R4 fits the largest temperatures of the ladder (T_full 2.21-2.81, against 2.22-2.35 for R2 and
1.97-2.39 for R3), and one scalar still removes most of its ECE: scaled ECE 0.041-0.048 and scaled
cw@0.8 2.05-2.55%, against raw ECE 0.125-0.162 and raw cw@0.8 8.8-12.7%.

## What this note does not claim

Nothing here changes the gate memo's branch: mediation is high, H2 is a reversal that does not survive
temperature scaling, H3 remains untested. R4 does not establish growth with scale, and it does not
establish the absence of growth either, because its three seeds straddle the comparison band.
