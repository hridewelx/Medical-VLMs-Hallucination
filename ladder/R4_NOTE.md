# R4 results (10,000 items)

Written after R4 was evaluated, and separate from `GATE_MEMO.md`, which used no R4 result. R4 has 10,000 items, 10% SLAKE,
2 epochs, 1,250 optimizer steps and seeds 0 to 2.

| seed | cw@0.8 | acc | ECE | change in ECE | T | scaled cw@0.8 |
|---|---|---|---|---|---|---|
| 0 | 10.89% | 0.6442 | 0.1465 | +0.080 | 2.46 | 2.05% |
| 1 | 8.82% | 0.6560 | 0.1252 | +0.058 | 2.21 | 2.55% |
| 2 | 12.71% | 0.6442 | 0.1615 | +0.095 | 2.81 | 2.16% |
| mean | 10.81% | 0.6481 | | +0.078 | 2.49 | 2.25% |

**Scale.** The mean lies inside R2's seed band (10.08 to 10.89%), so there is no growth beyond R2 on average. The seeds spread
over 3.9 points and fall on both sides of the band, so R4 shows neither growth nor its absence with confidence. R4 has the
lowest accuracy of the ladder arms.

**H1 over the ladder** (seeds 0 to 2, tau 0.8):

| arm | cw@0.8 | change in ECE | inflation | accuracy loss | fraction |
|---|---|---|---|---|---|
| R1 | 5.0% | -0.002 | +0.0126 | -0.0025 | 1.25 (rise not resolved) |
| R2 | 10.4% | +0.062 | +0.0646 | -0.0002 | 1.00 |
| R3 | 9.5% | +0.058 | +0.0553 | -0.0002 | 1.00 |
| R4 | 10.8% | +0.078 | +0.0664 | +0.0016 | 0.98 |

- Mediation fraction of at least 0.5: met at R2, R3 and R4.
- Kill criteria: neither triggers (median change in ECE +0.060, median inflation +0.0599).
- ECE rising monotonically with scale: fails, because R3 is below R2.
