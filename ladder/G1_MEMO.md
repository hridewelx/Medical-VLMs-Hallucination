# G1: what the December tests decided (14 December 2026)

Qwen2.5-VL-3B, `cw@0.8`, base 4.00%, seeds 0 to 2 as registered in `PREREG_ADDENDUM_2026-12.md`.

| test | verdict | result |
|---|---|---|
| T1: does the anchor survive ten epochs? | pass | 4.94% against C's 22.62%; accuracy 0.6665 (floor 0.6518) |
| T2: do revisits drive the rise? | pass | 4.25, 10.45 and 23.70% after 1, 2 and 10 epochs; gap 19.45 points [15.26, 23.64] |
| T3-0: does the cap formula hold? | fail | cap 0.7755, anchored adapter 0.7114, tolerance 0.05 (232 items, not the registered 500) |
| T3: anchor weight 0.25 to 4 | monotone | 7.73, 6.10, 5.11, 4.30, 3.97%, lowest at the edge of the grid |
| T3-LS: does the anchor beat smoothing at the same cap? | fail | smoothing is lower by 2.87 [1.55, 4.19] and 2.66 [1.99, 3.33] points |
| T4: margin penalty (M1REG) | no gain | -1.21 [-2.73, +0.31] against the best anchor, +1.45 [+0.52, +2.38] against the better smoothing arm |
| A1: a shift toward "yes"? | not supported | slope above 1 (R2 1.27, C 2.91), intercept not resolvable |

**Decision.** The registered gate selects "fix, but the equation is not special". The anchor shows that the damage can be
prevented, and label smoothing at a fixed cap is the cheaper fix. The split of the rise into removable and not removable parts
(A12) stays as the mathematical content.

**Registered later:**

- InternVL3.5-2B and Qwen3-VL-2B replicate the rise and the smoothing fix in every seed. Neither is an independent family.
- DISTL4 over five seeds is 3.87%, below DIST500 in all five and still above smoothing by 1.30 points [0.22, 2.37].
- Halfway interpolation toward the base leaves R2 at 6.47%, 4.24 points [2.73, 5.74] above smoothing.
- The rise holds on 1,225 unexposed images: 3.4% to 16.3% (`PREREG_NOTE_E1_OM7.md`).
