# Claims

Each claim with its source table and status. If a table and this file disagree, the table is right. `claims_check.py` compares
them.

Metric: `cw@0.8`, wrong with confidence of at least 0.8, on the 3,471-item battery (constrained instrument). Intervals are seed
t-intervals: df = 2 for three seeds, and df = 4 for the five-seed arms (R2, C, R3, DIST500, DIST2000, LSA, DISTL4).

## Estimates

1. **The rise after LoRA is confidence, not lost accuracy.** The inflation share is 0.97 to 1.08 in every arm with a resolved
   rise. R1 (1.25) and LRA500 (1.15) are unresolved, and DIST2000 has no rise. `transplant_arms.csv`
2. **The rise is flat from 500 to 10,000 items at two passes.** R2 10.45%, R3 9.5% and R4 10.8% over three seeds; R2 10.3% and
   R3 10.2% over five; base 4.0%. R4's seeds spread widely. `transplant_arms.csv`
3. **One temperature removes most of the rise.** Scaled `cw@0.8` is 2.46% for R2 and 2.25% for R4, against 1.63% for the scaled
   base. LRB500 falls below the base because its fitted temperature is large. `temperature_xfit_table.csv`
4. **Damage on the battery predicts the rise on MedVH.** Spearman 0.71 (visual) and 0.88 (knowledge) over 24 runs. Descriptive:
   runs within an arm are not independent. `medvh_h3.json`

## Registered tests

Holm family of seven tests, `claims_holm.csv`:

5. **The KL anchor (DIST500) lowers the raw rise: met.** -5.3 points [-6.4, -4.3], adjusted p 0.014, accuracy unchanged. The
   prediction that both are equal after scaling is not met (-0.74 [-1.2, -0.3]); it is outside the family.
6. **H2, narrower training is worse: not met.** Concentrated minus stratified is -1.3 points, the opposite sign (nominal p
   0.031, adjusted 0.19). The scaled contrast crosses zero.
7. **Learning-rate ordering: not supported.** The means are ordered (5.75, 10.45, 16.78%), with adjusted p 0.26 and 0.63.
8. **H3, visual tasks are hit harder: not supported.** Difference of correlations +0.17 [-0.05, +0.43], adjusted p 0.63.

Outside the family:

- **Anchor at 2,000 items: met.** DIST2000 minus R3 is -6.0 points [-8.9, -3.1], accuracy +1.1 points, scaled difference -0.5
  [-1.15, +0.11].
- **Source mix: not met.** PATH500 minus S500 is +6.3 points [-0.6, +13.3], p 0.059. The arm means follow the SLAKE share, with
  overlapping intervals.
- **H1:** the mediation share is met and no kill criterion triggers. ECE does not rise monotonically with scale.
- **Cap check (P1): not met.** At lambda 1 the cap is 0.7755 and the anchored adapter sits at 0.7114, outside the 0.05
  tolerance (232 items). `outputs/t3_cap_check_lam1.txt`

Later registrations and their outcomes are listed in [README.md](README.md#pre-registration).

## Limits

- About 90% of the training mix is histopathology, while the battery is radiology.
- 492 of 493 battery images also appear in a public training split. The unexposed set covers this for the main contrast.
- The full ladder uses one base model and one LoRA recipe.
- Not run: see [PENDING_ARMS.md](PENDING_ARMS.md).
