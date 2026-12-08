# Claim list

One line per claim: statement, where it comes from, which runs, and its status. Confirmatory = pre-registered in
PREREG_R3_R4.md before the runs. Estimation = reported with intervals, no test. Numbers are read from the committed
tables named in each line; if a table and this file ever disagree, the table wins and this file is wrong.

Instrument: constrained answer-letter confidence on the frozen 3,471-item battery, greedy decoding; hallucination =
wrong and confident (cw@0.8). Seed intervals are t-intervals at the arm's own degrees of freedom: df=2 (3 seeds)
for R1, S1000, S500, the RAD, LR and mix arms, and df=4 (5 seeds) for R2, C, R3 and the distillation arms since
the seeds 3-4 extension. They are wide either way.

## Estimation claims
1. Almost all of the hallucination rise after LoRA is confidence inflation, not accuracy loss.
   transplant_arms.csv (tau 0.8): in every arm with a positive rise the inflation share is 0.97 to 1.08.
   R1 (1.25) and LRA500 (1.15) exceed 1 because accuracy rose slightly and their rises are unresolved at
   three seeds; LRB500's per-run shares are 0.96 to 1.01 but its arm-level rise interval crosses zero;
   DIST2000's rise is negative (-0.49 points), so its share is undefined. Runs: seeds 0/1/2 of each arm.
2. The rise does not keep growing from 500 to 10,000 items at two revisits per item.
   primary_table.csv, transplant_arms.csv: cw@0.8 10.2% (R3, five seeds) and 10.8% (R4, three seeds) against
   10.3% (R2, five seeds); R0 is 4.0%. R3 and R2 are therefore in parity (one tenth of a point apart, intervals
   overlapping), not ordered: the rise is flat from 500 to 2,000 items. R4 has a very wide seed spread.
   The prereg had no below-band case for R3 and no band for R4; both readings are stated in the dated notes.
3. One temperature scalar removes most, not all, of the raw rise.
   temperature_xfit_table.csv: R2 scaled cw@0.8 2.46% (mean of five seeds) against 1.63% for the scaled base, so about
   0.8 points remain; R4 scaled 2.25%. Scaled cw is not a clean damage measure at high damage (LRB500 falls below the
   base because its fitted T is large).
4. The calibration damage measured on the battery predicts the MedVH rise in both categories.
   medvh_h3.json: Spearman 0.71 (visual) and 0.88 (knowledge) across 24 adapter runs. Descriptive: knowledge tasks sit
   near the accuracy floor, the correlations are driven by high-damage arms, and runs within an arm are not independent.

## Confirmatory claims (Holm family of 7, claims_holm.csv)
5. Base-anchored distillation (weight 1.0) reduces the raw rise relative to plain LoRA: -5.3 points, seed interval
   [-6.4, -4.3], Holm-adjusted p 0.014. MET. Accuracy not more than 1 point lower: MET.
   The prediction that the two are indistinguishable after scaling is NOT met (scaled difference -0.74 points,
   interval [-1.2, -0.3]); distillation's advantage is not only a scale effect. Not in the Holm family.
5b. Extension, pre-registered at the 2,000 rung (not in the Holm family): DIST2000 against R3, paired by seed.
   Raw cw@0.8 difference -6.0 points, seed interval [-8.9, -3.1] (met); accuracy +1.1 points (met); scaled
   difference -0.5 points, interval [-1.15, +0.11], crossing zero (met on the pre-registered rule; the interval
   still admits a gap of about a point). DIST2000's raw cw@0.8 is below the base's in two of three seeds.
   Source: distill_contrast.py output, transplant_arms.csv, temperature_xfit_table.csv.
5c. Extension, pre-registered (not in the Holm family): source-mix dose-response. Contrast PATH500 minus S500 in
   cw@0.8, paired by seed: mean +6.3 points, seed interval [-0.6, +13.3], unadjusted p 0.059. The mean clears the
   +3-point threshold but the interval reaches zero, so the prediction is NOT MET and the post hoc S500-versus-R2
   difference is reported as not confirmed. Secondary, descriptive: arm means ordered S500 6.75 <= MIX500 8.82 <=
   R2 10.45 <= PATH500 13.07 (SLAKE share 100/50/10/0), seed intervals overlapping. PATH500 total rise +9.1 points,
   inflation share 0.98, accuracy 64.3% against the base's 66.2%. After cross-fitted scaling the four levels
   collapse to 1.96-2.46% against the base's 1.63%, a 0.5-point spread where the raw contrast is 6.3 points.
   Source: mix_contrast.py, temperature_xfit_table.csv, transplant_arms.csv.

6. H2: concentrated minus stratified training (N = 500, SLAKE only) gives -1.3 points raw (the opposite sign to the
   prediction of at least +3), nominal p 0.031, Holm-adjusted p 0.19: not significant after correction. The scaled
   contrast crosses zero. The prediction is NOT met.
7. Learning-rate ordering (LRA500 < R2 < LRB500) holds on the arm means (5.75%, 10.45%, 16.78%) but is not statistically
   supported: Holm-adjusted p 0.26 (low) and 0.63 (high). LRB500 is unstable across seeds (about 20%, 21%, 10%).
8. H3 (category-differential mechanism) on MedVH: NOT supported. H3a difference of correlations +0.17, bootstrap
   interval [-0.05, +0.43], Holm-adjusted p 0.63; H3b visual difference interval crosses zero, Holm-adjusted p 0.63.
9. H1 predictions: mediation share at least 0.5 MET; neither kill criterion triggered; "ECE rises monotonically with
   scale" FAILS on the arm means (R3 and R2 in parity over five seeds, 10.2% against 10.3%).

## Caveats that apply to everything
10. About 90% of every training mix is histopathology while the battery is radiology; 492 of 493 battery images appear
    in public training splits.
11. One model (Qwen2.5-VL-3B-Instruct), LoRA rank 16, three seeds for most arms and five for R2, C, R3 and the
   distillation arms, one recipe. Seed intervals at df=2 are therefore much wider than at df=4.

## Pending, not dropped
12. LP-FT, MedGemma and LLaVA-Med replication, OOD transfer on OmniMedVQA, abstention arm, decoding-sensitivity
    control, judge audit on an open-ended subset. Each is stated with its reason in the paper, not omitted.

## G1 (18 Dec)
T3-0 cap check, run 2026-12-08 on the 232 binary training items produced by `memorization_R2`
(`analysis_code/t3_cap_check.py`, transcript `ladder/outputs/t3_cap_check_lam1.txt`): base mean gold
probability p_bar = 0.5510, so the lambda = 1 cap is 0.7755. The unanchored adapter (R2RT) is at 0.9260,
so the cap binds; the anchored adapter (DIST500anch) is at 0.7114, i.e. 0.0641 below the cap, outside the
0.05 tolerance (P1). Both directions count as misses, so P1 is not met at lambda = 1 on this adapter. The
lambda sweep (queue_T3: DISTL025/DISTL05/DISTL2/DISTL4) is not yet trained, so there is one binding
lambda measured; the miss is preliminary and the other lambdas might still bind. P1 also reports the
measurement caveat: mass outside the valid answer tokens is 0.073 for DIST500anch, so the raw gold mass
understates the gold class mass on wrong items. Under the plan's gate table this reads "fix without
theory": AIM or JBHI first, TMLR floor.
