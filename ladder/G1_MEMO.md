# G1 memo: what the T block decided

Draft, 14 December 2026 (gate due about 18 December). For the supervisor. Every number comes from a committed file:
`PREREG_ADDENDUM_2026-12.md` (results of 10 and 12 December), `CLAIMS.md`, `D2_RESULTS.md`, `PREREG_NOTE_E3_A3.md` and
`analysis_code/RESULTS_step0_A1_A12.md`. Model Qwen2.5-VL-3B unless stated. Metric: cw@0.8, the share of the 3,471 battery items
answered wrong with confidence at least 0.8 (constrained instrument). The base model is at 4.00%.

**Proposed decision.** The registered gate table selects the row "fix, but the equation is not special". The paper therefore drops
the equation framing, keeps A12 as its mathematical content, and goes to AIM first with TMLR as the floor. JBHI no longer fits,
because it needed a method result and none held.

## 1. The T results (seeds 0-2, as registered)

| test | verdict | numbers |
|---|---|---|
| T1: does the anchor survive heavy revisiting? | Pass | Anchored arm at C's setting 4.94% against the 8.0% bar; C itself 22.62%. Accuracy 0.6665, floor 0.6518 |
| T2: do revisits drive the rise? | Pass | 1, 2 and 10 epochs on the same 500 items: 4.25, 10.45, 23.70%. Rises in every seed; the 1-to-10 gap is 19.45 points [15.26, 23.64] |
| T3-0 (P1): does the cap formula hold? | Fail | At lambda = 1 the cap is 0.7755. The anchored adapter sits at 0.7114, 0.064 below it; the tolerance was 0.05. Measured on 232 items, not the registered 500 |
| T3 main: anchor weight sweep | cw half of P3 hit | lambda 0.25, 0.5, 1, 2, 4: 7.73, 6.10, 5.11, 4.30, 3.97%. Monotone, lowest at the edge of the grid |
| T3-LS: does the anchor beat label smoothing at the same cap? | Fail | Smoothing is lower at both caps. Anchor minus smoothing: +2.87 points [+1.55, +4.19] at lambda 1 and +2.66 [+1.99, +3.33] at lambda 4. The anchor is worse in all six seed comparisons |
| T4: margin penalty | No gain | At the registered weight (M1REG): -1.21 [-2.73, +0.31] against the best anchor and +1.45 [+0.52, +2.38] against the better smoothing arm. Needed 2 points below both |
| A1: is the rise a shift toward "yes"? | Not supported | The fitted slope is above 1 (R2 1.27, C 2.91) and the intercept is not resolvable from zero. The model over-sharpens rather than shifting its prior |

## 2. The row this selects

The gate table is the one in the 28 November master plan (Gate G1). Its Paper column is quoted after each row.

- "T1 passes, P1 fails: fix without theory." Paper: "AIM or JBHI, TMLR floor". This applies.
- "T1 passes, anchor ties matched-cap smoothing: fix, but the equation is not special." Paper: "AIM first, TMLR floor; drop the
  equation framing". This applies, and the result is stronger than a tie, since smoothing is lower.
- "T1 fails", "T2 fails" and "A1 shows a yes-shift" do not apply.

The stricter of the two matching rows decides the framing: **fix, but the equation is not special.**

## 3. What the paper becomes

- **The main finding is unchanged.** Fine-tuning moves the confidence level much more than the ranking. The matched-steps control
  raises cw@0.8 from 4.0% to 22.6%. A12 puts 87% of R2's rise and 91% of C's in the part that a monotone recalibration can remove
  (five seeds).
- **The KL anchor becomes an existence proof that the damage is preventable, not a method.** It is the one survivor of the
  seven-test Holm family (adjusted p 0.014), but its formula misses and a constant cap does better.
- **Label smoothing at a fixed cap is the cheapest effective fix on this metric.**
- **On "an equation or a solution":** what can honestly be offered is A12, a proposition with a short proof that splits the rise
  into a part some monotone map removes and a part none can, plus a clean negative result on the lambda rule and a simple fix.
  None of these is presented as a new method.

## 4. Since the T block (each registered before it ran)

- **Second models: gate G2 passed early, on 13 December.**
  - InternVL3.5-2B: C minus base +11.99, +13.54, +16.57; smoothing minus plain LoRA -7.60, -7.31, -7.75. Both rules pass in
    every seed.
  - Qwen3-VL-2B passes both rules too.
  - Neither model is an independent family. InternVL's language model is Qwen3-1.7B, and Qwen3-VL comes from the same vendor.
    The paper says so.
- **Five seeds for the best anchor:** 3.87%.
  - Below the lambda = 1 anchor in all five seeds: -0.97 points [-1.63, -0.32].
  - Still above smoothing: +1.30 [+0.22, +2.37].
  - This extends the T3 picture and changes no T decision.
- **Shrinking the fine-tuned update halfway back to the base** leaves R2 at 6.47%. That does not match smoothing: +4.24 points
  [+2.73, +5.74].

## 5. Venue

Both matching rows point to **AIM first, TMLR as the floor**. The 28 November plan's general rule agrees: JBHI if a method result
holds (T3 or T4), otherwise AIM. No method result held, so JBHI drops out. The master plan's own estimate (judgement, not data) is
about 45% for AIM now and about 65% with D2 and E1, and about 60% now and about 80% with D2 and E1 for TMLR.

AIM expects external validation and a clinical frame. Two things remain for that:

- **E1**, the unexposed OmniMedVQA set. *Done 14 December, after this memo was drafted: it passes.* It matters because 492 of
  the battery's 493 images appear in public training splits. On 1,225 items from seven modalities, deduplicated against every
  training and battery image, C raises cw@0.8 from 3.4% to 16.3% (+12.8 points [11.3, 14.5]), in all seven modalities, with
  accuracy unchanged. Label smoothing is the lowest arm there too. Details: `PREREG_NOTE_E1_OM7.md` section 11.
- **Clinician severity ratings.** If no clinician is available by mid-January, the fallback is harm tiers by question type,
  labelled as unvalidated.

The submission target stays the end of March 2027. Other limitations to state: closed-ended items only, LoRA only, and three to
five seeds.

## 6. Decisions asked of you

1. AIM first with TMLR as the floor, or TMLR first?
2. Drop the equation framing and present A12 as a proposition: agreed?
3. Can you suggest a clinician to rate error severity by mid-January? If not, the paper uses unvalidated tiers.
