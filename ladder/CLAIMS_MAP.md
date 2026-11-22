# Claims map: paper text against the committed tables

Working document for the rewrite. It does not add claims; it says where each existing claim lives in
`paper/main.tex`, what the committed tables say, and what still has to change. Line numbers are for
`main.tex` at the freeze commit and will drift.

Precedence, as in `CLAIMS.md`: committed tables > `CLAIMS.md` > this file > paper prose. If this file
and a table disagree, the table is right.

Instrument throughout: constrained answer-letter confidence, frozen 3,471-item battery, greedy
decoding; hallucination = wrong and confident, `cw@0.8`. Seed intervals are `t` with df = 2.

## Index

| # | Claim | Paper section | Status | Action |
|---|-------|---------------|--------|--------|
| 1 | Rise is confidence, not accuracy | `sec:transplant` (891), abstract, fig 1 | estimation, holds | none |
| 2 | Rise flat from 500 to 10,000 items | `sec:r3` (637), `sec:r4` (667) | estimation, holds | wording of the R3 reading (B3) |
| 3 | One temperature removes most of the rise | `sec:scaling` (792) | estimation, holds | none |
| 4 | Battery damage predicts MedVH damage | `sec:h3` (1087), fig 3 | estimation, holds | none |
| 5 | Distillation raw: -5.3 pts, Holm p 0.014 | `sec:distill` (743), tab:holm | confirmatory, MET | none |
| 5b | Distillation at 2,000: all three met | `sec:distill` (761) | extension, MET | none |
| 6 | H2 reversal, not significant after correction | `sec:h2` (968), tab:h2, tab:holm | confirmatory, NOT met | none |
| 7 | Learning-rate ordering on means only | `sec:lr` (718), tab:holm | confirmatory, not supported | none |
| 8 | H3 mechanism not supported | `sec:h3` (1087), tab:holm, fig 3 | confirmatory, NOT supported | none |
| 9 | H1: mediation met, monotonicity fails | `sec:prereg` (480) only | confirmatory, partly fails | missing (B5) |
| 10 | 90% histopathology, 492/493 exposed | `sec:battery` (320), limitations | caveat | none |
| 11 | One model, rank 16, three seeds, one recipe | limitations | caveat | none |
| 12 | Pending arms | `sec:planned` (1125) | pending | add MedGemma reason (B6) |

## Per-claim notes

**1. Confidence, not accuracy.** `transplant_arms.csv`, tau 0.8: inflation share 1.00 (R2), 1.00 (R3),
0.98 (R4), 1.01 (C), 0.97 (LRB500), 1.00 (DIST500), 1.03 (MIX500), 0.98 (PATH500); DIST2000's rise is
negative, so its share is undefined. Across the 15 arms the largest `|acc_loss|` is 0.35 points (LRB500);
the only other arm above 0.21 is PATH500 at +0.22, and the arms between 0.23 and 0.30 (RADB500, LRA500,
R1) carry those magnitudes as accuracy *gains*, drawn below the axis in fig 1. Paper states 1.003 (500)
and 1.004 (2,000) in the abstract; both are in the table.

**2. Flat ladder.** `primary_table.csv` / `transplant_arms.csv`: cw@0.8 arm means 10.5 (R2), 9.5 (R3),
10.8 (R4), base 4.0. The paper's "flat within seed noise" is an estimation claim; the prereg's stop
rule readings are a separate, narrower matter (B2, B3).

**3. Temperature.** `temperature_xfit_table.csv`: scaled cw@0.8 2.46 (R2) against 1.63 scaled base,
2.25 (R4), 0.5 (DIST2000). The paper's "96--98% of excess ECE, ~90% of excess cw" is stated in
`sec:scaling`; the caveat that scaled cw is not a clean damage measure at high damage (LRB500) is in
`CLAIMS.md` claim 3 and should stay in the text wherever scaled values are compared.

**4. Transfer.** `medvh_h3.json`: Spearman 0.71 visual, 0.88 knowledge over 24 adapter runs.
Descriptive only; the paper already says so.

**5. Distillation, 500.** `claims_holm.csv`, `distill_contrast.py`: raw -5.34 [-6.37, -4.31],
p_Holm 0.014; accuracy 0.662 vs 0.663; the scaled prediction failed at -0.74 [-1.20, -0.29]. The
paper reports the failure as a failure (lines 785--789). This is the single confirmatory survivor and
the only arm with an effect four times the others.

**5b. Distillation, 2,000.** Raw -6.0 [-8.9, -3.1]; accuracy 0.675 vs 0.664; scaled -0.5 [-1.15,
+0.11]. Per seed the anchored arm is below base in two of three runs. Outside the Holm family; the
paper says so at 761--763.

**6. H2.** `tab:h2`: C500 - B500 = -1.3 [-2.2, -0.5] raw, -0.4 [-1.5, +0.6] scaled; nominal p 0.031,
p_Holm 0.19. Pre-registered prediction was +3 points or more with an interval excluding zero; the
kill rule was an effect under 1 point with an interval crossing zero. Neither the prediction nor the
kill rule applies cleanly, and the paper says exactly that (1009--1031). Wording is settled: nominal
reversal, not significant after correction.

**7. Learning rate.** Arm means 5.75 / 10.45 / 16.78 (LRA500 / R2 / LRB500); contrasts -4.70
[-9.51, +0.12] p_Holm 0.26 and +6.33 [-8.20, +20.86] p_Holm 0.63. LRB500 per seed 19.9 / 20.8 / 9.7.
Paper's "ordered on the means, not statistically supported" is correct.

**8. H3.** H3a +0.166 [-0.053, +0.434] p_Holm 0.63; H3b +0.082 [-0.198, +0.362] p_Holm 0.63. H3 is
"not supported", not "refuted"; the knowledge tasks sit near the accuracy floor. Paper is consistent
(1087--1111).

**9. H1.** Mediation share at or above 0.5 is met and neither kill criterion triggers, but the
operational clause "ECE rises monotonically with data scale" fails on the arm means:
R2 0.129 (0.1359 / 0.1314 / 0.1191), R3 0.125 (0.1015 / 0.1283 / 0.1445), R4 0.144 (0.1465 / 0.1252 /
0.1615). Quote the `ece10` column of `primary_table.csv` (constrained answer confidence, 10 equal-width
bins) and say so in the sentence. The paper states the prediction at 482--486 and never reports the
failure. This is the one place where the paper is more favourable to itself than the data.

**10--11. Caveats.** 90% histopathology in the training mix; 492 of 493 battery images in public
training splits; one model, rank 16, three seeds, one recipe. Stated in `sec:battery`, `sec:prereg`
and the limitations.

**12. Pending.** LP-FT; LLaVA-Med replication; OOD transfer on OmniMedVQA; abstention arm;
decoding-sensitivity control; judge audit on an open-ended subset; MedGemma/Gemma replication.
MedGemma and Gemma are dropped as experiments because both sit at mean confidence 0.987--0.988 on
the battery, so the replication would only yield a ceiling null. The reason has to appear where the
arm is listed, not in a footnote.

## Fixes the paper needs

Ordered by how much they change the reader's impression, not by line number.

**B1. R3 confident-wrong interval (`tab:armmeans`, line 619).** The cell reads
`0.095 [0.085, 0.104]`. Those are the min and max of the three per-seed values, not a `t`-interval.
The seed `t`-interval is `[0.071, 0.120]`. Either replace the numbers or label the cell min--max; the
caption currently claims the same `t`-interval convention as every other row. Every other cell in the
table is correct, including R3's `Delta`AUROC, which the caption already explains is a mean of
per-seed differences.

**B2. The stop-rule sentence (`sec:r3`, 638--640).** "it was run after the rest of the ladder because
the pre-registered stop rule first had to decide whether the smaller arms justified the extra GPU
time" is unsupported. The prereg's stop rule is an interpretation rule written before the runs; it
does not gate spending, and R3 and R4 were both pre-registered before either trained. Delete the
causal clause and keep the fact that R3 was run after the smaller arms.

**B3. Below-band wording (`sec:r3`, 648--653).** The prereg fixes three readings: inside R2's band
(10.08--10.89) = saturates; more than 2.4 points above the band = keeps growing; in between =
inconclusive. 9.5% is *below* the band, which is none of the three. The paper calls it "the third
case". Correct statement: the value falls below the band, outside the three enumerated readings, and
is reported with no direction claimed. The same sentence should point to the dated note that records
this. R4's reading has the analogous problem (the prereg says compare R4 with R3's mean, and R3's
band has no width fixed in advance); check the dated note before keeping "flat within seed noise".

**B4. H2 and H3 in `sec:prereg` (480--489).** The subsection states H2 as "coverage loss ... damage
should track data composition" and omits the operational prediction that actually decided it:
concentrated minus stratified at least +3 points, interval excluding zero, kill rule under 1 point
with an interval crossing zero. H3 is absent entirely. Restate both as the prereg does, including
"not testable on the frozen battery; tested only on MedVH".

**B5. H1 monotonicity (new sentence, `sec:ladderres` or `sec:holm`).** Say that the monotonicity
clause fails on the arm means (R2 0.129, R3 0.125, R4 0.144) while the mediation clause is met and
neither kill criterion triggers. Without this, claim 9 is only in `CLAIMS.md`.

**B6. Statistics paragraph (472--478).** Bring in line with `sec:holm`: name the seven-test family,
say the scaled equivalence test is judged on its interval and sits outside it, and say that DIST2000
and the source-mix contrast are extensions outside it. As written, "the family ... is fixed in
advance" is true but tells the reader nothing about what is in it.

**B7. Figure 1 caption (391--396).** "the two anchored arms ... fall back to the base line or below
it": DIST500 is 1.10 points *above* base (total +0.011), only DIST2000 is below (-0.005). Say that.
"the orange part is invisible on every arm but three" holds at a 0.1-point threshold (C -0.21,
LRB500 +0.35, R4 +0.16); keep it only if the figure's threshold is stated or obvious.

**B8. `ends emph{below}` (772).** Missing backslash; should be `ends \emph{below}`.

**B9. Extended temperature table (1283).** Caption says "all 16 runs". The committed temperature table
now has 40 evaluated runs; either extend the table or relabel it "the 16 runs of the first freeze".

**B10. Stale source comment (934).** `transplant_arms.csv (commit 4e33bc8)`; the file was regenerated
in the DIST2000 refresh. Point the comment at the current commit or drop the id.

**B11. Bin wording in methods (466).** The draft says "10 equal-mass bins". `metrics_primary.ece` is
**equal-width**: bin i covers [i/bins, (i+1)/bins), with the last bin including 1.0, and the docstring says
so. Change the sentence to equal-width, and state that the monotonicity claim quotes `ece10` from
`primary_table.csv`. `transplant_runs.csv`'s `ece0`/`ece1` come from the same `ece` call with the same 10
bins, so the two columns agree by construction and either reproduces the number.

## Not errors, but load-bearing

- R4 is absent from `primary_table.csv`, and the paper says so in two places (607--609, 670--672).
  That is honest but fragile: a reader who checks the primary table will not find the arm. Adding the
  R4 rows to the primary table is the cleaner fix if the table is regenerated anyway.
- `tab:ladder` is seed 0 only and lists 5 arms; `tab:armmeans` lists 6. Neither lists DIST500,
  DIST2000, RADB500/RADC500, LRA/LRB, or S500 in the ladder table. The captions are accurate about this, so
  no fix is required; just do not let a reviewer read "every arm" into them.
- The source-mix contrast (MIX500, PATH500 against R2 and S500) is pre-registered and running. When it
  lands it adds one row to the index and one paragraph to `sec:composition`, and it stays outside the
  Holm family. Until then the paper's composition subsection is complete as written.

## Addendum 2026-11-18 (after the source-mix and DIST2000 blocks landed)

Checked against the committed tables on this date: `temperature_xfit_table.csv` holds 40 rows, so B9's
"40 evaluated runs" still matches and needs no relabel on that count; R4 is still absent from
`primary_table.csv` (13 rows), so the R4 bullet above still stands.

The closing bullet on the source-mix contrast is now settled, not running. MIX500 and PATH500 each
finished three seeds, paired on the same 500-item pool as R2: arm means 8.82 / 10.45 / 13.07 percent
cw@0.8 at roughly 50 / 90 / 100 percent PathVQA, which is monotone in the pre-registered direction. At
n=3 every seed interval overlaps every other (MIX500 [3.4, 14.2], R2 [9.4, 11.5], PATH500 [8.7, 17.5],
so the ordering is not resolvable, and the seed-0 reading that the saturated mix "more than doubles" the
rate does not survive seed 2. The robust part is accuracy: PATH500 sits at 63.2 / 63.1 / 66.7 percent
against MIX500's 67.9 / 66.7 / 67.4. This adds one index row and one paragraph to `sec:composition`, and
stays outside the Holm family.

DIST2000 also landed after this file was written: three seeds at the 2,000 rung on R3's exact draws, all
three prereg predictions met (raw cw@0.8 difference -5.99 points, seed interval [-8.92, -3.07]; accuracy
+1.09 points; scaled difference -0.52 [-1.15, +0.11], indistinguishable). Reported as an extension, not
in the Holm family.
