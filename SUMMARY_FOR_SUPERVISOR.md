# Why does medical fine-tuning raise hallucination in a VLM? One-page summary

**Question.** Is the extra hallucination after medical fine-tuning damaged calibration (H1) or narrowed coverage (H2)?

**What was run.** Qwen2.5-VL-3B-Instruct, LoRA rank 16, three seeds per arm, on a frozen 3,471-item radiology battery
(hash-pinned, greedy, constrained-answer confidence). Fifteen arms, 45 fine-tuned runs plus the base: a scale ladder
(100 to 10,000 items), a matched-steps control, composition and source-mix arms, a learning-rate control, and a
base-anchored distillation arm at two scales. 24 adapters were also evaluated on MedVH (credentialed data, kept out of
the repository). Hypotheses, kill criteria and every later extension were written into the repository before the runs.

**What the data show.**
1. Hallucination (wrong and confident, cw@0.8) rises from 4.0% for the base to 10.4% after 500 items of LoRA and 22.6%
   in the matched-steps control, while accuracy stays within about 2 points. Essentially all of the rise is confidence
   inflation: the inflation share is 0.97 to 1.01 in every arm where the rise is resolved.
2. It does not keep growing with data at two revisits per item: 9.5% at 2,000 items and 10.8% at 10,000 (wide seed spread).
3. One temperature scalar removes most of it, not all: after cross-fitted scaling R2 sits at 2.46% against 1.63% for the
   scaled base.
4. Base-anchored distillation prevents most of the damage without costing accuracy: -5.3 points against plain LoRA at 500
   items (Holm-adjusted p 0.014, the one confirmatory claim that survives correction) and -6.0 points at 2,000 items.
   A small residual advantage remains after scaling (about 0.5 to 0.7 points).
5. The rise tracks how much of the training mix is off-domain pathology: 6.75%, 8.82%, 10.45%, 13.07% at 100%, 50%, 10%
   and 0% SLAKE. The extreme contrast (+6.3 points, interval [-0.6, +13.3], p 0.06) narrowly misses its pre-registered
   rule and is reported as not confirmed; after scaling the four levels collapse to 1.96 to 2.46%.
6. On MedVH the battery's calibration damage predicts the rise in both visual and knowledge tasks (Spearman 0.71 and
   0.88 across 24 runs).

**What did not hold.** The category-differential hypothesis (H3) is not supported; the concentrated-versus-stratified
contrast (H2) is a nominal reversal that is not significant after Holm correction; the learning-rate ordering holds on
the means but not statistically; "ECE rises monotonically with scale" fails (R3 sits below R2).

**Caveats.** One model and recipe, three seeds (wide intervals), about 90% of every training mix is histopathology against a
radiology battery, and 492 of 493 battery images appear in public training splits.

**Not done, with reasons.** LP-FT (no clear linear head for a LoRA-only generative model), Gemma and MedGemma
replication (the stock Gemma family is already near-ceiling in confidence, mean 0.987 to 0.988, so inflation cannot be
tested there), OOD transfer on OmniMedVQA, abstention and decoding-sensitivity controls, judge audit.

**Decisions requested.** (1) Confirm that the kill criteria are read as medians across the ladder arms. (2) Agree the
venue plan: ML4H 2026 has passed, so a rolling TMLR submission around the end of November, with a longer version aimed at
a 2027 conference. (3) Agree that the pending items are reported as pending, with their reasons, and not dropped.
