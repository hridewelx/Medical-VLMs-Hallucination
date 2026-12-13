# D2 results: InternVL3.5-2B (and later Qwen3-VL-2B)

Dated sections, added as runs finish. The rules come from `D1_DECISION.md` section 1 and `D2_QWEN3VL_NOTE.md`. Numbers are
the constrained instrument, cw@0.8 in percent, n = 3,471 per run. Seed t-intervals use df 2 and t 4.303.

## InternVL3.5-2B: R0, R2 and C, 13 December 2026

All seven runs are complete: `partial: false`, 3,471 items, model `OpenGVLab/InternVL3_5-2B-HF`, 63 optimizer steps. The draws
are the Qwen2.5-VL arms' (same `first_ids` and composition). The queue ended at 04:36, before a power cut. The first R2 seed 0
attempt stopped during evaluation (`rc 120`, 23:41); the queue resumed that evaluation only (00:08, `eval_only: true`), and the
passes are resume-safe. `git fsck` is clean, and every greedy, consistency and verbalised file parses in full.

| run | cw@0.8 | acc | AUROC | mean conf |
|---|---|---|---|---|
| R0 (base) | 9.97 | 0.7041 | 0.7294 | 0.8165 |
| R2 / R2s1 / R2s2 | 10.77 / 10.31 / 11.47 | 0.7100 (mean) | 0.7267 (mean) | 0.8241 (mean) |
| C / C1 / C2 | 21.95 / 23.51 / 26.53 | 0.7118 (mean) | 0.7043 (mean) | 0.9543 (mean) |

**The effect replicates. Gate G2 passes.** C minus R0 is +11.99, +13.54 and +16.57 points: at least 5 in all three seeds,
mean +14.03 [8.24, 19.82]. On Qwen2.5-VL-3B the same contrast was +18.6 (three seeds).

**R2 barely moves InternVL.** R2 minus R0 is +0.81, +0.35 and +1.50, mean +0.88 [-0.56, 2.32], against about +6.4 on Qwen.
The 500-item, 2-epoch recipe that inflated Qwen hardly shifts InternVL. Only heavy revisiting (C) does. This is descriptive;
no rule was set for R2 minus R0.

**Ranking.** C's AUROC is lower than R0's in all three seeds (-0.008, -0.013, -0.055); seed 2 accounts for most of the mean
drop. Mean confidence rises from 0.817 to 0.954.

**What LSA must do.** The fixed-cap rule asks for LSA at least 2 points below R2 in every seed, so at most 8.77, 8.31 and 9.47.
All three are below the base's 9.97. Because R2 barely inflates InternVL, LSA has to push confident errors below the
untrained model to pass. The cap (0.8124) also sits above the 0.8 threshold. Both facts are recorded here before LSA trains.

## InternVL3.5-2B: LSA, 13 December 2026

Three runs, `rc 0`, finished 14:41. Each: `partial: false`, 3,471 items, model `OpenGVLab/InternVL3_5-2B-HF`, 63 optimizer
steps, `label_smoothing.cap` 0.8124 (`cap_source: cli`), answer rows 512 / 558 / 526, and the script hash `ed97374c4b665db6`
(`train_labelsmooth.py` as committed in `cff2712`). Each run's draw is R2's for the same seed (same `first_ids` and pool hash).

| run | cw@0.8 | acc | AUROC | mean conf | ECE |
|---|---|---|---|---|---|
| R2 / R2s1 / R2s2 | 10.77 / 10.31 / 11.47 | 0.7100 (mean) | 0.7267 (mean) | 0.8241 (mean) | 0.115 (mean) |
| LSA / LSAs1 / LSAs2 | 3.17 / 3.00 / 3.72 | 0.7092 (mean) | 0.7136 (mean) | 0.7277 (mean) | 0.023 (mean) |

**The fixed-cap fix replicates.** LSA minus R2 is -7.60, -7.31 and -7.75 points: at least 2 below in all three seeds, mean
-7.55 [-8.11, -7.00]. On Qwen2.5-VL-3B, LSA (cap 0.7755) reached 2.24; InternVL's 3.30 [2.36, 4.23] is close.

The concern recorded in the section above did not hold. LSA had to go below the untrained base, and it does: LSA minus R0 is
-6.67 [-7.61, -5.74]. Mean confidence falls to 0.728, below the 0.8124 cap, so few answers reach 0.8.

Accuracy is unchanged (0.709 against 0.710). AUROC is lower than R2's in all three seeds (-0.023, -0.010, -0.007, mean -0.013),
so smoothing removes overconfidence at a small cost to ranking. This is descriptive; no rule was set for AUROC.

With C (above) and LSA both replicating, InternVL meets both D2 pass rules.

## Qwen3-VL-2B: dry run and R0, 13 December 2026

**Q1, dry run.** All four `gate_readout` flags are true. Both items supervise `yes<|im_end|>` (2 tokens), with 256 image
tokens each, finite loss (1.415, 0.826), and a peak of 4.41 GiB.

**Q2, R0 on the full battery.** `token_prob_constrained`, n 3,471: accuracy 0.6609, mean confidence 0.8642, cw@0.8
**18.73%**, AUROC 0.7089, ECE 0.203. Format failures are 0.086%. The label mass averages 0.999.

- **Headroom passes.** Mean confidence 0.864 is at most 0.90 (the screen gave 0.848 on 200 items).
- **What C must reach.** The base already has 18.73% confident-wrong: 8.8 points above InternVL's 9.97% and 14.7 above
  Qwen2.5-VL's 4.00%. C must reach at least 23.73% in every seed to replicate.
- **Yes-bias.** Qwen3-VL predicts "yes" on 56.8% of binary items, against 41.0% gold. Accuracy is 0.573 on gold-"no" items and
  0.773 on gold-"yes" items.
- **Two confidence readings.** The first-token probability averages 0.745, against 0.864 constrained. With label mass at 0.999,
  the gap means Qwen3-VL splits each answer's probability across case or spacing variants of the same word. The constrained
  instrument sums those variants, as it does for every model, and it is the registered one.

**Q3, the LSA cap.** `base_gold_prob.py` on LSA's 253 binary training items (R2's draw, pool hash as InternVL's): base
accuracy 0.676, mean confidence 0.856, p_bar 0.6322, so the cap at lambda 1 is **0.8161**. It sits above 0.8, as InternVL's
(0.8124) does. Registered in `MODEL_CAPS` and in `queue_d2_qwen3vl_lsa.json` before any Qwen3-VL training run. LSA passes if
it is at least 2 points below Qwen3-VL's R2 in every seed.

## Qwen3-VL-2B: R2, C and LSA, 13 December 2026

Nine runs, all `rc 0`, finished 23:42. Each: `partial: false`, 3,471 items, model `Qwen/Qwen3-VL-2B-Instruct`, 63 optimizer
steps, and the Qwen2.5-VL arms' draws (same `first_ids` and composition per seed). LSA: `label_smoothing.cap` 0.8161, answer
rows 512 / 558 / 526, and `train_labelsmooth.py` at the hash committed in `2e5b21c`.

| run | cw@0.8 | acc | AUROC | mean conf | ECE |
|---|---|---|---|---|---|
| R0 (base) | 18.73 | 0.6609 | 0.7089 | 0.8642 | 0.203 |
| R2 / R2s1 / R2s2 | 14.38 / 19.53 / 11.73 | 0.6510 (mean) | 0.6844 (mean) | 0.8219 (mean) | 0.171 (mean) |
| C / C1 / C2 | 32.12 / 28.09 / 34.34 | 0.6399 (mean) | 0.6340 (mean) | 0.9613 (mean) | 0.322 (mean) |
| LSA / LSAs1 / LSAs2 | 5.27 / 5.19 / 3.66 | 0.6736 (mean) | 0.6851 (mean) | 0.7183 (mean) | 0.046 (mean) |

**The effect replicates.** C minus R0 is +13.40, +9.36 and +15.62 points: at least 5 in all three seeds (C is above the
required 23.73% in each), mean +12.79 [4.92, 20.67].

**The fixed-cap fix replicates.** LSA minus R2 is -9.10, -14.35 and -8.07 points: at least 2 below in all three seeds, mean
-10.51 [-18.87, -2.14]. LSA is also far below the base: LSA minus R0 is -14.02 [-16.28, -11.77].

**Outcome under `D2_QWEN3VL_NOTE.md` section 3: both models replicate.** The effect and the fixed-cap fix hold on a
partially independent model (InternVL3.5-2B, which decides G2) and on a newer same-vendor generation (Qwen3-VL-2B). The paper
still does not call them two new families.

Descriptive, no rule set:

- **R2 moves Qwen3-VL in different directions by seed.** R2 minus R0 is -4.35, +0.81 and -7.00, mean -3.51 [-13.38, 6.35].
  The binary "yes" rate explains most of it: the base answers "yes" on 57.5% of binary items, and R2 lands at 49.8%, 72.4% and
  51.9%. The two seeds that lose the yes-bias lose confident errors on binary items (19.4% at base; 14.8% and 11.8%). The seed
  that strengthens it (R2s1, 39.1% accuracy on gold-"no" items) gains them (21.8%). On multiple-choice items R2 lowers
  confident errors in all three seeds (16.8% at base; 13.3%, 13.2% and 11.6%).
- **Ranking falls under C.** C's AUROC is lower than R0's in all three seeds (-0.083, -0.036, -0.106), more than on InternVL.
  C's accuracy is 2.1 points below the base.
- **Training removes the case split.** At base, the first-token probability is 0.119 below the constrained one, because the
  model spreads each answer across "no" and "No". After R2 or C the gap is at most 0.004: training on lower-case labels moves
  the mass onto one variant. LSA keeps a gap of 0.07 to 0.10, as the smoothing puts its leftover mass on the other variants.
- **LSA works mostly on binary items, on both models.** Smoothing is applied to yes/no answer rows only. On binary items LSA's
  confident errors are 1.4 to 3.7% (Qwen3-VL) and 1.8 to 2.2% (InternVL). On multiple-choice items they are 9.7 to 11.3%
  (Qwen3-VL, against 11.6 to 13.3% for R2) and 6.0 to 8.3% (InternVL, against 7.8 to 8.8%). LSA's yes rate also varies by
  seed on Qwen3-VL (17.9%, 54.5%, 36.2%) while its binary accuracy stays at 0.648 to 0.684.

## D2 summary, 13 December 2026

| model | C minus R0 (rule: at least 5, 3 of 3) | LSA minus R2 (rule: at most -2, 3 of 3) |
|---|---|---|
| InternVL3.5-2B | +11.99 / +13.54 / +16.57: **passes** | -7.60 / -7.31 / -7.75: **passes** |
| Qwen3-VL-2B | +13.40 / +9.36 / +15.62: **passes** | -9.10 / -14.35 / -8.07: **passes** |
| Qwen2.5-VL-3B (reference) | +17.38 / +17.81 / +20.66 (R0 4.00) | -8.96 / -7.89 / -7.78 |

Gate G2 passes (InternVL). D2's runs are complete; DIST500 on the pair was optional and has not been run.
