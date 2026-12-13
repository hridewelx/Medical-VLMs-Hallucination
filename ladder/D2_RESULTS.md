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
