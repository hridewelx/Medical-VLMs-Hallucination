# D2 results: InternVL3.5-2B and Qwen3-VL-2B (13 December 2026)

Rules: `D1_DECISION.md` section 1 and `D2_QWEN3VL_NOTE.md`. All runs cover 3,471 items with 63 optimizer steps on the
Qwen2.5-VL arms' draws. Values are `cw@0.8` in percent for seeds 0, 1 and 2.

| model | C minus base (rule: at least 5 in every seed) | LSA minus R2 (rule: at most -2 in every seed) |
|---|---|---|
| InternVL3.5-2B | +11.99, +13.54, +16.57: **pass** | -7.60, -7.31, -7.75: **pass** |
| Qwen3-VL-2B | +13.40, +9.36, +15.62: **pass** | -9.10, -14.35, -8.07: **pass** |
| Qwen2.5-VL-3B, for reference | +17.38, +17.81, +20.66 | -8.96, -7.89, -7.78 |

Neither model is an independent family: InternVL's language model is Qwen3-1.7B, and Qwen3-VL comes from the same vendor.

## InternVL3.5-2B

| arm | cw@0.8 | acc | AUROC | mean conf |
|---|---|---|---|---|
| base | 9.97 | 0.7041 | 0.7294 | 0.8165 |
| R2 | 10.77, 10.31, 11.47 | 0.7100 | 0.7267 | 0.8241 |
| C | 21.95, 23.51, 26.53 | 0.7118 | 0.7043 | 0.9543 |
| LSA (cap 0.8124) | 3.17, 3.00, 3.72 | 0.7092 | 0.7136 | 0.7277 |

- C minus base: mean +14.03 [8.24, 19.82]. LSA minus R2: mean -7.55 [-8.11, -7.00].
- R2 barely moves this model (+0.88 [-0.56, 2.32]).
- LSA ends below the untrained base (-6.67 [-7.61, -5.74]), with a small AUROC loss (-0.013 against R2).

## Qwen3-VL-2B

| arm | cw@0.8 | acc | AUROC | mean conf | ECE |
|---|---|---|---|---|---|
| base | 18.73 | 0.6609 | 0.7089 | 0.8642 | 0.203 |
| R2 | 14.38, 19.53, 11.73 | 0.6510 | 0.6844 | 0.8219 | 0.171 |
| C | 32.12, 28.09, 34.34 | 0.6399 | 0.6340 | 0.9613 | 0.322 |
| LSA (cap 0.8161) | 5.27, 5.19, 3.66 | 0.6736 | 0.6851 | 0.7183 | 0.046 |

- C minus base: mean +12.79 [4.92, 20.67]. LSA minus R2: mean -10.51 [-18.87, -2.14].
- R2 moves this model in different directions by seed (-4.35, +0.81, -7.00), following its "yes" rate: 57.5% at base, then 49.8,
  72.4 and 51.9%.
- C lowers AUROC in every seed (-0.083, -0.036, -0.106) and accuracy by 2.1 points.
- The base splits answers between "no" and "No". The constrained instrument sums such variants.

Smoothing applies to yes/no rows only. On binary items LSA's rate is 1.4 to 3.7% (Qwen3-VL) and 1.8 to 2.2% (InternVL). On
multiple-choice items it is 9.7 to 11.3% and 6.0 to 8.3%.
