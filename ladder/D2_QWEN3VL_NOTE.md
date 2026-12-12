# D2 amendment, 2026-12-12: Qwen3-VL-2B added as the second replication model

Status: a new dated note. It is committed before any Qwen3-VL-2B training run or base evaluation exists:
`ladder/outputs/ladder/qwen3vl_2b/` and `e0_medvlm/outputs/e0/qwen3vl_2b/` do not exist at the time of writing. It does not
edit `D1_DECISION.md`; it changes that memo's section 3 and section 5 consequence as stated below.

## 1. What changes

`D1_DECISION.md` selected InternVL3.5-2B for D2. It reported Qwen3-VL-2B as "the same-vendor model that also passed" the
screen, and trained only InternVL. The user has decided to run **both** models as a D2 pair. Qwen3-VL-2B gets the same arms,
draws, recipes and pass rules as InternVL.

| | InternVL3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Registry key | `internvl35_2b` | `qwen3vl_2b` |
| Question it answers | Is the effect a Qwen2.5-VL quirk? Different lab, vision tower and recipe. | Does it survive a newer recipe from the same vendor? |
| How the paper names it | "partially independent" (Qwen3-1.7B language model) | "same vendor, newer generation" |
| Decides gate G2 | yes | no |

The two models together still do not make a fully independent second family: both language models are Qwen3. The paper says
this and never writes "two new families".

## 2. Arms and rules for Qwen3-VL-2B (the same as InternVL's)

- **Arms, seeds 0-2:** R0 (the base on the full battery, once), R2 (500 items, 2 epochs, 63 steps), C (100 items, 10 epochs,
  63 steps) and LSA (label smoothing at Qwen3-VL-2B's own cap). DIST500 only if time allows.
- **Draws:** the Qwen2.5-VL arms' draws. Selection depends on n, seed and ratio only, and the configs carry the same ratio.
- **Recipe:** lr 1e-4, LoRA rank 16 on the language tower only, accum 16, bf16, one global view per image
  (`call_kw` `size` 65,536 to 262,144 pixels, about 256 visual tokens).
- **Cap:** `base_gold_prob.py` on LSA's own binary training items, c = (1 + p_bar) / 2 at lambda 1. `MODEL_CAPS["qwen3vl_2b"]`
  stays `None` until it is measured. Neither Qwen2.5-VL's 0.7755 nor InternVL's 0.8124 is reused.
- **Pass rules (D1_DECISION section 1):** the effect replicates if C minus R0 cw@0.8 is at least 5.0 points in 3 of 3 seeds.
  The fixed-cap fix replicates if LSA is at least 2.0 points below R2 in 3 of 3 seeds.
- **Headroom:** if R0's mean constrained confidence on the full battery is above 0.90, Qwen3-VL-2B fails the headroom clause.
  It is reported as failed, with no retry under another prompt. The screen gave 0.848 on 200 items.

## 3. What each outcome means

- **G2 is still decided by InternVL alone**, as `D1_DECISION.md` and the master plan say. A Qwen3-VL result cannot rescue a
  failed G2.
- **Both replicate:** the effect holds across a partially independent model and a newer same-vendor generation.
- **Only InternVL replicates:** G2 passes, and the paper reports the Qwen3-VL miss beside it.
- **Only Qwen3-VL replicates:** G2 fails. The paper reports one family plus a same-vendor generation that replicates, and
  says D2 is open.
- **Neither replicates:** G2 fails, and the paper says the effect is shown for Qwen2.5-VL-3B only.

## 4. Information available when this note was written

- The D1 screen numbers for both models (`D1_DECISION.md` section 9).
- InternVL's dry run, its R0 on the full battery (accuracy 0.704, confidence 0.817, cw@0.8 9.97%) and its cap (0.8124).
- InternVL's R2 training had started, but no InternVL trained arm had been evaluated.
- No Qwen3-VL-2B D2 output of any kind.

The decision to add Qwen3-VL-2B does not depend on any D2 effect size. It answers a different question (generation within a
vendor) from InternVL's, and the cost is about 10 GPU-hours.

## 5. Files

`configs/d2_qwen3vl_r2.json`, `configs/d2_qwen3vl_c.json`, `configs/d2_qwen3vl_lsa.json`, `queue_d2_qwen3vl.json` (R2 and C),
and `e0_medvlm/configs/qwen3vl_2b.json` (R0). The LSA queue is written after the cap is measured. The commands are in
`RUNBOOK_D2.md`, part 2.
