# Scope note for Prof. Rahman

**Status: draft — ready to send. Private letter; keep out of the public release.**

Dear Prof. Rahman,

Before you read a draft, I want to be explicit about how the study narrowed from the proposal, and
what I need from you.

## What the proposal promised vs what the work delivers

The proposal promised a transplant-style decomposition of calibration versus coverage, a
three-cause error taxonomy (visual, knowledge, context), a ladder to 10,000 examples, three model
families, and intervention arms. The current results are narrower:

- One model family (Qwen2.5-VL-3B), LoRA on the language tower, three seeds (five-seed E3 extension
  for R2, C, DIST500, DIST2000 and R3). D2 is selected (InternVL3.5-2B) but not yet run.
- The ladder runs R1-R4 from 100 to 10,000 items and 13 to 1,250 optimizer steps. The main R3 (2,000)
  and R4 (10,000) runs each have three seeds; E3 extends R3 to five. R4 is the 10,000-item, 1,250-step arm.
- A frozen 3,471-item battery that is 100% closed-form (74% binary, 26% multiple-choice) and tags
  every item `visual_misinterpretation`; MedVH category analysis on 24 adapter runs did not support
  H3, and the battery still cannot separate visual, knowledge and context causes.
- The reported metric is **confident errors**, not hallucination.

## The main limit on interpretation

VQA-RAD was unusable for training: the battery contains 312 of its 315 images, so training on it
would mean training on the eval set. The pool is therefore about 90% PathVQA histopathology, and 47%
of it is open-ended free text, while the battery is closed-form radiology. That train/eval mismatch
is what the in-domain hypothesis below rests on, and it is why the result is not a clean statement
about radiology fine-tuning.

## What the data supports

- LoRA shifts the confidence scale.
- The 13-step rung gains about two accuracy points with no detectable AUROC change.
- The shift grows with revisits and optimizer steps together.
- One temperature scalar brings scaled ECE to about 0.02–0.04, with R0's own scaled ECE at 0.036.
- The AUROC loss is not resolvable at three seeds, and the bound is arm-dependent (worst case C,
  lower bound −0.093).
- Memorization: S1000 shows no confidence-level gap on trained items (DiD −0.008 [−0.031, +0.013])
  but still shows item-specific sharpening on AUROC (+0.157) and cw@0.8 (−0.055); R2 is borderline
  on level (DiD +0.036 [−0.001, +0.069]) with an item-specific AUROC/cw@0.8 effect that excludes
  zero, the same pattern as S1000; C cannot be tested (44 closed items).

## What else was run

- Base-anchored KL: DIST500 reduced raw cw@0.8 by 5.3 points (seed interval −6.4 to −4.3;
  Holm-adjusted p 0.014); accuracy was not more than 1 point lower. DIST2000 repeated the
  pre-registered extension and met its rule.
- Label smoothing: at the anchor's cap, LSA averaged 2.57% cw@0.8 against 4.84% for DIST500 over five
  seeds; LSA was lower in every seed 0–2 and is the binding baseline.
- M1 class-margin: the seed-0 pilot (lambda 0.10) gave 3.75% cw@0.8 and no gain under the pass rule.
  The registered lambda 1.0 arm was not run, so this is a declared-deviation pilot, not a test of T4.
- MedVH: 24 adapter runs on visual and knowledge categories. The category-differential H3 was not
  supported: H3a +0.17 [−0.05, +0.43], Holm p 0.63; H3b interval crossed zero.
- Seeds 3–4: E3 adds five-seed means for R2, C, DIST500, DIST2000 and R3; these are an extension and
  do not enter the main three-seed rule.

## What is not claimed

- A hallucination mechanism, or that the battery separates visual, knowledge and context causes.
- A blanket "not memorization", or that calibration versus coverage is answered.
- A general "fine-tuning damages calibration", or H1 versus H2.
- A causal reading of the composition/scale arms; they are post-hoc and confounded with domain match.

## Exploratory hypothesis

On held-out PathVQA, accuracy rose 0.59 → 0.80 along with confidence; on the battery, accuracy is
flat (0.662 → 0.656) while confidence rose 0.063. The confidence boost may have been earned
in-domain and then carried into radiology, where it is not earned. The held-out ECE intervals
overlap, so this is a hypothesis, not a finding.

## Decisions I need from you

1. Approve the new title and scope: confidence behaviour under LoRA on closed-form medical VQA,
   across the 100–10,000-item ladder. I would not reuse "Calibration or Coverage?", since the study
   does not answer it.
2. Approve D2 on InternVL3.5-2B (partially independent: different lab, vision tower and recipe;
   Qwen3-1.7B language model). Qwen3-VL-2B also passed the screen but is same-vendor; D2 arms are
   R0, R2, C and LSA (DIST500 if budget allows).
3. Venue: I am aiming to decide by about December 12, 2026. A short paper or workshop seems the right
   first target; note that last cycle MIDL short papers were not included in the proceedings, so TMLR
   may be the better publication line. Your view before December 10 would help.

Best,
Hridoy
