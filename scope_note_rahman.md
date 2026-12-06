# Scope note for Prof. Rahman

**Status: draft — ready to send. Not committed to the repository.**

Dear Prof. Rahman,

Before you read a draft, I want to be explicit about how the study narrowed from the proposal, and
what I need from you.

## What the proposal promised vs what the work delivers

The proposal promised a transplant-style decomposition of calibration versus coverage, a
three-cause error taxonomy (visual, knowledge, context), a ladder to 10,000 examples, three model
families, and intervention arms. The current work is narrower:

- One model family (Qwen2.5-VL-3B), LoRA on the language tower, three seeds.
- Light fine-tuning: 100–1,000 items, 13–63 optimizer steps, not a ladder to 10,000.
- A frozen 3,471-item battery that is 100% closed-form (74% binary, 26% multiple-choice) and tags
  every item `visual_misinterpretation`; it cannot separate visual, knowledge and context causes.
- The reported metric is **confident errors**, not hallucination.

## The main limit on interpretation

VQA-RAD was unusable for training: the battery contains 312 of its 315 images, so training on it
would mean training on the eval set. The pool is therefore about 90% PathVQA histopathology, and 47%
of it is open-ended free text, while the battery is closed-form radiology. That train/eval mismatch
is what the in-domain hypothesis below rests on, and it is why the result is not a clean statement
about radiology fine-tuning.

## What the data supports

- Light LoRA shifts the confidence scale.
- The 13-step rung gains about two accuracy points with no detectable AUROC change.
- The shift grows with revisits and optimizer steps together.
- One temperature scalar brings scaled ECE to about 0.02–0.04, with R0's own scaled ECE at 0.036.
- The AUROC loss is not resolvable at three seeds, and the bound is arm-dependent (worst case C,
  lower bound −0.093).
- Memorization: S1000 shows no confidence-level gap on trained items (DiD −0.008 [−0.031, +0.013])
  but still shows item-specific sharpening on AUROC (+0.157) and cw@0.8 (−0.055); R2 is
  inconclusive; C cannot be tested (44 closed items).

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

1. Approve the new title and scope: confidence behaviour under light LoRA on closed-form medical VQA.
   I would not reuse "Calibration or Coverage?", since the study does not answer it.
2. Is a second model family worth adding, given the three-seed, single-family limit and the GPU
   budget?
3. Venue: I am aiming to decide by about December 1. A short paper or workshop seems the right first
   target; note that last cycle MIDL short papers were not included in the proceedings, so TMLR may
   be the better publication line. Your view before Dec 1 would help.

Best,
Hridoy
