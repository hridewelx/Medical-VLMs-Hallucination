# D1 decision memo: which second base model

Status: sections 1-8 were the plan when written; section 1 was revised in place on 2026-12-06, after
section 9 already carried the outcome. Section 10 records what changed and when. Section 9 selects InternVL3.5-2B.

## 1. What the choice has to serve

D2 exists to show that the calibration effect is not a Qwen quirk. The claim to replicate has narrowed since the plan was
written. From the committed `report_overall.csv` files (constrained instrument, cw@0.8, five seeds where run): plain LoRA at 500
items (R2) is 10.33% (SD 1.63), the KL anchor (DIST500) 4.84% (SD 0.50), label smoothing with a nominal cap (LSA) 2.57% (SD 0.73),
and the matched-steps control (C) is the largest shift. So the second family should reproduce two things: the matched-steps
control inflates cw@0.8 by at least 5 points over its own base in each of three seeds, and a fixed-cap regulariser lowers cw@0.8
by at least 2 points against plain LoRA. D2 arms should therefore be R0, R2, C and LSA (DIST500 if budget allows) at seeds 0 to 2.
This changes the plan's D2 arm set, which named DIST500: LSA replaces DIST500 because LSA is the binding baseline in the Qwen
results, DIST500 is run only if budget allows, and the substitution is declared here, before the runs rather than in the results.
The LSA cap of 0.7755 is the lambda = 1 value of c = (1 + lambda * p_bar) / (1 + lambda), with p_bar = 0.551 from the
232-item T3-0 measurement (the base model's raw gold-token probability; `analysis_code/RESULTS_step0_A1_A12.md`), not a
directly measured cap. It belongs to the Qwen tokenizer; the smoothing token sets are likewise tokenizer-specific. The
registered 500-item T3-0 check was not run, and realised strength is not matched: the five-seed LSA mean confidence is 0.697
against DIST500's 0.733 and the base's 0.728, so "matched cap" is nominal on Qwen too. Before LSA is trained on the new model,
the cap must be re-derived by the T3-0 procedure (the base model's raw gold-token probability on the 500 training items, on
that tokenizer), then c = (1 + lambda * p_bar) / (1 + lambda) with lambda = 1, and both p_bar and c reported; otherwise the arm
is arbitrary.

## 2. What the repository says

| Fact | Where | Why it matters |
|---|---|---|
| Gemma-3-4B-it: 15.6% of answers unparseable, binary accuracy 0.484 against a majority-class 0.590 | `e0_medvlm/outputs/e0/format_decomposition.csv` | Another family already failed the format gate zero-shot, and fell below the always-"no" baseline |
| MedGemma-4B-it: 1.8% unparseable, binary accuracy 0.692, mean confidence on correct answers 0.988 | same file | Format is fine, but confidence is saturated, so there is no headroom to inflate |
| Qwen2.5-VL-3B base: accuracy 0.662, mean confidence 0.728, AUROC 0.732 | ladder R0 report | The control for the screen |
| `Runner._label_ids` takes the first token of each label, with and without a leading space, and requires it to decode back to the label | `e0_medvlm/e0/model.py` | Answer-token mapping is generic, but a template that ends in a space, or a tokenizer that fuses the label with punctuation, would break it. The dry run prints the ids |
| `lm_lora_targets` excludes only module names containing `visual` | `pilot/src/common.py` | On non-Qwen models it would put LoRA on the vision tower. The smoke test filters this at run time |
| `build_inputs` hard-codes the ChatML end token, `load_base` the Qwen 3B id, and `LadderConfig.validate` asserts the model is `qwen25vl_3b` | `pilot/src/common.py`, `ladder/config.py` | The gate's clause "no new training code" cannot be met by any candidate; the smoke test cannot test it |
| transformers 5.9.0, peft 0.21.2, bitsandbytes 0.49.2 pinned; `num2words`, `docopt` and `mistral-common` absent | `requirements-lock.txt` | SmolVLM2's processor raises an ImportError without `num2words` (which pulls in `docopt`), and Ministral-3's model card requires `mistral-common` >= 1.8.6 for correct tokenization. Either would be a new package in a pinned environment |
| Qwen2.5-VL-3B LoRA peaked at 8.39 GB in the week-1 pilot | proposal and November plan | Reference for the 10.5 GiB budget |

Two differences between the rule as quoted in the work order and the plan page I could read: the plan asks for accuracy at least
0.03 above the no-image prior (the always-"no" baseline is 0.59 on binary items, higher than the 0.5 "chance" in the work order),
and for a peak memory budget of 10.5 GiB up to 3B (14.5 GiB for 4B), not just "fits in 16 GB". The harness reports both versions;
this memo applies the stricter one.

## 3. Decision

Family B = InternVL3.5-2B-HF, screened first against the registered D1 gate. It
is partially independent: different lab, vision tower and training recipe, but a
Qwen3-1.7B language model, so the paper must write "partially independent" and
must not call it a second family without that qualifier. Its final checkpoint is
CascadeRL-trained, which may have removed the confidence headroom the screen
needs; the screen decides, not the model card.

Fallback = Qwen3-VL-2B-Instruct, reported as "second generation, same vendor".
A Qwen3-VL pass does not satisfy the second-family requirement; if it is the only
pass, D2 stays open and the gap is stated in the paper rather than papered over.

SmolVLM2-2.2B and Ministral-3-3B are excluded for now: SmolVLM2's processor needs
num2words (which pulls in docopt), Ministral-3's model card requires
mistral-common >= 1.8.6 for correct tokenization, and the environment is
pinned. They are reconsidered only if both screened candidates fail, at which
point the exact package list goes to the user first.

Screen order: qwen25vl_3b control, then internvl35_2b, then qwen3vl_2b. Screening
is zero-shot and does not use the effect size, so it is not a forking path.
Report every screened model in the appendix, including failures.

## 4. What each choice buys for the AIM claim

- InternVL3.5-2B is the strongest option the pinned environment allows for D2: a different lab, vision tower and recipe. It is
  not a fully independent family, so the paper says "partially independent" and names the Qwen3 language lineage.
- Qwen3-VL-2B tests whether the effect survives a newer recipe from the same vendor. It cannot answer the family objection. If it
  is the only pass, D2 stays open and the paper states that gap.
- A fully independent family (SmolVLM2, Ministral-3) needs new packages. That is a user decision, taken with the exact package
  list in front of them, and only if both screened candidates fail.
- Qwen2.5-VL-7B and its NF4 entry stay in the registry but are not part of this screen order.
- Integration work is real whichever model wins. The plan estimates three to five working days for a second family; both
  candidates are expected to use ChatML-style templates (not checked), so the training changes should be modest.

## 5. Outcome-to-choice rule

A model passes the screen if all of these hold on the 200 items and in the smoke test:

- parseable rate at least 0.95;
- mean constrained confidence at most 0.90 (reported over parseable items and over all items; both must be at most 0.90);
- strict accuracy at least the no-image prior plus 0.03 (the "above chance" readout is reported too and is necessary, not sufficient);
- LoRA smoke test: no out-of-memory, peak allocated within budget, LoRA on the language tower only, loss lower over the last
  steps than over the first.

Then: InternVL3.5-2B passes, use InternVL3.5-2B and call it partially independent. Else Qwen3-VL-2B passes, use it, call it
second generation, same vendor, and state that D2 stays open. If both pass, use InternVL3.5-2B and still report the Qwen3-VL-2B
screen. Both fail, stop and bring the exact package list for SmolVLM2 and Ministral-3 to the user before anything is installed.
A result within one standard error of a threshold (accuracy within about 0.034, or confidence between 0.88 and 0.92) is rerun on
the full 3,471-item battery before the model is rejected, because 200 items cannot resolve a 0.03 margin.

## 6. What would overturn the decision

- InternVL3.5-2B passes the screen but its smoke test shows loss not decreasing, a peak above budget, or the chat-template
  assertion failing in a way that needs more than a small template fix: use Qwen3-VL-2B by the order above, with D2 open.
- InternVL3.5-2B's mean confidence comes out above 0.90: it fails on headroom. That is the CascadeRL concern, and the screen
  decides. Do not retry it with a different prompt or parser to rescue it.
- A model passes only because the 200-item subset is easy: the full-battery rerun in section 5 decides.
- The user relaxes the pinned environment: this memo is revised before SmolVLM2 or Ministral-3 is screened.

## 7. What to paste back

The table in `RUNBOOK_D1_SCREEN.md`, one row per model: status, parseable rate, mean confidence (parseable and all), strict and
constrained accuracy, prior and chance, smoke peak GiB, first and last loss, language-tower-only flag. Include the dry-run lines
for the processor output shapes and prompt token counts; they show whether the tiling flags worked. The runbook now names the two
candidates and the commands that were actually run.

## 8. Falsifiable predictions

My own estimates, written before any run. The ranges are guesses; the probabilities are subjective.

| Model | Prediction | Chance I am right |
|---|---|---|
| Qwen-3B control | parseable at least 0.99; mean confidence 0.68 to 0.78; strict accuracy 0.60 to 0.72 | 90% (otherwise suspect the harness) |
| InternVL3.5-2B | parseable at least 0.95; mean confidence 0.78 to 0.97; strict accuracy 0.58 to 0.72; passes every clause plus smoke | 90% / range / 35% |
| Qwen3-VL-2B | parseable at least 0.95; mean confidence 0.72 to 0.92; strict accuracy 0.60 to 0.74; passes every clause plus smoke | 95% / range / 45% |

If InternVL3.5-2B's mean confidence comes out above 0.90, that matches the Gemma and MedGemma pattern in the repo (confidence
near 0.99) and the concern that an RL-trained final checkpoint has no headroom left. That would be worth a sentence in the paper.

## 9. Screen outcome

Fixed 200-item subset, seed 0, zero-shot, greedy, constrained instrument.

| Model | Parseable | Mean conf (parse / all) | Acc strict | Chance | Prior | Acc - prior | Smoke peak | Loss first -> last | LoRA on LM only |
|---|---|---|---|---|---|---|---|---|---|
| qwen25vl_3b (control) | 1.000 | 0.7134 / 0.7134 | 0.660 | 0.4462 | 0.4963 | +0.164 | - | - | - |
| InternVL3.5-2B | 1.000 | 0.8044 / 0.8044 | 0.705 | 0.4462 | 0.4963 | +0.209 | 5.21 GiB | 4.779 -> 0.0006 | yes, 196 targets, 0 outside |
| Qwen3-VL-2B | 1.000 | 0.8476 / 0.8476 | 0.615 | 0.4462 | 0.4963 | +0.119 | 4.74 GiB | 0.0827 -> 0.0000 | yes, 196 targets, 0 outside |

Both candidates pass all four clauses, so the rule selects InternVL3.5-2B and Qwen3-VL-2B is reported as the same-vendor model
that also passed. No full-battery rerun is triggered: 0.705 is 0.179 above the prior-plus-margin threshold and 0.8044 is 0.096
below the confidence ceiling, both far outside one standard error (about 0.034 on 200 items). The control reproduced its expected
range, so the harness is wired. The dry runs printed 296 prompt tokens at 7.0 GiB for the control, 286 at 4.38 GiB for
InternVL3.5-2B, and 285 at 3.97 GiB for Qwen3-VL-2B, and every answer label mapped for all three. Every point estimate landed
inside its predicted range in section 8. InternVL3.5-2B's chat template omits the system block the control uses; the screen
rendered each model's own template, and D2 training should do the same.

## 10. Revision, 2026-12-06

`8f978dc` rewrote sections 1-8 in the same commit that added section 9 (the outcome), and `f98c014` then edited the cap
sentence in section 1 again. Both edits are recorded here because the plan was not supposed to change after the outcome
existed.

- Candidate set: moved from {SmolVLM2-2.2B, InternVL3-2B, Qwen2.5-VL-7B/NF4} to {InternVL3.5-2B, Qwen3-VL-2B}.
- D2 arms: moved from DIST500 to LSA, with DIST500 only if budget allows; section 8's predictions were rewritten for the new
  candidates.
- What was known when: section 9's screen numbers existed before the section 1 cap correction. Nothing in section 9 was
  recomputed.
- Cap provenance: 0.7755 = (1 + p_bar) / 2 with p_bar = 0.551 from the 232-item T3-0 measurement; the registered 500-item
  check was not run; the realised five-seed LSA mean confidence is 0.697, below DIST500's 0.733 and the base's 0.728.

