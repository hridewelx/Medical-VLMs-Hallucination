# D1 decision memo: which second base model

Status: a recommendation made before any screen number exists. Nothing below is a measured result about SmolVLM2, InternVL3 or
Qwen2.5-VL-7B. The final choice is made after the lab PC run, from the table in section 7.

## 1. What the choice has to serve

D2 exists to show that the calibration effect is not a Qwen quirk. The claim to replicate has narrowed since the plan was
written. From the committed `report_overall.csv` files (constrained instrument, cw@0.8, five seeds where run): plain LoRA at 500
items (R2) is 10.33% (SD 1.63), the KL anchor (DIST500) 4.84% (SD 0.50), label smoothing at the anchor's cap (LSA) 2.57% (SD 0.73),
and the matched-steps control (C) is the largest shift. So the second family should reproduce two things: the matched-steps
control inflates cw@0.8 by at least 5 points over its own base in each of three seeds, and a fixed-cap regulariser lowers cw@0.8
by at least 2 points against plain LoRA. D2 arms should therefore be R0, R2, C and LSA (DIST500 if budget allows) at seeds 0 to 2.

## 2. What the repository says

| Fact | Where | Why it matters |
|---|---|---|
| Gemma-3-4B-it: 15.6% of answers unparseable, binary accuracy 0.484 against a majority-class 0.590 | `e0_medvlm/outputs/e0/format_decomposition.csv` | Another family already failed the format gate zero-shot, and fell below the always-"no" baseline |
| MedGemma-4B-it: 1.8% unparseable, binary accuracy 0.692, mean confidence on correct answers 0.988 | same file | Format is fine, but confidence is saturated, so there is no headroom to inflate |
| Qwen2.5-VL-3B base: accuracy 0.662, mean confidence 0.728, AUROC 0.732 | ladder R0 report | The control for the screen |
| `Runner._label_ids` takes the first token of each label, with and without a leading space, and requires it to decode back to the label | `e0_medvlm/e0/model.py` | Answer-token mapping is generic, but a template that ends in a space, or a tokenizer that fuses the label with punctuation, would break it. The dry run prints the ids |
| `lm_lora_targets` excludes only module names containing `visual` | `pilot/src/common.py` | On non-Qwen models it would put LoRA on the vision tower. The smoke test filters this at run time |
| `build_inputs` hard-codes the ChatML end token, `load_base` the Qwen 3B id, and `LadderConfig.validate` asserts the model is `qwen25vl_3b` | `pilot/src/common.py`, `ladder/config.py` | The gate's clause "no new training code" cannot be met by any candidate; the smoke test cannot test it |
| transformers 5.9.0, peft 0.21.2, bitsandbytes 0.49.2 pinned; `num2words` absent | `requirements-lock.txt` | SmolVLM2's processor is expected to need `num2words` (not verified here), which would be a new dependency |
| Qwen2.5-VL-3B LoRA peaked at 8.39 GB in the week-1 pilot | proposal and November plan | Reference for the 10.5 GiB budget |

Two differences between the rule as quoted in the work order and the plan page I could read: the plan asks for accuracy at least
0.03 above the no-image prior (the always-"no" baseline is 0.59 on binary items, higher than the 0.5 "chance" in the work order),
and for a peak memory budget of 10.5 GiB up to 3B (14.5 GiB for 4B), not just "fits in 16 GB". The harness reports both versions;
this memo applies the stricter one.

## 3. Ranked recommendation

Ranked by evidential value for D2 among models that pass the screen, not by chance of passing.

1. **SmolVLM2-2.2B-Instruct.** Different vendor, language model (SmolLM2-1.7B) and vision encoder (SigLIP) from the Qwen model, so a
   replication here is real family evidence. Costs: the weakest zero-shot model of the three, so the accuracy and confidence
   clauses may fail; its end-of-turn token is not the ChatML one, so training integration is the largest of the three; the
   `num2words` dependency; image splitting must be switched off to keep visual tokens comparable.
2. **InternVL3-2B-hf.** Different vision encoder and training recipe, and a ChatML template, so the training changes are smaller.
   Cost: its language model is Qwen2.5-1.5B, the same lineage as the main model's language tower, so it is weaker evidence of
   family independence. The paper would have to say so. Dynamic tiling must be switched off.
3. **Qwen2.5-VL-7B-Instruct.** Same family, so it cannot be D2 by itself. It extends scale (3B to 7B). Memory is the issue: bf16
   weights are about 15.4 GiB on a card of about 15.9 GiB, so it either needs the 4-bit entry or whatever the peers actually did.
   A 4-bit arm trains under different precision from the 3B arms, which has to be stated as a comparability caveat. The screen
   will tell, and an out-of-memory result is reported, not treated as a reason to drop it.

## 4. What each choice buys for the AIM claim

- A passing 2B model outside the family is the only option that closes the "one model family" objection. It is the actual D2.
- Qwen-7B answers a different objection (does the effect change with size) and leaves the family objection open. If it is the
  only model that passes, the paper claims a scale extension and states the missing family as a limitation.
- InternVL3 sits between: independent vision tower and data, shared language lineage.
- Whichever is chosen, integration work is real. The plan estimates three to five working days for a second family; the Qwen-7B
  code delta is smaller but needs a 4-bit training path, which is new training code too.

## 5. Outcome-to-choice rule

A model passes the screen if all of these hold on the 200 items and in the smoke test:

- parseable rate at least 0.95;
- mean constrained confidence at most 0.90 (reported over parseable items and over all items; both must be at most 0.90);
- strict accuracy at least the no-image prior plus 0.03 (the "above chance" readout is reported too and is necessary, not sufficient);
- LoRA smoke test: no out-of-memory, peak allocated within budget, LoRA on the language tower only, loss lower over the last
  steps than over the first.

Then: SmolVLM2 passes, use SmolVLM2. Else InternVL3 passes, use InternVL3 and state the shared language lineage. Both fail, use
Qwen2.5-VL-7B as a scale extension (4-bit if bf16 does not fit, labelled as such) and state the missing D2 family explicitly.
A result within one standard error of a threshold (accuracy within about 0.034, or confidence between 0.88 and 0.92) is rerun on
the full 3,471-item battery before the model is rejected, because 200 items cannot resolve a 0.03 margin.

## 6. What would overturn the ranking

- SmolVLM2 passes the screen but its smoke test shows loss not decreasing, a peak above budget, or the chat-template assertion
  failing in a way that needs more than a small template fix: prefer InternVL3.
- InternVL3 and SmolVLM2 both pass, but the peers' 7B setup turns out to be a plain bf16 or 8-bit run that works: the 7B scale
  extension becomes cheap, and it could be added in addition, not instead.
- `num2words` is the only blocker for SmolVLM2: that is a one-line dependency decision, not a model failure.
- A model passes only because the 200-item subset is easy: the full-battery rerun in section 5 decides.

## 7. What to paste back

The table in `RUNBOOK_D1_SCREEN.md`, one row per model: status, parseable rate, mean confidence (parseable and all), strict and
constrained accuracy, prior and chance, smoke peak GiB, first and last loss, language-tower-only flag. Include the dry-run lines
for the processor output shapes and prompt token counts; they show whether the tiling flags worked.

## 8. Falsifiable predictions

My own estimates, written before any run. The ranges are guesses; the probabilities are subjective.

| Model | Prediction | Chance I am right |
|---|---|---|
| Qwen-3B control | parseable at least 0.99; mean confidence 0.68 to 0.78; strict accuracy 0.60 to 0.72 | 90% (otherwise suspect the harness) |
| SmolVLM2-2.2B | parseable at least 0.95; mean confidence 0.80 to 0.97; strict accuracy 0.52 to 0.68; passes every clause plus smoke | 75% / range / 20% |
| InternVL3-2B | parseable at least 0.95; mean confidence 0.78 to 0.95; strict accuracy 0.58 to 0.72; passes every clause plus smoke | 90% / range / 35% |
| Qwen-7B in bf16 | out of memory during load or the first items | 85% |
| Qwen-7B in NF4 | parseable at least 0.99; mean confidence 0.72 to 0.86; strict accuracy 0.62 to 0.74; passes the screen | 75% |

If SmolVLM2's mean confidence comes out above 0.90, that matches the Gemma and MedGemma pattern in the repo (confidence near
0.99) and would suggest saturated confidence is common to instruction-tuned families outside Qwen, which is itself worth a
sentence in the paper.
