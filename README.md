# Medical VLM Hallucination

A local study of whether medical fine-tuning damages a vision-language model's calibration, or
whether it just narrows what the model has seen. Visual, knowledge and context errors are measured
separately.

Everything here runs on one local GPU (RTX 5070 Ti, 16 GB, native bf16). Nothing needs a cloud
platform: models and datasets come from Hugging Face, the benchmark repo from GitHub.

## What is here

| folder | what it holds | state |
|---|---|---|
| `pilot/` | Qwen2.5-VL-3B + LoRA on VQA-RAD. Answers "does it fit, how fast, does the eval code work". | done, passed |
| `e0_medvlm/` | E0: stock models over the frozen MedHEval MM-VisHal battery, no fine-tuning. Accuracy plus four confidence instruments, and a paired base vs medical comparison. | three runs done (Gemma, MedGemma, Qwen), paired done: medical fine-tuning **improves** calibration, and the miscalibration is Gemma-specific, not general |

Both folders have their own README with the commands; read that first. `notebooks/`, `docs/` and
`related_papers/` are local working folders and are not tracked.

## How the projects fit together

```
pilot            small public data (VQA-RAD, 100 train / 200 eval)
                 proves the harness: memory, speed, parsers, calibration metrics

e0_medvlm        the real measurement on a frozen public battery (3,471 items)
                 greedy decoding + token probability + consistency + verbalised confidence
                 07_paired.py compares a base model with its medical fine-tune

later            E1/E2 on credentialed data (MedVH, MIMIC), once the access agreements are signed
                 the study question itself is answered there
```

The pilot's fixed choices carry into E0 and beyond, so runs stay comparable: greedy decoding, 8 new
tokens, repetition penalty 1.0, raw logits, LoRA on the language tower only, rank 16, seeds 0/1/2.

## Reading order

1. `pilot/README.md` for what a run produces and what the numbers do and do not mean
2. `e0_medvlm/README.md` for the full E0 pipeline
3. `docs/` for the research plan

## Data

Only public data is downloaded automatically: SLAKE and VQA-RAD images, the MedHEval benchmark repo,
and the open-weight models (Qwen2.5-VL-3B, Gemma-3-4B-it, MedGemma-4B-it; the two Gemma models are
gated on Hugging Face and need a token). Credentialed data (MIMIC-CXR, MIMIC-IV, MedVH) is not
touched by any code here and is left for later, after the data use agreements are in place.
