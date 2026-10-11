# Pilot: Qwen2.5-VL-3B + LoRA on VQA-RAD

## Why this exists

Full runs are expensive (3471-item battery, multi-hour trains). This pilot
answers three cheap questions first on 100 examples: does training fit in
VRAM, how many seconds per example (for planning the big runs), and does the
eval code (prompt parsing, confidence, calibration metrics) actually work?

Infrastructure check before the real study: does the model fit, how fast is
it, and is the eval harness sound? 100 train / 200 eval examples, so the
accuracy/ECE values below only prove the pipeline runs, they are not
findings.

Only public VQA-RAD is used here.

## Environment

Local run on the base Python 3.14 (torch 2.11+cu128, transformers, peft,
accelerate, datasets already present, so no venv). `setup_env.sh` is only for
fresh machines. Never `pip install -U` once the lockfile exists.

## Run (in this order, same seed)

    python -m src.cli env
    python -m src.cli eval  --adapter none --tag R0 --n_eval 200
    python -m src.cli train --n_train 100
    python -m src.cli eval  --adapter runs/pilot_s0/adapter --tag ft100 --n_eval 200
    python -m src.cli distill --mode adapter_off
    python -m src.cli distill --mode second_copy

Outputs land in `results/pilot/*.json`.

## Result (RTX 5070 Ti, 15.9 GB, bf16): PASS

- Train: peak 9.31 GB (6.6 GB headroom), 0.54 s/example, loss 1.17 -> 0.68.
- R0 vs ft100 (n=200): format_ok 1.0 / 0.99, acc 0.725 / 0.705,
  ECE 0.165 -> 0.056.
- Distill: `adapter_off` fits (9.57 GB, 0.71 s/example). `second_copy` also
  fits but is heavier and slower (16.57 GB, 1.79 s/example), so the study
  uses `adapter_off`.

Held fixed for the study: max_visual_tokens=256, PROMPT in `src/common.py`,
LoRA on the language tower only, rank 16.
