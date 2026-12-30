# Pilot

LoRA training loop for Qwen2.5-VL-3B, first used to check memory, speed and the evaluation code on public VQA-RAD (100 train,
200 eval). The ladder reuses `src/cli.py cmd_train` unchanged. The pilot's accuracy and ECE only show that the pipeline runs.

```
python -m src.cli env
python -m src.cli eval  --adapter none --tag R0 --n_eval 200
python -m src.cli train --n_train 100
python -m src.cli eval  --adapter runs/pilot_s0/adapter --tag ft100 --n_eval 200
python -m src.cli distill --mode adapter_off      # or second_copy
```

Outputs go to `results/pilot/*.json`.

| check (RTX 5070 Ti, bf16) | result |
|---|---|
| training | 9.31 GB peak, 0.54 s per example, loss 1.17 to 0.68 |
| base / fine-tuned, n = 200 | accuracy 0.725 / 0.705, ECE 0.165 / 0.056 |
| distillation, adapter off | 9.57 GB, 0.71 s per example (used in the study) |
| distillation, second copy | 16.57 GB, 1.79 s per example |

Fixed for the whole study: 256 visual tokens, the prompt in `src/common.py`, LoRA rank 16 on the language tower only.
