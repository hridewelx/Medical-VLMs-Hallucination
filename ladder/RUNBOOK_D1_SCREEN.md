# Runbook: D1 screen of candidate models

The rule and the decision are in `D1_DECISION.md`. Run from `ladder/`. No adapter is saved.

```powershell
py -c "from huggingface_hub import snapshot_download as d; d('OpenGVLab/InternVL3_5-2B-HF'); d('Qwen/Qwen3-VL-2B-Instruct')"
py screen_d1.py --model qwen25vl_3b --dry-run      # loading and one prompt; repeat per model
py screen_d1.py --model qwen25vl_3b                # control, 200 items
py screen_d1.py --model internvl35_2b
py screen_d1.py --model qwen3vl_2b
py smoke_lora_d1.py --model internvl35_2b          # 20 LoRA steps; repeat for each model that passes
py smoke_lora_d1.py --model qwen3vl_2b
```

Check:

- Every answer label has token ids. Prompts take about 285 to 296 tokens; several times more means image tiling is on.
- Control: `acc_strict` 0.60 to 0.72, mean confidence 0.68 to 0.78, `parseable_rate` at least 0.99. Outside this range the
  harness is wrong, not the model.
- LoRA: peak memory under 10.5 GiB, falling loss, and no trainable parameter outside the language tower.

Every model must use the 200 items in `outputs/screen_d1/uids_200_seed0.json`; the script stops otherwise. Results are in
`outputs/screen_d1/`.
