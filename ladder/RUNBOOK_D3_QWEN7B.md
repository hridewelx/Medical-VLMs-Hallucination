# Runbook: D3, Qwen2.5-VL-7B in 4-bit

Registration, gates and results: `PREREG_NOTE_D3_QWEN7B.md`.

| step | time | command |
|---|---|---|
| 1. download, 16.6 GB | | `py -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen2.5-VL-7B-Instruct'))"` |
| 2. dry run, from `ladder/` | 3 to 5 min | `py dry_run_d2.py --model qwen25vl_7b_nf4 --items 2` |
| 3. base run, from `e0_medvlm/` | 1 to 1.5 h | `py scripts/05_run_passes.py --config configs/qwen25vl_7b_nf4.json` |
| 4. base report, from `e0_medvlm/` | 1 min | `py scripts/06_report.py --config configs/qwen25vl_7b_nf4.json` |
| 5. R2 and C, from `ladder/` | 6 to 12 h | `py run_queue.py --jobs queue_d3_qwen7b.json` |
| 6. analysis, from the root | 1 min | `py analysis_code/d3_qwen7b.py` |

Check:

- Step 2: the NF4 line is printed, all `gate_readout` flags are true, an image takes about 256 tokens, and the peak is under
  10 GiB.
- Step 4, before any training: at most 5% format failures, mean confidence at most 0.90, strict accuracy above 0.446.
- Step 5: `rc: 0`, 63 optimizer steps, and `first_ids` and `pool_sha256` equal to the 3B arm of the same name.

Do not change the batch, the accumulation, the visual budget or the prompt.
