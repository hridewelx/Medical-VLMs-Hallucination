# Runbook: D3, Qwen2.5-VL-7B in 4-bit

Written 16 December 2026. The registration is `PREREG_NOTE_D3_QWEN7B.md` (committed `4212ab0`). Run every command yourself,
in this order, one GPU job at a time. Times are estimates from the 3B and 2B runs, scaled for a 7B model in 4-bit; the smoke
test in step 3 prints a better one.

## Step 1. Download the model (network; about 16.6 GB)

`Qwen/Qwen2.5-VL-7B-Instruct` from Hugging Face, five safetensors shards, into the usual cache on C: (91 GB free).

```powershell
py -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct'))"
```

It prints a path ending in `snapshots\<hash>`. **Send me that hash.** I record it in a dated section of the note before R0
runs. If the download stops, run the same command again; it resumes.

## Step 2. Dry run through the training loader (GPU, about 3 to 5 minutes)

```powershell
cd E:\medical-vlm-hallucination\ladder
py dry_run_d2.py --model qwen25vl_7b_nf4 --items 2
```

It loads the 7B in 4-bit through the training loader and runs one forward pass with labels on two battery items. Nothing
is trained. Check the last `PASTE:` line, or `outputs/screen_d1/dry_run_qwen25vl_7b_nf4.json`:
- the line `[load_base] qwen25vl_7b_nf4: NF4 4-bit weights` was printed;
- `gate_readout`: all flags `true`;
- each item's `supervised_text` is the gold answer followed by `<|im_end|>`;
- about 256 image tokens per image;
- `peak_allocated_gib` under about 10 (expected 6 to 9).

If bitsandbytes fails with a CUDA kernel or "no kernel image" error, **stop** and send me the traceback. Do not switch to
bf16 or another model.

## Step 3. R0, the base model on the full battery (GPU, roughly 1 to 1.5 hours)

```powershell
cd E:\medical-vlm-hallucination\e0_medvlm
py scripts\05_run_passes.py --config configs\qwen25vl_7b_nf4.json
```

```powershell
py scripts\06_report.py --config configs\qwen25vl_7b_nf4.json
```

The first command runs a 24-item smoke test, prints a time estimate, then the greedy pass only (the config turns off the
consistency and verbalised passes). It is resume-safe: after a crash, run it again, adding `--skip-smoke` if the smoke test
passed. The second writes `outputs\e0\qwen25vl_7b_nf4\predictions.csv`.

**Then stop and send me** the `token_prob_constrained` row of `outputs\e0\qwen25vl_7b_nf4\report_overall.csv`. The note's
gates are read first: at most 5% format failures, mean confidence at most 0.90, strict accuracy above 0.446. If R0 fails a
gate, no adapter is trained.

## Step 4. R2 and C, six jobs (GPU, roughly 6 to 12 hours in all)

Only after I confirm the gates:

```powershell
cd E:\medical-vlm-hallucination\ladder
py run_queue.py --jobs queue_d3_qwen7b.json
```

Six jobs: R2, R2s1, R2s2 (500 items, 2 epochs) and C, C1, C2 (100 items, 10 epochs), each 63 optimizer steps, then a
greedy evaluation on the full battery. After a power cut, run the same command again; finished jobs are skipped. To stop
cleanly between jobs, create a file named `STOP` in `ladder\`.

For each job, check `queue_log.jsonl` (`rc: 0`) and `outputs/ladder/qwen25vl_7b_nf4/<run>/train.json`:
`optimizer_steps` 63, `accum` 16, `lr` 0.0001, and `first_ids` and `pool_sha256` equal to the 3B arm of the same name.

## Step 5. Analysis (CPU, I do this)

When all six jobs are done, tell me. I run `py analysis_code/d3_qwen7b.py`, apply the registered rules, write a dated
result section and commit.

## If something goes wrong

- **Out of memory in training:** send me the traceback. Do not change the batch, the accumulation or the visual budget.
- **Loss not falling, or NaN:** create `STOP` and send me the last lines.
- **R0 mean confidence above 0.90:** the 7B fails its headroom gate and is reported as failed. Do not retry with another
  prompt.
- **Deadline:** runs not finished by 10 January 2027 are reported as not completed.
