# Runbook: D2, the InternVL3.5-2B replication

Written 2026-12-12. Run every command yourself in the VS Code terminal, in this order. Each step says how long it should take
(estimates) and what to check before going on. Nothing here retrains a Qwen arm.

## What D2 is, and how it is judged

The choice and the arm set were fixed in `D1_DECISION.md` before any D2 run. InternVL3.5-2B passed the D1 screen. It is
"partially independent" (Qwen3-1.7B language model), and the paper must use that phrase.

Arms, seeds 0-2: **R0** (base, once), **R2** (500 items, 2 epochs), **C** (100 items, 10 epochs, same 63 steps) and **LSA**
(label smoothing at InternVL's own cap). DIST500 runs only if there is time. All training uses the same draws as the Qwen arms;
this was checked on CPU: same `first_ids`, composition and pool hash. Outputs go to `outputs/ladder/internvl35_2b/`, and R0 goes
to `e0_medvlm/outputs/e0/internvl35_2b/`.

Pass rules (D1_DECISION section 1; master plan D2, gate G2 on 15 January):
- **The effect replicates** if C minus R0 cw@0.8 is at least 5.0 points in 3 of 3 seeds.
- **The fixed-cap fix replicates** if LSA is at least 2.0 points below R2 in 3 of 3 seeds.
- If C does not replicate, the paper reports one family and says so (G2 fails).

## Step 1. Production-loader dry run (GPU, about 2 minutes)

```powershell
cd E:\medical-vlm-hallucination\ladder
py dry_run_d2.py --model internvl35_2b --items 2
```

It loads InternVL through the training loader and runs one forward pass with labels on two battery items. Nothing is trained.

Check the last `PASTE:` line, or `outputs/screen_d1/dry_run_internvl35_2b.json`:
- `gate_readout`: all four flags `true`;
- each item's `supervised_text` starts with the gold answer (`yes` or `no`) and ends at the end-of-turn token;
- `peak_allocated_gib` well under 10.5;
- an image-token count near 256 per image, one 448 tile. If it is about 2,500, the tiling flag was dropped: **stop**.

## Step 2. R0, the base model on the full battery (GPU, roughly 1 to 2 hours)

```powershell
cd E:\medical-vlm-hallucination\e0_medvlm
py scripts\05_run_passes.py --config configs\internvl35_2b.json
py scripts\06_report.py --config configs\internvl35_2b.json
```

The first command runs a 24-item smoke test, then the greedy, consistency and verbalised passes. It is resume-safe: after a
crash or power cut, run it again, adding `--skip-smoke` if the smoke test already passed. The second command writes
`predictions.csv` and the reports.

Check `outputs\e0\internvl35_2b\report_overall.csv`, row `token_prob_constrained`: n = 3471, and accuracy and mean
confidence close to the D1 screen (0.705 and 0.804 on 200 items). Every ladder evaluation below compares against this folder,
so do not start step 3 until `predictions.csv` exists.

## Step 3. The LSA cap: InternVL's base gold probability (GPU, about 5 minutes)

```powershell
cd E:\medical-vlm-hallucination\ladder
py base_gold_prob.py --config configs\d2_internvl35_lsa.json --rung LSA --seed 0 --compare-eval-labels
```

It measures p_bar on LSA's own binary training items (R2's draw) and prints `cap at lam=1.0` and a `paste into ... MODEL_CAPS`
line. Qwen's 0.7755 must not be reused. In the `--compare-eval-labels` block, check that the smoothing token sets and E0's
label ids agree. A mismatch puts the leftover mass on the wrong tokens.

Send me the printed cap and the comparison block. I will put the cap into `MODEL_CAPS`, write the LSA queue with it, and
commit both before LSA trains.

**Done, 12 December.** p_bar 0.6248 over 253 binary training items, cap at lambda 1 = **0.8124**. It is in `MODEL_CAPS`, and
`queue_d2_lsa.json` runs the three seeds at it (`cff2712`). The pool hash matches the Qwen arms'.

## Step 2 result, 12 December

`token_prob_constrained`, n 3471: accuracy 0.7041, mean confidence 0.8165, cw@0.8 **9.97%**. That is 7.2 points above Qwen's
base (2.77%), so C has room to fail by 5 points, but the headroom clause in the last section is close to its 0.90 line. InternVL
also answers multi-choice at 0.716 strict but 0.430 MedHEval-style, so the two scorings disagree on half the MCQ items.

## Step 4. R2 and C, six training runs (GPU, roughly 6 to 9 hours in all)

```powershell
cd E:\medical-vlm-hallucination\ladder
py run_queue.py --jobs queue_d2.json
```

Six jobs: R2, R2s1, R2s2 and C, C1, C2. Each trains (63 optimizer steps) and then evaluates on the full battery. Power cuts:
run the same command again; finished jobs are skipped. To stop cleanly between jobs, create a file named `STOP` in `ladder\`.

For each job, check `queue_log.jsonl` (`rc: 0`), and `train.json` (`optimizer_steps` 63, composition as Qwen's).

## Step 5. LSA, three runs (GPU, about 3 hours)

After step 3:

```powershell
py run_queue.py --jobs queue_d2_lsa.json
```

## Step 6. Analysis (CPU, I do this)

When the runs are done, tell me. I will compute C minus R0 and LSA minus R2 per seed against the pass rules, add D2 rows to
the tables, write a dated result section, and commit.

## If something fails

- An out-of-memory error during training: send me the traceback. Do not lower the batch size or switch to 4-bit; the plan
  forbids both.
- Loss not falling, or NaN: stop the queue (create `STOP`) and send me the last lines.
- R0 confidence above 0.90 on the full battery: InternVL fails the headroom clause after all. D1_DECISION section 6 says
  to switch to Qwen3-VL-2B and report D2 as open. Do not retry with another prompt.
