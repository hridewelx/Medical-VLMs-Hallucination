# D1 screen runbook (lab PC)

Everything below runs on the lab PC with `py`. Nothing here trains an adapter or touches committed outputs. Each command is a
fresh process, so a failed run leaves no GPU memory behind. The harness is `ladder/screen_d1.py`, the LoRA check is
`ladder/smoke_lora_d1.py`, and the decision is made in `ladder/D1_DECISION.md` after you paste the numbers back.

This file lives in `ladder/` and not in `docs/` because `docs/` is in `.gitignore`.

## 1. Get the branch

```powershell
cd E:\medical-vlm-hallucination
git status -sb
git fetch gitlab
git switch -c d1-screen --track gitlab/d1-screen
git log --oneline -4
py -m pytest ladder\tests\test_screen_d1.py -q
```

Expect a clean tree apart from your known untracked scratch files, and `5 passed` from pytest (the helpers only, no GPU).
To go back: `git switch main`.

## 2. Download the three models

Qwen2.5-VL-3B is already cached. Sizes are rough: about 4.5 GB, 4.3 GB and 16 GB. Check free disk first.

```powershell
py -c "from huggingface_hub import snapshot_download as d; print(d('HuggingFaceTB/SmolVLM2-2.2B-Instruct')); print(d('OpenGVLab/InternVL3-2B-hf'))"
py -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen2.5-VL-7B-Instruct'))"
```

## 3. Dry-run load of each model

Loads the model, renders and tokenises one battery item, prints memory, unloads. No evaluation.

```powershell
cd ladder
py screen_d1.py --model qwen25vl_3b --dry-run
py screen_d1.py --model smolvlm2_2b --dry-run
py screen_d1.py --model internvl3_2b --dry-run
py screen_d1.py --model qwen25vl_7b --dry-run
py screen_d1.py --model qwen25vl_7b_nf4 --dry-run
```

Read these lines for each model: `answer-token ids` (every label must have ids), `rendered prompt`, `processor output shapes`,
`prompt tokens incl. image tokens` (SmolVLM2 and InternVL3 should be near Qwen's, not several times larger; if they are, the
`call_kw` tiling flag in the registry did not take effect), and `DRY RUN OK ... GiB allocated`.

## 4. Control: Qwen2.5-VL-3B on the same 200 items

```powershell
py screen_d1.py --model qwen25vl_3b
```

The first run writes `outputs\screen_d1\uids_200_seed0.json`; every later run must reproduce it exactly or stops.

Sanity range for the control (full-battery base: accuracy 0.6618, mean confidence 0.728, parseable above 0.99):
`acc_strict` roughly 0.60 to 0.72 (200 items, standard error about 0.034), `mean_constrained_conf` roughly 0.68 to 0.78,
`parseable_rate` at or above 0.99. If the control is outside this, stop: it is a harness problem, not a model result.

## 5. The candidates

```powershell
py screen_d1.py --model smolvlm2_2b
py screen_d1.py --model internvl3_2b
py screen_d1.py --model qwen25vl_7b
py screen_d1.py --model qwen25vl_7b_nf4
```

Qwen2.5-VL-7B: peers in the lab report running it in this same 16 GB setup. That is not verified in the repository, and the
arithmetic does not fit bf16: about 8.29 billion parameters at 2 bytes is about 15.4 GiB of weights on a card with about
15.9 GiB. So if `qwen25vl_7b` runs out of memory, that is a configuration finding to report, not a reason to drop the model.
Ask the peers which dtype, quantisation or offload they used. `qwen25vl_7b_nf4` is the same weights in 4-bit through
bitsandbytes (already in `requirements-lock.txt`) and is there to answer that question. An out-of-memory run still writes a
`summary.json` with `status` naming the stage.

## 6. LoRA smoke test (20 steps, batch 1, gradient checkpointing)

Run it for every model that passed step 5, and for the 7B entry that loaded.

```powershell
py smoke_lora_d1.py --model smolvlm2_2b
py smoke_lora_d1.py --model internvl3_2b
py smoke_lora_d1.py --model qwen25vl_7b_nf4 --budget-gib 14.5
```

The default budget is the plan's 10.5 GiB for models up to 3B; 14.5 is the plan's figure for 4B and is used for 7B only because
no 7B budget exists. The script reuses the pilot's `wrap_lora` and swaps in a language-tower-only target filter at run time
(the pilot's own filter only excludes names containing `visual`, so on SmolVLM2 and InternVL3 it would also hit the vision
tower). It prints how many targets were kept and fails if any trainable parameter sits outside the language tower.

This test shows that LoRA fits and trains for a few steps. It does not show that the repository's training pipeline supports
the model: `pilot/src/common.py` and `ladder/config.py` are Qwen-3B-only, so every candidate still needs integration work.

## 7. Paste back

Paste, per model, the `PASTE:` and `gate readout:` console lines from step 4 and 5 and the `PASTE:` line from step 6. The full
files are in `ladder\outputs\screen_d1\<model>_200_seed0\` (`summary.json`, `per_item.csv`) and `ladder\outputs\screen_d1\smoke_<model>.json`.
They are untracked; do not commit them unless you want to.

```
model            | status | parseable | mean conf (parse / all) | acc_strict | acc_constr | prior | chance | smoke: peak GiB / loss first -> last / LM-only
qwen25vl_3b      |        |           |                         |            |            |       |        |
smolvlm2_2b      |        |           |                         |            |            |       |        |
internvl3_2b     |        |           |                         |            |            |       |        |
qwen25vl_7b      |        |           |                         |            |            |       |        |
qwen25vl_7b_nf4  |        |           |                         |            |            |       |        |
```

## 8. If something fails

| What you see | What it means | What to do |
|---|---|---|
| `num2words` in an ImportError (SmolVLM2) | SmolVLM2's processor needs a package that is not in `requirements-lock.txt` | Stop. It is a new dependency and your call; paste the traceback |
| unexpected keyword `do_image_splitting` or `crop_to_patches` | The tiling flag has a different name in transformers 5.9 | Paste the traceback; the flag lives in `call_kw` in `e0_medvlm/e0/config.py` |
| `answer label has no token id` | The tokenizer splits yes/no differently | Paste the printed `answer-token ids` |
| `generation prompt is not a prefix` (smoke) | Chat template differs between prompt-only and prompt-plus-answer | Paste both strings from the assertion |
| `no language-model LoRA targets left` (smoke) | Module names differ from the expected Llama/Qwen style | Paste the first 20 Linear module names |
| bitsandbytes or kernel error on the NF4 entry | Possible Blackwell (sm_120) support problem | Paste it; the plan lists an open issue of this kind |
| `summary.json exists` | A result for this model and n is already there | Add `--overwrite` only if you mean it |
| uids file `differs from the deterministic draw` | The battery or the subset rule changed | Stop and find out why; do not overwrite the file |
