# D1 screen runbook (lab PC)

Everything below runs on the lab PC with `py`. Nothing here saves an adapter or changes committed outputs. Each command is a
fresh process, so a failed run leaves no GPU memory behind. The harness is `ladder/screen_d1.py`, the LoRA check is
`ladder/smoke_lora_d1.py`, and the decision is made in `ladder/D1_DECISION.md` after the numbers are pasted back.

This file lives in `ladder/` and not in `docs/` because `docs/` is in `.gitignore`.

## 1. Get the branch

The screen ran on a `d1-screen` branch that has since been rebased into `main`; the branch is no longer on the remote, so the checkout is `main`.

```powershell
cd E:\medical-vlm-hallucination
git status -sb
git switch main
git pull --ff-only
git log --oneline -4
py -m pytest ladder\tests\test_screen_d1.py -q
```

Expect a clean tree apart from your known untracked scratch files, and `5 passed` from pytest (the helpers only, no GPU).

## 2. Download the two candidates

Qwen2.5-VL-3B is already cached. InternVL3.5-2B is about 4.7 GB and Qwen3-VL-2B about 4.5 GB. Check free disk first.

```powershell
py -c "from huggingface_hub import snapshot_download as d; print(d('OpenGVLab/InternVL3_5-2B-HF')); print(d('Qwen/Qwen3-VL-2B-Instruct'))"
```

SmolVLM2-2.2B and Ministral-3-3B are not downloaded: they need packages that are not in `requirements-lock.txt`, and the
decision is to screen the two candidates above first.

## 3. Dry-run load of each model

Loads the model, renders and tokenises one battery item, prints memory, unloads. No evaluation.

```powershell
cd ladder
py screen_d1.py --model qwen25vl_3b --dry-run
py screen_d1.py --model internvl35_2b --dry-run
py screen_d1.py --model qwen3vl_2b --dry-run
```

Read these lines for each model: `answer-token ids` (every label must have ids), `rendered prompt`, `processor output shapes`,
`prompt tokens incl. image tokens`, and `DRY RUN OK ... GiB allocated`. The ids are vocabulary-specific: these Qwen-style
tokenizers may print the same ids as the control, but a difference is not a failure, while a label with no ids is. The control
printed 296 tokens; on this machine InternVL3.5-2B printed 286 and Qwen3-VL-2B 285. A candidate several times above the control
means the `call_kw` tiling flag in the registry did not take effect. InternVL3.5-2B's template has no system block, so its
rendered prompt starts at `<|im_start|>user`; that is expected, not an error.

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
py screen_d1.py --model internvl35_2b
py screen_d1.py --model qwen3vl_2b
```

Qwen2.5-VL-7B and its NF4 entry stay in the registry but are not part of this screen order; they are a scale probe, not a
second family. The NF4 key is refused by both loaders (quantization is not implemented, so it would silently load
full-precision weights). The bf16 key is expected to exhaust this card: about 8.29 billion parameters at 2 bytes is about
15.4 GiB of weights against about 16 GiB total on the RTX 5070 Ti, so run it by key only to confirm that. An out-of-memory
run still writes a `summary.json` with `status` naming the stage.

## 6. LoRA smoke test (20 steps, batch 1, gradient checkpointing)

Run it for every model that passed step 5.

```powershell
py smoke_lora_d1.py --model internvl35_2b
py smoke_lora_d1.py --model qwen3vl_2b
```

The default budget is the plan's 10.5 GiB for models up to 3B. The script reuses the pilot's `wrap_lora`; the pilot's
`lm_lora_targets` already selects language-tower modules by prefix, and the smoke applies an extra vision-name-fragment
filter on top. It prints how many targets were kept and fails if any trainable parameter sits outside the language tower.
On this machine both candidates kept 196 language-model targets and excluded 72 vision-side modules.

This test shows that LoRA fits and trains for a few steps on the script's own smoke batches (E0/ScreenRunner loader,
smoke-local masking that keeps the template's trailing newline). It does not exercise the production training path.
After the model-aware patch, `pilot/src/common.py` `load_base`/`build_inputs` support non-Qwen models and
`ladder/config.py` validates the model key up front, but the production loader and masking still need one GPU dry run per
model (d2_kind, image-token count, supervised span) before D2 training. Offline CPU coverage of the masking, the target
selection, and the label-smoothing wiring is in `ladder/tests/test_d2_wiring.py`.

## 7. Paste back

Paste, per model, the `PASTE:` and `gate readout:` console lines from step 4 and 5 and the `PASTE:` line from step 6. The full
files are in `ladder\outputs\screen_d1\<model>_200_seed0\` (`summary.json`, `per_item.csv`) and
`ladder\outputs\screen_d1\smoke_<model>.json`. They are committed under `ladder/outputs/screen_d1/`.

```
model            | status | parseable | mean conf (parse / all) | acc_strict | acc_constr | prior | chance | smoke: peak GiB / loss first -> last / LM-only
qwen25vl_3b      |        |           |                         |            |            |       |        |
internvl35_2b    |        |           |                         |            |            |       |        |
qwen3vl_2b       |        |           |                         |            |            |       |        |
```

## 8. If something fails

| What you see | What it means | What to do |
|---|---|---|
| an ImportError for `num2words` (SmolVLM2 only) | That processor needs a package that is not in `requirements-lock.txt` | Stop. It is a new dependency and the author's call; paste the traceback |
| unexpected keyword `crop_to_patches`, `size` or `do_image_splitting` | The tiling flag has a different name in transformers 5.9 | Paste the traceback; the flag lives in `call_kw` in `e0_medvlm/e0/config.py` |
| `answer label has no token id` | The tokenizer splits yes/no differently | Paste the printed `answer-token ids` |
| `generation prompt is not a prefix` (smoke) | Chat template differs between prompt-only and prompt-plus-answer | Paste both strings from the assertion |
| `no language-model LoRA targets left` (smoke) | Module names differ from the expected Llama/Qwen style | Paste the first 20 Linear module names |
| bitsandbytes or kernel error on the NF4 entry | Possible Blackwell (sm_120) support problem | Paste it; the plan lists an open issue of this kind |
| `summary.json exists` | A result for this model and n is already there | Add `--overwrite` only if you mean it |
| uids file `differs from the deterministic draw` | The battery or the subset rule changed | Stop and find out why; do not overwrite the file |
