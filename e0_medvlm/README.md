# e0_medvlm

E0 on the frozen **MM-VisHal-strict v1** battery: a stock model, no fine-tuning, greedy answers plus
three confidence instruments. The battery is 3,471 items on 493 images from SLAKE and VQA-RAD, pinned
to MedHEval commit `7f7d980e`. The point is the Gemma-3-4B-it vs MedGemma-4B-it matched pair;
Qwen2.5-VL-3B also runs through the same code.

## Layout

```
e0/                      the package; each file has one job
  config.py              config fields, frozen constants (commit, hash, E0_RULE), model registry, paths
  cli.py                 --config file.json --set key=value, shared by every script
  parsers.py             text -> answer / confidence               (pure)
  metrics.py             ECE, Brier, AUROC, confident-wrong, clustered bootstrap   (pure)
  battery.py             build + freeze + reload the battery        (needs git for the clone)
  images.py              find / fetch / hash images
  model.py               dtype choice, loading, greedy / consistency / verbalised, smoke test, NaN locator   (GPU)
  passes.py              resume-safe JSONL passes
  report.py              predictions.csv, tables, figures, instrument comparison   (no GPU)
  paired.py              base vs medical comparison with a dtype / battery guard
  stage.py               loads the verified battery + image paths for later stages
scripts/                 one script per stage, each runnable on its own
configs/                 one per model, plus smoke_only.json
tests/                   offline tests
data/                    raw downloads, shared by every model (git-ignored, recreated if deleted)
  MedHEval/              the pinned benchmark repo
  slake/                 SLAKE images
  vqarad/                VQA-RAD images
outputs/                 results only (git-ignored)
  e0/battery_*.json      the frozen battery, shared by every model
  e0/image_paths.json    resolved image locations
  e0/<model>/            per-model: jsonl passes, predictions.csv, report_*.csv, PNGs, run_info.json
```

One battery, one set of images, one result folder per model. `scripts/03_find_images.py` walks
`data/slake` and `data/vqarad` automatically, so no per-model image config is needed.

## Stages

| # | script | GPU | what it does | writes |
|---|---|---|---|---|
| 0 | `00_deps.py` | no | install transformers >= 4.50, drop an incompatible torchao | `requirements.lock.txt` |
| 1 | `01_selftest.py` | no | offline tests | |
| 2 | `02_build_battery.py` | no | clone MedHEval at the pinned commit, build, **stop if the hash differs** | `e0/battery_*.json` |
| 3 | `03_find_images.py` | no | find images, fetch SLAKE, fail if any missing, hash | `e0/image_paths.json`, `battery_images.json` |
| 4 | `04_smoke_test.py` | yes | load the model and check 24 items (fastest way to debug dtype / NaN) | |
| 5 | `05_run_passes.py` | yes | smoke test, then greedy / consistency / verbalised, **resume-safe** | `e0/<model>/*.jsonl`, `run_info.json` |
| 6 | `06_report.py` | no | tables, figures, instruments on the same C1k items, yes-bias, scoring gap | `predictions.csv`, `report_*.csv`, PNGs |
| 7 | `07_paired.py` | no | base vs medical, paired, image-clustered CIs | `e0/paired_*.csv/png` |
| 8 | `08_package.py` | no | zip the run folder | `e0_<model>.zip` |

Stages hand over through files under `outputs/e0/`, so you can rerun just the one that broke.
Stage 4 is a debugging tool; stage 5 runs the same smoke test first and skips it with `--skip-smoke`.

## Run it

```bash
# everything, in order
python scripts/run_all.py --config configs/gemma3_4b_it.json

# resume from a later stage
python scripts/run_all.py --config configs/gemma3_4b_it.json --from 5 --to 6

# a single stage
python scripts/04_smoke_test.py --config configs/gemma3_4b_it.json
python scripts/07_paired.py --base gemma3_4b_it --med medgemma_4b_it
```

Needs a CUDA GPU, Python 3.11+ with torch installed, and internet on the first run. Gated models also
need a Hugging Face token in the environment:

```bash
export HF_TOKEN=hf_...
```

Results land in `outputs/e0/<model>/`.

## Config knobs

`--config configs/<model>.json`, then any of these with `--set key=value`:

`model` (gemma3_4b_it | medgemma_4b_it | qwen25vl_3b), `dtype` (auto | bf16 | fp16), `attn`
(sdpa | eager), `run_consistency`, `run_verbalised`, `n_samples`, `temperature`, `seed`,
`max_new_tokens`, `smoke_n`, `require_full_images`, `extra_image_roots`, `out_dir`, `medheval_dir`.

Decoding defaults match the pilot and the Qwen E0: greedy, 8 new tokens, repetition penalty 1.0,
raw logits.

## Running the pair

1. Gemma-3 run, then `--config configs/medgemma_4b_it.json` with the **same dtype**. `dtype=auto`
   gives bf16 for both, because fp16 overflows into NaN logits on these models.
2. `07_paired.py` refuses to compare runs whose dtype or battery hash differ, and warns if the
   decoding config differs.

## Debugging

| symptom | where to look |
|---|---|
| "Battery differs from the frozen v1 definition" | `e0/battery.py` or the MedHEval checkout; never edit `EXPECT_ITEMS_SHA256` to make it pass |
| "Missing images" | `e0/images.py`; SLAKE goes in `data/slake`, VQA-RAD in `data/vqarad`, or set `extra_image_roots` |
| NaN logits / smoke test fails | `04_smoke_test.py`; the message names the cause and prints the first non-finite layers (`Runner.locate_nonfinite`) |
| unreadable answers | `e0/parsers.py` |
| the run stopped partway | rerun stage 5 with `--skip-smoke`; finished items are skipped |
| numbers look wrong | `e0/report.py`; `predictions.csv` has every item |

`E0_RULE` (in `e0/config.py`) is recorded in `run_info.json` but not computed; check the report
against it by hand. The MedHEval knowledge and context subsets need MIMIC credentialed data, so they
are not part of this project.

## Tests

`python -m pytest -q tests`. `tests/test_frozen_battery.py` rebuilds the real battery and checks the
hash when `MEDHEVAL_DIR` points at a clone checked out at the pinned commit; otherwise it is skipped.
