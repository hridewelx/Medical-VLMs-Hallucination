# e0_medvlm

Stock models on the frozen **MM-VisHal-strict v1** battery: greedy answers plus confidence
instruments, no fine-tuning. The battery is 3,471 items on 493 images from SLAKE and VQA-RAD, pinned
to MedHEval commit `7f7d980e`. Built for the Gemma-3-4B-it vs MedGemma-4B-it pair; Qwen2.5-VL-3B also
runs through the same code.

## Layout

```
e0/                      the package, one job per file
  config.py              config, frozen constants (commit, hash, E0_RULE), model registry, paths
  cli.py                 --config file.json --set key=value, shared by every script
  parsers.py             text -> answer / confidence               (pure)
  metrics.py             ECE, Brier, AUROC, confident-wrong, clustered bootstrap   (pure)
  battery.py             build + freeze + reload the battery        (needs git)
  images.py              find / fetch / hash images
  model.py               dtype, loading, greedy / consistency / verbalised, smoke test, NaN locator   (GPU)
  passes.py              resume-safe JSONL passes
  report.py              predictions.csv, tables, figures           (no GPU)
  paired.py              base vs medical, with a dtype / battery guard
  stage.py               loads the verified battery + image paths
scripts/                 one script per stage, each runnable alone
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

One battery, one set of images, one folder per model. `03_find_images.py` walks `data/slake` and
`data/vqarad` itself, so no per-model image config.

## Stages

| # | script | GPU | what | writes |
|---|---|---|---|---|
| 0 | `00_deps.py` | no | transformers >= 4.50, drop an incompatible torchao | `requirements.lock.txt` |
| 1 | `01_selftest.py` | no | offline tests | |
| 2 | `02_build_battery.py` | no | clone MedHEval at the pinned commit, build, **stop if the hash differs** | `battery_*.json` |
| 3 | `03_find_images.py` | no | find + hash images, fail if any missing | `image_paths.json`, `battery_images.json` |
| 4 | `04_smoke_test.py` | yes | load the model, check 24 items (dtype / NaN debugging) | |
| 5 | `05_run_passes.py` | yes | smoke test, then greedy / consistency / verbalised, **resume-safe** | `<model>/*.jsonl`, `run_info.json` |
| 6 | `06_report.py` | no | tables, figures, yes-bias, scoring gap | `predictions.csv`, `report_*.csv`, PNGs |
| 7 | `07_paired.py` | no | base vs medical, paired, image-clustered CIs | `paired_*.csv/png` |
| 8 | `08_package.py` | no | zip the run folder | `e0_<model>.zip` |

Stages hand over through `outputs/e0/`, so rerun only the broken one. Stage 5 runs the stage-4 smoke
test first; skip it with `--skip-smoke`.

## Run

```bash
# everything, in order
python scripts/run_all.py --config configs/gemma3_4b_it.json

# resume from a later stage
python scripts/run_all.py --config configs/gemma3_4b_it.json --from 5 --to 6

# one stage
python scripts/04_smoke_test.py --config configs/gemma3_4b_it.json
python scripts/07_paired.py --base gemma3_4b_it --med medgemma_4b_it
```

Needs: CUDA GPU, Python 3.11+, torch, internet on the first run. Gated models also need a HF token:

```bash
export HF_TOKEN=hf_...
```

Results land in `outputs/e0/<model>/`.

## Config

`--config configs/<model>.json`, then override anything with `--set key=value`:

- `model`: gemma3_4b_it | medgemma_4b_it | qwen25vl_3b
- `dtype`: auto | bf16 | fp16
- `attn`: sdpa | eager
- `run_consistency`, `run_verbalised`, `n_samples`, `temperature`, `seed`
- `max_new_tokens`, `smoke_n`, `require_full_images`
- `extra_image_roots`, `out_dir`, `medheval_dir`

Decoding defaults match the pilot: greedy, 8 new tokens, repetition penalty 1.0, raw logits.

## Pair

- Run both with the **same dtype**. `auto` gives bf16 for both, since fp16 overflows into NaN.
- `07_paired.py` refuses a pair whose dtype or battery hash differ, and warns if decoding differs.

## Debugging

| symptom | look at |
|---|---|
| "Battery differs from the frozen v1 definition" | `e0/battery.py`; never edit `EXPECT_ITEMS_SHA256` to make it pass |
| "Missing images" | `e0/images.py`; SLAKE in `data/slake`, VQA-RAD in `data/vqarad` |
| NaN logits / smoke fails | `04_smoke_test.py`, `Runner.locate_nonfinite` |
| unreadable answers | `e0/parsers.py` |
| run stopped partway | rerun stage 5 with `--skip-smoke` |
| numbers look wrong | `e0/report.py`; `predictions.csv` has every item |

## Caveats

From the three runs. Read these before quoting any number.

- **MedHEval-style scoring breaks on terse answers.** It splits on spaces, so MedGemma's `"No\n"`
  becomes `["No\n"]` and scores as "yes"; its mc matcher compares a bare letter against option text.
  MedGemma reads 0.701 strict but 0.416 MedHEval-style, and that gap is a parser artifact. **Quote
  strict.** The reverse also holds: on long hedged answers the MedHEval parser is the lenient one,
  so which is fair depends on the model's answer style, and that style difference is itself a
  finding worth reporting.
- **Consistency is model-dependent, not universally weak.** auroc 0.517 (Gemma) and 0.511
  (MedGemma) are near chance, but Qwen reaches 0.639 on the same items. An overconfident model
  gives the same answer five times, so there is nothing for agreement to rank; report consistency
  per model instead of trusting or dismissing it in general.
- **Format failures belong to the model, not the harness.** Gemma: 15% unreadable (`Possibly`, an
  organ name instead of a label). Do not tune the parser to accept them; report the number per model.
- **Report both accuracy numbers, not one.** Since the parsers read the two models unequally
  (format_ok 0.844 vs 0.982), the all-items accuracy gap (+0.170) mixes knowledge with answer style.
  On the items both models answered it is +0.087, which is the knowledge gap. `07_paired.py` prints
  both; quote them together.
- **dtype is forced.** Gemma overflows to NaN in fp16, so `auto` picks bf16 even without native
  support. Runs across dtypes are not comparable.
- **Consistency numbers are not comparable across the sampler change.** The two finished runs
  sampled all 5 answers from one RNG stream in a single batched `generate` call; `cons_item` now
  loops one sample per call with `seed + i`. Future runs give statistically equivalent but not
  item-identical samples, so a future run's consistency column must not be diffed against the two
  committed ones.

`E0_RULE` is saved in `run_info.json` but not computed; check reports against it by hand. The MedHEval
knowledge and context subsets need MIMIC credentialed data, so they are out of scope here.

## Tests

`python -m pytest -q tests`. `test_frozen_battery.py` rebuilds the real battery and checks the hash
when `MEDHEVAL_DIR` points at a clone at the pinned commit, otherwise it is skipped.
