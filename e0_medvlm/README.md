# e0_medvlm

Stock models on the frozen **MM-VisHal-strict v1** battery: greedy answers plus confidence
instruments, no fine-tuning. The battery is 3,471 items on 493 images from SLAKE and VQA-RAD, pinned
to MedHEval commit `7f7d980e`. Built for the Gemma-3-4B-it vs MedGemma-4B-it pair; Qwen2.5-VL-3B also
runs through the same code.

**Primary instrument: constrained confidence.** Headline numbers use `conf_norm` (probability of the
constrained answer among the valid answer tokens) against `correct_c` (constrained-answer
correctness). `conf_first` — the first-token probability of the strict parser's answer — is a
secondary, format-sensitive instrument: it is undefined when the strict parse fails, and on this
battery it partly measures whether the model answered in the expected shape. Every place below that
quotes `conf_first` says so.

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
  passes.py              resume-safe JSONL passes, per-pass elapsed seconds in run_info.json
  report.py              predictions.csv, tables, figures           (no GPU)
  paired.py              base vs medical, with a dtype / battery guard
  stage.py               loads the verified battery + image paths
e0_paired_auroc.py       format decomposition + constrained paired AUROC (no GPU)
scripts/                 one script per stage, each runnable alone
configs/                 one per model, plus smoke_only.json
tests/                   offline tests
data/                    raw downloads, shared by every model (git-ignored, recreated if deleted)
  MedHEval/              the pinned benchmark repo
  slake/                 SLAKE images
  vqarad/                VQA-RAD images
outputs/                 results only (tracked: predictions, tables, figures)
  e0/battery_*.json      the frozen battery, shared by every model
  e0/image_paths.json    resolved image locations
  e0/<model>/            per-model: jsonl passes, predictions.csv, report_*.csv, PNGs, run_info.json
  e0/format_decomposition.csv     per-model format split of token-prob AUROC
  e0/paired_auroc_table.csv       raw conf_first pair, kept for provenance (`both_mass_pos` equals
                                  `full`: no item has conf_first <= 0, so it excludes nothing)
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
| 7 | `07_paired.py` | no | base vs medical, paired, image-clustered CIs (raw `conf_first`) | `paired_*.csv/png` |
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

# constrained pair and format decomposition, from existing predictions
python e0_paired_auroc.py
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
  It reports the raw `conf_first` comparison.
- `e0_paired_auroc.py` reports the constrained comparison and decomposes the raw one by answer
  format. Use it for any claim about discrimination.

## What the pair shows

`format_decomposition.csv` and `paired_auroc_table.csv`, from the three completed runs:

| model | format fail | AUROC full | AUROC parsed-wrong | AUROC unparseable | AUROC constrained | binary acc |
|---|---|---|---|---|---|---|
| Gemma-3-4B-it | 0.156 | 0.693 | 0.600 | 0.880 | 0.567 | 0.484 |
| MedGemma-4B-it | 0.018 | 0.645 | 0.628 | 0.930 | 0.596 | 0.692 |
| MedGemma − Gemma | | | | | **+0.028** [+0.002, +0.056] | |

- **On the constrained instrument MedGemma ranks correct vs incorrect answers better** (+0.028,
  image-clustered 95% interval excludes zero). The same comparison on raw `conf_first` over all
  items says the opposite (−0.048 [−0.072, −0.022]).
- **The raw comparison is a format artifact.** Gemma leaves 15.6% of answers unparseable, and those
  answers get AUROC 0.880 against correct ones: confidence is tracking "did it answer in the
  expected shape", not correctness. On the 2,918 items both models parsed, the raw `conf_first`
  delta flips to +0.031 [+0.001, +0.062]. Three views agree on the direction once format is
  removed.
- **Gemma's binary accuracy is below the majority baseline.** 0.484 against 0.590 (59% of binary
  items are "yes"); MedGemma is 0.692. This is a stronger statement than the all-items accuracy gap
  (+0.170): on the dominant question type, Gemma is worse than always answering "yes".
- **The accuracy gap depends on the denominator.** +0.170 on all items mixes knowledge with answer
  style (`format_ok` 0.844 vs 0.982); +0.087 on items both answered is the knowledge gap. Quote
  both.

## Caveats

From the three runs. Read before quoting any number.

- **The battery is nearly all public training data.** 492 of 493 images match a public train split
  by exact or near-duplicate hash (dHash within 4 bits; the SLAKE near-matches were audited in
  `ladder/README.md`, 135 of 148 confirmed), so there is no unexposed control group and exposure
  can't be corrected for. The
  Gemma-vs-MedGemma gap may partly be exposure; MedGemma's training data isn't public, so nobody
  can check. Battery limitation, not a model one.
- **The battery does not separate error causes.** Every one of the 3,471 items carries
  `cause = visual_misinterpretation`; `subtype` is a question category (symptom, measurement,
  anatomy, radiology), not an error mechanism. Do not report "visual / knowledge / context" slices
  as if they were measured separately — they are not in this battery. The MedHEval knowledge and
  context subsets need MIMIC credentialed data, so they are out of scope here.
- **MedHEval-style scoring breaks on one-word answers.** MedGemma's `"No\n"` scores as "yes", so it
  reads 0.701 strict but 0.416 MedHEval-style. That gap is a parser artifact. Quote strict.
- **Consistency is near chance for both medical-pair models.** AUROC of the consistency instrument:
  Gemma 0.517, MedGemma 0.511, Qwen 0.639. An overconfident model gives the same answer five times,
  so there is nothing to rank.
- **Gemma's 15.6% unreadable answers are the model, not the harness.** Don't tune the parser to
  accept them; report the number. They are also why the raw `conf_first` pair is misleading.
- **dtype is forced, not chosen.** Gemma NaNs in fp16, so everything runs bf16. Don't compare
  across dtypes.
- **New consistency samples won't match the old ones item by item.** `cons_item` now loops one
  sample per call (`seed + i`) instead of one batched call. Statistically equivalent, not identical.

`E0_RULE` is saved in `run_info.json` but not computed; check reports against it by hand.

## Tests

`python -m pytest -q tests`. `test_frozen_battery.py` rebuilds the real battery and checks the hash
when `MEDHEVAL_DIR` points at a clone at the pinned commit, otherwise it is skipped.
