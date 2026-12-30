# e0_medvlm

Evaluates stock models on the frozen battery: 3,471 closed-ended items on 493 images from SLAKE and VQA-RAD, taken from
MedHEval at commit `7f7d980e`. No fine-tuning.

The primary instrument is `conf_norm`, the probability of the constrained answer among the valid answer tokens, scored against
`correct_c`. `conf_first`, the first-token probability of the parsed answer, is secondary: it depends on answer format and is
undefined when the parse fails.

## Run

```bash
python scripts/run_all.py --config configs/gemma3_4b_it.json                  # all stages
python scripts/run_all.py --config configs/gemma3_4b_it.json --from 5 --to 6  # resume
python scripts/07_paired.py --base gemma3_4b_it --med medgemma_4b_it
python e0_paired_auroc.py                                                     # constrained pair, format decomposition
python -m pytest -q tests
```

| # | script | GPU | does |
|---|---|---|---|
| 0 | `00_deps.py` | no | checks package versions |
| 1 | `01_selftest.py` | no | offline tests |
| 2 | `02_build_battery.py` | no | builds the battery, stops if its hash differs |
| 3 | `03_find_images.py` | no | finds and hashes the images |
| 4 | `04_smoke_test.py` | yes | checks 24 items |
| 5 | `05_run_passes.py` | yes | greedy, consistency and verbalised passes, resume-safe |
| 6 | `06_report.py` | no | `predictions.csv`, tables, figures |
| 7 | `07_paired.py` | no | base against medical model; refuses different dtypes or batteries |
| 8 | `08_package.py` | no | zips the run folder |

Any config key can be overridden with `--set key=value` (see `e0/config.py`). Gated models need `HF_TOKEN`. Results go to
`outputs/e0/<model>/`; downloads go to `data/`, which is not tracked.

## Gemma-3-4B-it against MedGemma-4B-it

| model | format fail | AUROC, `conf_first` | AUROC, parsed only | AUROC, constrained | binary accuracy |
|---|---|---|---|---|---|
| Gemma-3-4B-it | 0.156 | 0.693 | 0.600 | 0.567 | 0.484 |
| MedGemma-4B-it | 0.018 | 0.645 | 0.628 | 0.596 | 0.692 |

- MedGemma ranks answers better on the constrained instrument: +0.028 [+0.002, +0.056]. Raw `conf_first` says the opposite
  (-0.048 [-0.072, -0.022]) because 15.6% of Gemma's answers cannot be parsed and get low confidence.
- Gemma's binary accuracy is below always answering "yes" (0.590).
- The accuracy gap is +0.170 on all items and +0.087 on items both models answered.

## Caveats

- 492 of the 493 images also appear in a public training split, so exposure during pretraining cannot be ruled out.
- Every item is tagged `visual_misinterpretation`, so error causes cannot be separated.
- MedHEval's own scoring misreads one-word answers: MedGemma scores 0.416 with it and 0.701 with the strict parser. Use strict.
- All runs use bf16, because Gemma overflows in fp16.
- `E0_RULE` is stored in `run_info.json` but not computed.
