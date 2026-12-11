# Medical VLM Hallucination

A local study of whether medical fine-tuning damages a vision-language model's calibration, or
whether it just narrows what the model has seen. Both halves are under test: the stock-model
comparison and my own fine-tuning ladder. Error slices are by eval source (SLAKE / VQA-RAD) and
answer direction (false-yes / false-no); the frozen battery tags every item as
`visual_misinterpretation`, so visual, knowledge and context causes are not separated.

Everything here runs on one local GPU (RTX 5070 Ti, 16 GB, native bf16). Nothing needs a cloud
platform: models and datasets come from Hugging Face, the benchmark repo from GitHub.

## What is here

| folder | what it holds | state |
|---|---|---|
| `pilot/` | Qwen2.5-VL-3B + LoRA on VQA-RAD. Answers "does it fit, how fast, does the eval code work". | done, passed |
| `e0_medvlm/` | E0: stock models over the frozen MedHEval MM-VisHal battery, no fine-tuning. Accuracy plus four confidence instruments, and a paired base vs medical comparison. | three runs done (Gemma, MedGemma, Qwen), paired done: medical fine-tuning raises accuracy, but ECE alone is not the right read (see `e0_medvlm/README.md` caveats) |
| `ladder/` | My own fine-tuning at three sizes plus a matched-steps control and two composition/scale arms on Qwen2.5-VL-3B, evaluated on the same frozen battery. | 16 of 16 runs done: fine-tuning shifts the confidence level, and the shift grows with revisits and optimizer steps together; no AUROC change is resolvable at three seeds; an S1000 train-vs-held-out check finds no memorization-driven confidence gap (C, the largest shift, cannot be tested this way, and R2's smaller match is not null on confidence) |

All three folders have their own README with the commands; read that first. `notebooks/`, `docs/` and
`related_papers/` are local working folders and are not tracked.

## How the projects fit together

```
pilot            small public data (VQA-RAD, 100 train / 200 eval)
                 proves the harness: memory, speed, parsers, calibration metrics

e0_medvlm        the real measurement on a frozen public battery (3,471 items)
                 greedy decoding + token probability + consistency + verbalised confidence
                 07_paired.py compares a base model with its medical fine-tune

ladder           my own fine-tuning arm, same frozen battery, same instruments
                 R1 (100 items) / R2 (500) plus a control matched on optimizer steps
                 S500 (SLAKE-only) / S1000 (double data, one epoch)
                 temperature_xfit.py (cross-fitted logit scaling) separates a confidence shift
                 from a discrimination loss
                 an S1000 train-vs-held-out check finds no memorization-driven confidence gap

later            E1/E2 on credentialed data (MedVH, MIMIC), once the access agreements are signed
                 the study question itself is answered there
```

The pilot's fixed choices carry into E0 and beyond, so runs stay comparable: greedy decoding, 8 new
tokens, repetition penalty 1.0, raw logits, LoRA on the language tower only, rank 16, seeds 0/1/2.

## Reading order

1. `pilot/README.md` for what a run produces and what the numbers do and do not mean
2. `e0_medvlm/README.md` for the full E0 pipeline and its caveats
3. `ladder/README.md` for the fine-tuning arm, including how to read its results
4. `docs/` for the research plan

## Data

Only public data is downloaded automatically: SLAKE and VQA-RAD images, the MedHEval benchmark repo,
and the open-weight models (Qwen2.5-VL-3B, Gemma-3-4B-it, MedGemma-4B-it; the two Gemma models are
gated on Hugging Face and need a token). Credentialed data (MIMIC-CXR, MIMIC-IV, MedVH) is not
touched by any code here and is left for later, after the data use agreements are in place.

## Provenance: `pilot_src` in `train.json`

Every `train.json` under `ladder/outputs/` records `pilot_src`: the first 16 hex characters of the SHA-256 of `pilot/src/cli.py`
and of `pilot/src/common.py`. It hashes the raw bytes of the files as they were on the machine that trained the run. A
line-ending change therefore moves it exactly as a code change does. Line endings in this repo are mixed (for example
`ladder/outputs/t3_cap_check_lam1.txt` is CRLF, while the committed Python files that were checked are LF), and a Windows
working tree can convert them depending on git's `core.autocrlf`. So `pilot_src` is not constant across the study, and it does
not track scientific changes alone. Two runs with different `pilot_src` may differ in code, in line endings, or in both, and the
files do not say which.

The table is read from the 96 `train.json` files in the committed tree (every `pilot_src` hit from a search of the GitLab mirror).
`unknown` means I cannot tell an edit from a line-ending change.

The causes in the last column were pinned afterwards, by hashing each committed blob of `pilot/src/cli.py` and
`pilot/src/common.py` twice: once as stored (LF) and once with the line endings rewound to CRLF. That reproduces every group
exactly, so the code content behind each fingerprint is known rather than inferred:

| group | blob it comes from | line endings |
|---|---|---|
| A | `d62b907` (R1) | LF |
| B | `d62b907`, same bytes as A | CRLF |
| C | `61245f1` (the D2 loader patch and its fix, `958eb61` + `61245f1`) | CRLF |
| D | `ff63044` (C plus the `--save-epochs` hunk) | CRLF |

So A and B are the same code and differ only in line endings, A to C is a real code change (the D2 loader patches), and C to D
is the `--save-epochs` edit with `common.py` untouched.

| group | `cli.py` | `common.py` | runs | arms | cause of the difference |
|---|---|---|---|---|---|
| A | `f4d6234de063de58` | `651b619a3df6b27c` | 57 | R1, R2, R3, R4 (seeds 0-2); the R2 and C `RT` retrains; C, C1, C2; S500, S1000, MIX500, PATH500, RADB500, RADC500, LRA500, LRB500 (seeds 0-2); DIST500 and DIST2000 (seeds 0-2); LSA (seeds 0-4); M1 seed 0 | none to compare against; this is the earliest fingerprint in the table |
| B | `2a1f37367b50addb` | `924b837cfcf37f42` | 10 | seeds 3 and 4 of R2, R3, C, DIST500 and DIST2000 (`R2s3`, `R2s4`, `R3s3`, `R3s4`, `C3`, `C4`, `DIST500s3`, `DIST500s4`, `DIST2000s3`, `DIST2000s4`) | line endings only: the same blob as A, checked out CRLF. LSA seeds 3 and 4 are in A, not B |
| C | `629e9f1aef2aeb5e` | `8bc95f766d96c581` | 23 | T1 (`DISTC`), T2 (`EP1`, `EP10`), T3 main (`DISTL025`, `DISTL05`, `DISTL2`, `DISTL4`), all seeds 0-2; M1 seeds 1 and 2 | the D2 loader patch and its fix (`958eb61`, `61245f1`), CRLF. M1 seed 0 is in A and M1 seeds 1 and 2 are in C, so one arm spans two fingerprints |
| D | `f5a31f65db5b8c8b` | `8bc95f766d96c581` | 6 | `EP10K`, `EP10Ks1`, `EP10Ks2`, `LSB`, `LSBs1`, `LSBs2` | the `--save-epochs` edit to `cli.py` (`ff63044`), CRLF. `common.py` is identical to C |

Old runs keep the fingerprint they were trained under. Nothing here rewrites them.

### `--save-epochs` adds no code that runs when it is absent

The option is the difference between C and D above. In `cmd_train`, `save_epochs` is an empty set unless a caller sets it, and the
only new statements sit under `if (ep + 1) in save_epochs and (ep + 1) < a.epochs`. They draw no random numbers and do not touch
the shuffle, the warmup, gradient clipping, LoRA wrapping or loss masking. The result dict gains a `checkpoints` key only when
something was saved, and the final adapter is saved where it always was. That is an argument from reading the code.

The check on real runs is the T2 replicates. For `EP10` and its checkpointed replicate `EP10K`, the committed `train.json` files
agree on first-epoch and last-epoch loss (1.5049 and 0.0075), on 5,000 micro-steps and 313 optimizer steps, on peak memory and on
the first draw ids. Seeds 1 and 2 agree the same way: `EP10s1` and `EP10Ks1` (1.4889 and 0.0050), `EP10s2` and `EP10Ks2` (1.4638
and 0.0165). Final cw@0.8 for seed 0 is 25.24% in both. Their `pilot_src` differs only in `cli.py` (`629e9f1aef2aeb5e` against
`f5a31f65db5b8c8b`), as it should.
