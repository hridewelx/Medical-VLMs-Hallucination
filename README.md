# Confident errors in fine-tuned medical vision-language models

Code and results for a pre-registered study of what medical fine-tuning does to a model's confidence.

We fine-tune Qwen2.5-VL-3B with LoRA and test every run on a frozen set of 3,471 closed-ended radiology questions. The main
metric is `cw@0.8`, the share of all answers that are wrong with confidence of at least 0.8.

- `cw@0.8` rises from 4.0% (base) to 10.3% after 500 items and to 23.5% when 100 items are repeated for ten epochs. Accuracy
  stays flat.
- The base model predicts these errors: a fine-tuned model makes the base's confident errors at its own share of confident
  answers.
- Restoring the base's share of confident answers, without labels, removes most of the rise.

Each claim, its source table and its status are in [ladder/CLAIMS.md](ladder/CLAIMS.md).

## How the study works

```mermaid
flowchart TD
    base["<b>Base model</b><br/>Qwen2.5-VL-3B"]
    pool["<b>Training pool</b><br/>SLAKE and<br/>PathVQA,<br/>test items<br/>removed"]
    runs["<b>Fine-tuned models</b><br/>100 to 10,000<br/>training items,<br/>1 to 10 epochs"]
    test["<b>One frozen test</b><br/>3,471 closed<br/>questions,<br/>493 images"]
    metric["<b>cw@0.8</b><br/>confident<br/>wrong answers"]
    predict["<b>Coverage transfer</b><br/>predicts them<br/>from the base<br/>model"]
    fix["<b>Coverage matching</b><br/>removes most<br/>of the rise,<br/>needs no labels"]

    base --> runs
    pool --> runs
    base --> test
    runs --> test
    test --> metric
    metric --> predict
    metric --> fix
```

The rise was tested again on three more models, on unexposed images and in open-ended answers.

## Why confident errors rise, and the fix

```mermaid
flowchart TD
    a["<b>Base model</b><br/>sure: 35%<br/>sure but wrong:<br/><b>4.0%</b>"]
    b["<b>Fine-tuned</b><br/>sure: 82%<br/>sure but wrong:<br/><b>23.5%</b>"]
    c["<b>After the fix</b><br/>sure: 35%<br/>sure but wrong:<br/><b>5.8%</b>"]

    a -- "100 items,<br/>ten epochs" --> b
    b -- "coverage<br/>matching" --> c

    classDef bad fill:#fde8e4,stroke:#c0392b,color:#1f2328
    class b bad
```

"Sure" means a confidence of at least 0.8. Fine-tuning makes the model sure of far more answers, but no better at telling right
from wrong. Coverage matching raises that threshold until the model is sure of as many answers as its base was.

Percentages are shares of all answers, averaged over five seeds (`ladder/outputs/cm/cm_exploratory_arms.csv`). In the
registered test, on eight other training settings, the fix removed 82 to 111% of the rise (`ladder/outputs/cm/cm_arms.csv`).

## Layout

| folder | content |
|---|---|
| `e0_medvlm/` | the frozen battery, model loading, confidence instruments, evaluation of the stock models |
| `ladder/` | fine-tuning arms, their evaluations and tables, and all pre-registration notes |
| `analysis_code/` | the later analyses: coverage transfer, coverage matching, sharpening, forecast, open-ended test |
| `pilot/` | the LoRA training loop every arm uses |

## Reproduce

Python 3.14 with `requirements-lock.txt`. The runs used one RTX 5070 Ti (16 GB, bf16). Tables need no GPU.

```
cd ladder && py reproduce_tables.py                 # rebuild every table from the committed predictions and compare
py analysis_code/ct_coverage_transfer.py            # coverage transfer
py analysis_code/cm_coverage_match.py               # coverage matching
py -m pytest -q analysis_code
cd ladder    && py -m pytest -q tests m1/tests
cd e0_medvlm && py -m pytest -q tests
```

Training commands are in [ladder/README.md](ladder/README.md).

## Data

SLAKE, VQA-RAD, PathVQA, MedHEval and OmniMedVQA are public. Images are not committed. MedVH is credentialed (PhysioNet): its
items and per-item results stay outside the repository, and only aggregate tables are committed. The two Gemma models need a
Hugging Face token.

## Run provenance

Each `train.json` records `pilot_src`, the SHA-256 prefixes of `pilot/src/cli.py` and `common.py` at training time, and some
record `script_sha256` for the training script. The comments in these files were shortened later, so compare the hashes with
the versions in git history (up to commit `2905f9f`), not with the current files. All 160 runs match a commit:

| `cli.py` | `common.py` | line endings | runs | first used for |
|---|---|---|---|---|
| `d62b907` | `52e5e90` | LF | 84 | ladder, control, composition, distillation |
| `d62b907` | `52e5e90` | CRLF | 10 | seeds 3 and 4 |
| `61245f1` | `61245f1` | CRLF | 23 | December arms (model-aware loader) |
| `ff63044` | `61245f1` | CRLF | 29 | `--save-epochs`, InternVL, Qwen3-VL |
| `b9bd613` | `61245f1` | CRLF | 7 | per-epoch loss logging |
| `b9bd613` | `f40d295` | CRLF | 7 | 4-bit loading for the 7B |

`--save-epochs` does not change training: `EP10` and its checkpointed replicate `EP10K` have equal losses, steps and
`cw@0.8` (25.24%).
