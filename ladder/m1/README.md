# m1: the T4 / M1 margin-penalty package

Read this before touching anything. It is written for a coding agent: it says what each file is for, how the files link,
what must not change, and where to look when something breaks.

## What it does

M1 trains Qwen2.5-VL-3B with LoRA using `CE + weight * penalty`. The penalty is a one-sided squared hinge on the
class-level margin at the answer position: it fires only when the student is MORE confident than the frozen base, as
measured by the same class masses the evaluation's `conf_norm` reads.

    m       = logsumexp(z[gold class]) - max over competing classes of logsumexp(z[class])      (raw logits z)
    penalty = sum over answer rows of max(0, m_student - m_base)^2 / n_supervised_tokens
    loss    = CE + weight * penalty

Every definition above was fixed in `ladder/PREREG_NOTE_M1_class_margin.md`. Do not change a definition in
code without a new dated note.

## File map

```
ladder/
  train_margin.py        ENTRY POINT. CLI, runs train_rung.py, writes the train.json block, runs eval_rung.py.
  PREREG_NOTE_M1_class_margin.md
  m1/
    classes.py           tokenizer -> label classes (AnswerSpace).             imports: torch
    margin.py            margin maths, answer rows, penalty_term.              imports: torch, numpy
    hook.py              forward hook, stats, dropout guard, install_margin.   imports: margin, classes
    report.py            train.json block, source hash, sanity checks.         imports: stdlib only
    t3.py                exact T3-0 cap statistics (analysis, not training).   imports: margin
    weight.py            matched lambda for the pre-registered weight.         imports: numpy
    legacy.py            old names from the previous train_margin.py. UNUSED.  imports: stdlib only
    __init__.py          re-exports the public names
    tests/               one test file per module + fakes.py (shared fakes)
analysis_code/
  memorization_to_t3.py  standalone CSV converter + zero-GPU cap screen (no dependency on m1)
  test_memorization_to_t3.py
```

Import graph (arrow = "imports"):

```
train_margin.py -> m1.hook -> m1.margin
                          -> m1.classes
train_margin.py -> m1.report
train_margin.py -> m1.legacy, m1.margin   (re-exported so old imports of the old names keep working)
m1.t3 -> m1.margin          m1.weight (standalone)
```

`margin.py` never imports `classes.py`: it receives an `AnswerSpace` from the caller and only calls its methods
(`label_of`, `others`, `ids_tensor`, `answer_len`, `end_id`). Keep it that way so the maths stays testable with a fake space.

## Data flow at training time

1. `train_margin.main()` parses the CLI, then calls `hook.install_margin(...)`.
2. `install_margin` builds the `AnswerSpace` from the tokenizer (`classes.build_answer_space`) and replaces
   `pilot_cli.wrap_lora`. The pilot's `cmd_train` looks `wrap_lora` up as a module global at call time, so the patch takes effect.
3. When `cmd_train` calls `wrap_lora`, the patched version wraps the returned PeftModel's `forward` with
   `hook.make_forward`. It also runs `active_base_dropout` (expected: none).
4. Each training micro-step (batch size 1, `labels` passed as a keyword): student forward -> teacher forward
   (`torch.no_grad()`, adapter disabled) -> `margin.penalty_term` -> `out.loss += weight * penalty` -> `hook.record` updates stats.
5. After training, `train_margin.main()` writes `report.margin_block(...)` into `train.json` under `"margin"`, then runs the checks
   and (unless `--skip-eval`) `eval_rung.py`.

## Contracts that must not break

- **CLI:** `--margin-weight`, `--tokenizer`, `--mc-letters`, `--skip-eval`, plus whatever `config.setup` adds
  (`--config`, `--set`, `--rung`, `--seed`, `--keep-adapter`). Default weight is `DEFAULT_WEIGHT = 0.10` in `train_margin.py`.
  A queue config that passes `--margin-weight` explicitly overrides it. Check `queue_T4.json` and `make_t_configs.py`.
- **train.json `margin` block:** the keys `kind`, `weight`, `teacher`, `n_answer_rows`, `mean_penalty`, `mean_margin_gap`,
  `script_sha256` are read downstream. `script_sha256` covers `train_margin.py` and every `m1/*.py`.
- **Answer row:** supervised span exactly `[answer token, <|im_end|>]` and the answer token in a label class. Anything else gets CE only.
- **Same denominator as the anchor:** `n_supervised_tokens` = the HF CE denominator = the anchor's `F.kl_div(..., "batchmean")` denominator.
- **Teacher = adapter off, recomputed every step.** Training mode, unless base dropout is found; then eval mode with exact flag restore.
- **Classes = the evaluation's classes** (`Runner._label_ids` in `e0_medvlm/e0/model.py`). If that function changes, change `classes.label_ids`.

## Commands (PowerShell, from `E:\medical-vlm-hallucination\ladder`)

```
py -m pytest m1/tests -q                                  # 36 tests, CPU only, no GPU, no transformers
py -m pytest ..\analysis_code -q                          # converter tests
py train_margin.py --config configs/distill_smoke.json --rung M1SMOKE --seed 0 --set epochs=1 --skip-eval   # smoke run
py train_margin.py --config configs/T4_m1.json --rung M1 --seed 0                                         # real run
```

## Before the first real run

1. Smoke run, then open the rung's `train.json`: `margin.n_answer_rows` must equal `epochs * (number of yes/no items in the draw)`;
   `answer_rows_by_label` must contain only `yes` / `no`; `skipped_first_tokens_top10` must hold no yes/no variant.
2. Confirm the weight: `weight.matched_lambda(p_cls_base, p_oth_base)` from the per-item base class masses
   (`t3.answer_position_stats`). Use BOTH masses. The pinned value is 0.10.
3. File the dated note only if no M1 run exists yet.
4. Delete `analysis_code/train_margin.py` (the runner uses `ladder/train_margin.py`) and the earlier single-file
   `answer_position.py` / `test_answer_position.py` if they were copied in: this package replaces them.

## Where to look when something breaks

| Symptom | Look at |
|---|---|
| `no answer row got the penalty` | `margin.find_answer_rows` (is `labels` passed as a keyword? does the span end in `<|im_end|>`?), `space.end_id` |
| `single-token answers [...] matched no class` | `classes.label_ids`: a casing or leading-space variant is missing for that tokenizer |
| `n_answer_rows` != epochs x yes/no items | `train.json` -> `skipped` and `skipped_first_tokens_top10` |
| `mean_margin_gap` stays <= 0 | the student is not sharper than the base; the penalty is inactive, which is fine |
| loss jumps or NaN | `weight` too high or fp16 overflow: inspect `mean_penalty`; the margin uses `.float()` logits |
| `dropout is live in the base path` / `teacher_in_eval_mode: true` | `hook.active_base_dropout`; expected none for Qwen2.5-VL |
| `token id N belongs to both ...` | two labels share an id: check `--mc-letters` for letters that differ only by case |
| OOM | the teacher forward holds a second set of logits; reduce visual tokens, not the code |
| old test imports `other_answers` / `build_valid_sets` | they now live in `m1/legacy.py` and are re-exported by `train_margin.py` |

## What is verified, and what is not

Verified (CPU, torch 2.15, Python 3.12): 36 package tests, 4 converter tests; the shipped loss settles where the handoff
computed (0.599 and 0.319 at lambda 1); 19 deliberate code breakages were each caught by a test.
Not verified: anything on the real Qwen2.5-VL / PEFT / your `config` module, `main()` end to end, Python 3.14.6 + torch 2.11.
The tests use a fake tokenizer and a fake PEFT model.

## Not in this package

The loop that evaluates adapters on the training collate for the exact T3-0 numbers (it needs `ladder/train_distill.py`'s
dataloader; `t3.answer_position_stats` is the function it should call), the retrain configs and queue, and the `check_retrain.py` extension.
