# ladder

Fine-tune Qwen2.5-VL-3B on a deduplicated public pool and evaluate on the frozen battery with E0's
instruments. Three rung sizes plus a matched-steps control, seeds 0/1/2. Imports `pilot/` and
`e0_medvlm/` from where they live, copies nothing.

| script | GPU | does |
|---|---|---|
| `train_pool.py` | no | merge the three train splits, dedup against the battery, print per-source counts |
| `run_rung.py --rung R1` | yes | `train_rung.py` then `eval_rung.py`, each its own process |
| `train_rung.py` | yes | first N pool items, trained with the pilot's own `cmd_train` (wrapped, not rewritten) |
| `eval_rung.py` | yes | `AdapterRunner` (E0's `Runner` + saved adapter), E0's passes and report |
| `ladder_table.py` | no | R0 plus one row per rung into `ladder_table.csv` |
| `temperature.py` | no | fit one scalar per rung on half the images, report raw vs scaled ECE plus AUROC |

```
python train_pool.py     --config configs/ladder.json
python run_rung.py       --config configs/ladder.json --rung R1
python run_rung.py       --config configs/control.json --rung C     # matched-steps control
python ladder_table.py   --config configs/ladder_all.json
python temperature.py    --config configs/ladder_all.json
python run_rung.py       --config configs/smoke.json  --rung SMOKE      # 12 examples, marked partial
```

Optimizer settings are the pilot's, same for every rung: 2 epochs, accum 16, lr 1e-4, rank 16.
Only the example count (and for the control, the epochs) changes.

Outputs: `outputs/ladder/pool/` and `outputs/ladder/qwen25vl_3b/<rung>/` (`train.json`, `adapter/`,
`eval/`, `pilot_work/`). Delete `pilot_work/` and `adapter/adapter_model.safetensors` after each
run; they are duplicates worth about 230 MB.

## The pool

Audit trail in `pool_report.json`; the decisions behind it:

- **VQA-RAD is unusable here.** 5 of 1793 train items survive dedup. The dataset has 315 images and
  the battery holds 312 of them, so training on it means training on the eval set.
- **The near-match removals checked out.** 1473 SLAKE items were cut by the within-4-bits rule
  alone, and a 9x8 hash is weak, so those pairs were re-tested with 64x64 correlation: 135 real
  copies against 13 look-alikes. The strict policy stays; it costs 13 items. Verdicts in
  `outputs/adjudicate_slake.json`.
- **The mix is a chosen 10% SLAKE.** Every rung takes 10% of its items from SLAKE with the rest
  from PathVQA, so the mix does not drift as the rung grows. This is a statement about scale at a
  fixed mix, not about radiology fine-tuning; that needs fixed-N composition arms that don't
  exist yet.

Rungs are nested in size and per-source order, so the smaller rung is a prefix of the larger.

## Reusing the pilot's `cmd_train`

It loads VQA-RAD itself and writes to relative paths, so `train_wrap.py` swaps in the pool subset
for the call and runs it inside `<rung>/pilot_work/`, then copies the adapter out. If you change
`cmd_train`'s signature, data access, or output paths, the wrapper is what breaks; `train.json`
records a fingerprint of the two pilot files.

## The control

The control trains the same 100 items as R1 but for 10 epochs, which lands at the same ~63 optimizer
steps as R2. Without it, R1 vs R2 confounds data amount with training duration. Written down before
it ran:

- **Control ≈ R2:** the effect tracks steps. Reword the claim as training duration.
- **Control ≈ R1, both well below R2:** data amount matters, which licenses "data scale".
- **Between:** report it as mixed.

R2 and the control differ in more than steps though: the control also sees the same 100 items ten
times, so a match could be memorization as much as duration. Report each rung's final training
loss alongside (the control reaches 0.003, the rungs about 0.9).

## Reading the results

Raw ECE moves a lot across rungs, but ECE here is close to mean confidence minus accuracy, so a
confidence shift alone will move it. The three columns that separate level from discrimination:

- **AUROC** barely moves (0.70 to 0.72 across every rung), so confidence still separates right from
  wrong.
- **Temperature scaling** fits one scalar per rung on half the images and removes about 83% of the
  raw ECE spread across rungs.
- **Training loss** separates the memorized control (0.003) from the rungs (about 0.9).

So the reportable claim is that fine-tuning shifts the confidence level without harming
discrimination, and that the shift is fixable post hoc. ECE alone would have read as a threefold
degradation.

## Guards

- Pool refused unless deduped against the frozen battery hash, and `train_pool.jsonl` unchanged.
- Eval re-verifies the battery hash through E0's `load_inputs`.
- `eval_limit > 0` runs are marked `partial`, left out of the table.
- `AdapterRunner` refuses all-zero adapters (they would silently reproduce R0).
- `ladder_table.py` refuses rows from different batteries, warns on dtype/GPU mismatch vs R0.

## Tests

`E0_OUT=<e0_medvlm/outputs> python -m pytest -q tests` (needs sibling `pilot/` and an E0 battery).
Runs the pilot loop, PEFT save/reload, E0's Runner and report on a tiny random Qwen2.5-VL on CPU.
`python tests/demo_cpu_smoke.py` prints a 12-example run.
