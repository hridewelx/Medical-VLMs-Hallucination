# ladder (R1 = 100, R2 = 500 examples, Qwen2.5-VL-3B, seed 0)

Fine-tune on a deduplicated public train pool, evaluate on the frozen battery with E0's instruments.
Imports `pilot/` and `e0_medvlm/` from where they live, copies nothing.

| script | GPU | does |
|---|---|---|
| `train_pool.py` | no | merge the three train splits, dedup against the battery, print per-source counts |
| `run_rung.py --rung R1` | yes | `train_rung.py` then `eval_rung.py`, each its own process |
| `train_rung.py` | yes | first N pool items, trained with the pilot's own `cmd_train` (wrapped, not rewritten) |
| `eval_rung.py` | yes | `AdapterRunner` (E0's `Runner` + saved adapter), E0's passes and report |
| `ladder_table.py` | no | R0 plus one row per rung into `ladder_table.csv` |

```
python train_pool.py   --config configs/ladder.json
python run_rung.py     --config configs/ladder.json --rung R1
python run_rung.py     --config configs/ladder.json --rung R2
python ladder_table.py --config configs/ladder.json
python run_rung.py     --config configs/smoke.json  --rung SMOKE     # 12 examples, 8 items, marked partial
```

Optimizer settings are the pilot's, same for every rung: 2 epochs, accum 16, lr 1e-4, rank 16,
seed 0. Only the example count changes.

Outputs: `outputs/ladder/pool/` and `outputs/ladder/qwen25vl_3b/<rung>/` (`train.json`, `adapter/`,
`eval/`, `pilot_work/`).

## The pool

Audit trail in `pool_report.json`; the decisions behind it:

- **VQA-RAD is unusable here.** 5 of 1793 train items survive dedup. The dataset has 315 images and
  the battery holds 312 of them, so training on it means training on the eval set.
- **The near-match removals checked out.** 1473 SLAKE items were cut by the within-4-bits rule
  alone, and a 9x8 hash is weak, so those pairs were re-tested with 64x64 correlation: 135 real
  copies against 13 look-alikes. The strict policy stays; it costs 13 items. Verdicts in
  `outputs/adjudicate_slake.json`.
- **The mix is a chosen 10% SLAKE.** 10% of R4 is 1000 radiology items, about half the radiology
  pool, so R4 keeps headroom. This says how calibration scales at a fixed mix, not what radiology
  fine-tuning does; that needs fixed-N composition arms that don't exist yet.

Rungs are nested in size and per-source order: R1 sits inside R2 inside R3.

## Reusing the pilot's `cmd_train`

It loads VQA-RAD itself and writes to relative paths, so `train_wrap.py` swaps in the pool subset
for the call and runs it inside `<rung>/pilot_work/`, then copies the adapter out. If you change
`cmd_train`'s signature, data access, or output paths, the wrapper is what breaks; `train.json`
records a fingerprint of the two pilot files.

## Pre-registered readings (written before any rung ran)

The matched-steps control trains R1's 100 examples for 10 epochs (~63 steps, like R2). Three seeds
on R1, R2, and the control.

- **Control ≈ R2:** the effect tracks optimizer steps, not data. Reword the claim as training
  duration, not data scale.
- **Control ≈ R1, both well below R2:** data amount matters. This licenses "data scale".
- **Between:** report it as mixed.
- Caveat: 10 epochs on 100 items may overfit, so a control-R2 match could also be memorization.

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
