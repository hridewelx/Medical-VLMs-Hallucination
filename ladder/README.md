# ladder (R1 = 100, R2 = 500 examples, Qwen2.5-VL-3B, seed 0)

Fine-tune on a deduplicated public train pool, evaluate on the frozen MM-VisHal-strict v1 battery with E0's instruments.
Sits next to `pilot/` and `e0_medvlm/` in the repo; it imports both from where they live and copies nothing.

| script | GPU | does |
|---|---|---|
| `train_pool.py` | no | merge VQA-RAD / SLAKE / PathVQA train splits, dedup against the battery (pass 0 exact dups, pass 1 image hash, pass 2 question text), print counts per source and per pass, assert zero overlap after |
| `run_rung.py --rung R1` | yes | `train_rung.py` then `eval_rung.py`, each in its own process |
| `train_rung.py` | yes | first N items of the seeded pool order, trained with the **pilot's own `cmd_train`** (wrapped, not rewritten) |
| `eval_rung.py` | yes | `AdapterRunner` (E0's `Runner` + saved PEFT adapter), E0's passes and report on the frozen battery |
| `ladder_table.py` | no | R0 (from E0) + one row per rung into `outputs/ladder/qwen25vl_3b/ladder_table.csv` |

```
python train_pool.py   --config configs/ladder.json
python run_rung.py     --config configs/ladder.json --rung R1
python run_rung.py     --config configs/ladder.json --rung R2
python ladder_table.py --config configs/ladder.json
python run_rung.py     --config configs/smoke.json  --rung SMOKE     # 12 examples, 8 battery items (marked partial)
```

Defaults (`config.py`): `pilot_dir=../pilot`, `e0_dir=../e0_medvlm`, `e0_out=../e0_medvlm/outputs`, `out_dir=outputs`.
Optimizer settings are the pilot's and identical for every rung: 2 epochs, accum 16, lr 1e-4, rank 16 (alpha 32), seed 0,
per-epoch shuffle seed `seed+epoch` (inside the pilot's `cmd_train`). Only the number of examples changes.

Outputs: `outputs/ladder/pool/` (pool, images, `pool_report.json`) and `outputs/ladder/qwen25vl_3b/<rung>/`
(`train.json`, `adapter/`, `eval/` with E0's files, `pilot_work/`).

## How the pilot's `cmd_train` is reused
`cmd_train` loads VQA-RAD itself and writes to relative paths. `train_wrap.py` swaps `load_vqarad` for the pool subset during
the call and runs it inside `<rung>/pilot_work/`, then copies the adapter to `<rung>/adapter/`. If you change `cmd_train`'s
signature, data access (`len(ds)`, `ds[i]["image"/"question"/"answer"]`) or output paths, this wrapper is the place that breaks;
`train.json` records a fingerprint of `pilot/src/cli.py` and `common.py`.

## Guards
- The pool is refused if it was deduped against a battery whose hash is not the frozen one, or if `train_pool.jsonl` changed after it was written.
- Eval goes through E0's `load_inputs`, which re-verifies the battery hash; the item count and hash are printed.
- `eval_limit > 0` runs are marked `partial` and left out of the table.
- `AdapterRunner` refuses an adapter whose `lora_B` weights are all zero (it would silently reproduce R0).
- `ladder_table.py` refuses rows evaluated on different batteries and warns if dtype or GPU differ between R0 and a rung.

## Tests
`E0_OUT=<e0_medvlm/outputs> python -m pytest -q tests` (needs sibling `pilot/` and an E0 `battery_items.json`/`battery_subsets.json`).
Runs the pilot's cmd_train, PEFT save/reload, E0's Runner and report, and these scripts on a tiny random Qwen2.5-VL on CPU.
`python tests/demo_cpu_smoke.py` prints a 12-example run.
