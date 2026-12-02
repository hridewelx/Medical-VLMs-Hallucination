# Analysis code for the medical VLM confidence paper (steps 0, A, T)

Copy this folder into the repository root (next to `ladder/`) and run from the repository root.
Python packages: numpy, pandas, scipy, matplotlib, scikit-learn. A2 and A3 also need safetensors (and torch for bf16 adapters).

## Run order
1. `python analysis_code/step0_audit.py` — what exists on disk, GPU, retrain costs. Do this first.
2. `python analysis_code/a1_scale_vs_prior.py --arms R2 C DIST500`  (scale change or yes-shift)
3. `python analysis_code/a12_recalibration_floor.py --arms R2 C DIST500 --seeds 0 1 2` (recalibration floor; see below)
3b. `python analysis_code/a4_transitions.py`, `a5_a7_curves.py`, `a6_decomposition.py`, `a8_calibration_size.py`, `a9_direction_by_tag.py`, `a11_priors.py`
4. `python analysis_code/a2_update_norm.py --temps ladder/outputs/ladder/qwen25vl_3b/temperature_xfit_table.csv --run-col rung --t-col T_nll` (needs adapter weights on disk)
5. `python analysis_code/t3_cap_check.py ...` (needs predictions on the TRAINING items)
6. `python analysis_code/make_interpolated_adapters.py --ladder-dir ladder` then
   `python ladder/run_queue.py --jobs queue_A3.json --eval-only` (A3, needs C/R2 adapters)
7. `python analysis_code/make_t_configs.py` then, from the repository root,
   `python ladder/run_queue.py --jobs queue_T1.json --dry-run` (also `queue_T2.json`, `queue_T3.json`;
   GPU tests T1 to T3). The T4/M1 queue is `queue_T4.json` and uses `ladder/train_margin.py`.

Each script takes `--root` (run folders), `--base` (base predictions if not under `--root/R0`), `--arms`, `--seeds`, `--out`.

## What was tested
`pytest analysis_code/tests` passes (20 tests) on synthetic data: AUROC against scikit-learn, temperature recovery, the
decomposition identity, the cap formula against a numerical minimiser, the LoRA norm against the direct product, adapter
interpolation, label-smoothing target masses, and every analysis script end to end on fake run folders.
On 2 Dec the no-GPU scripts were also run on the real `predictions.csv` files; results are in
`analysis_code/RESULTS_step0_A1_A12.md`. A5 seed 0 reproduces the committed `primary_table.csv` cw values.

## What was NOT tested
- `train_labelsmooth.py` and `train_margin.py` (need torch, the GPU and the pilot code); their pure functions
  (target masses, margin penalty, other-answer sets) are tested, the training patches are not.
- `run_queue.py` on a real queue, and `make_interpolated_adapters.py` main (needs real adapter weights).
- `a2_update_norm.py` end to end: no adapter weights exist on disk (step 0), though its norm function is tested.

## Assumptions checked on 2 Dec
- `predictions.csv` columns match `common.REQUIRED`. Base predictions fall back to
  `e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv` (3,471 rows).
- Run-folder names: seed 1/2 add `s1`/`s2`, seeds 3/4 add `s3`/`s4`; the control is `C`, `C1`, `C2`, `C3`, `C4`.
  B500 and C500 live in `RADB500` and `RADC500`.
- `temperature_xfit_table.csv` uses `rung` (not `run`) and `T_nll`; pass `--run-col rung --t-col T_nll`.
- `train_pool.jsonl` uses `question` and `answer`; 19,987 records, 10,566 yes/no, pool yes-rate 0.550.
- `fit_temperature` is a reimplementation (single logit temperature, full sample). The committed values are cross-fitted, so expect close, not identical.
- The committed `train.json` files record bfloat16 and 0.50 to 1.17 s per example on an RTX 5070 Ti, so the bridge check in the plan is unnecessary.
