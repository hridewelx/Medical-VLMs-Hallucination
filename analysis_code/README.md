# Analysis code for the medical VLM confidence paper (steps 0, A, T)

Copy this folder into the repository root (next to `ladder/`) and run from the repository root.
Python packages: numpy, pandas, scipy, matplotlib, scikit-learn. A2 and A3 also need safetensors (and torch for bf16 adapters).

## Run order
1. `python analysis_code/step0_audit.py` — what exists on disk, GPU, retrain costs. Do this first.
2. `python analysis_code/a1_scale_vs_prior.py --arms R2 C DIST500`  (scale change or yes-shift)
3. `python analysis_code/a12_recalibration_floor.py --arms R2 C DIST500 --seeds 0 1 2` (recalibration floor; see below)
3b. `python analysis_code/a4_transitions.py`, `a5_a7_curves.py`, `a6_decomposition.py`, `a8_calibration_size.py`, `a9_direction_by_tag.py`, `a11_priors.py`
4. `python analysis_code/a2_update_norm.py --temps <temperature table csv>` (needs adapter weights on disk)
5. `python analysis_code/t3_cap_check.py ...` (needs predictions on the TRAINING items)
6. `python analysis_code/make_t_configs.py` then `python ladder/run_queue.py --jobs queue_T.json --dry-run` (GPU tests T1 to T3)

Each script takes `--root` (run folders), `--base` (base predictions if not under `--root/R0`), `--arms`, `--seeds`, `--out`.

## What was tested
`pytest analysis_code/tests` passes (18 tests) on SYNTHETIC data only: AUROC against scikit-learn, temperature recovery, the
decomposition identity, the cap formula against a numerical minimiser, the LoRA norm against the direct product, adapter
interpolation, label-smoothing target masses, and every analysis script end to end on fake run folders.

## What was NOT tested
- Any script on the real predictions.csv files (they were not available to the tool that wrote this).
- `train_labelsmooth.py` (needs torch, the GPU and the pilot code) and `make_interpolated_adapters.py` main (needs torch).
- `run_queue.py` on a real queue.

## Assumptions to check on day 1
- predictions.csv columns come from the header of ladder/.../R2/eval/predictions.csv. Base predictions are looked up at
  `<root>/R0/eval/predictions.csv`, then `e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv`.
- Run-folder names: seed 1 and 2 add `s1` and `s2`; the control is `C`, `C1`, `C2`; B500 and C500 live in `RADB500` and `RADC500`.
- The temperature CSV column names for a2 (use `--run-col`, `--t-col`) and the pool field names for a11 are unknown.
- `fit_temperature` is a reimplementation (single logit temperature, full sample). The committed values are cross-fitted, so expect close, not identical.
- Hint from the committed train.json: dtype bfloat16, 0.61 s per example, 10.43 GB reserved. That does not look like a T4. If the ladder
  runs came from your current card, the bridge check in the plan is unnecessary.
