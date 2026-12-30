# analysis_code

Analyses that run on committed predictions, without a GPU. Run them from the repository root. Each registered analysis names
its note in `ladder/` in the first lines of the script.

| script | does |
|---|---|
| `ct_coverage_transfer.py` | coverage-transfer equation |
| `cm_coverage_match.py` | label-free coverage matching |
| `sw_swap_decomposition.py`, `sw_synthetic_check.py` | why coverage transfer holds; fixes at matched coverage |
| `k_sharpening.py` | sharpening model |
| `fc_driver.py`, `fc_forecast.py` | forecast before training |
| `d3_qwen7b.py`, `e1m_analysis.py` | 7B replication; unexposed images on the added models |
| `oe_analysis.py`, `oe_scoring_review.py` | open-ended test |
| `a1_scale_vs_prior.py` | rescaling or shift toward "yes" |
| `a12_recalibration_floor.py` | the part of the rise recalibration can remove |
| `a2_update_norm.py`, `a4_transitions.py`, `a5_a7_curves.py`, `a6_decomposition.py`, `a8_calibration_size.py`, `a9_direction_by_tag.py`, `a11_priors.py` | descriptive analyses |
| `t3_cap_check.py`, `memorization_to_t3.py`, `cap.py` | cap of the KL anchor |
| `make_t_configs.py`, `make_ls_queue.py`, `make_interpolated_adapters.py` | write configs, queues and interpolated adapters |

`common.py` loads the predictions. The `a*` scripts take `--root`, `--base`, `--arms`, `--seeds` and `--out`. Seeds 1 to 4 add
a suffix to the run name (`R2s1`), except for the control (`C`, `C1` to `C4`). B500 and C500 in the paper are the folders
`RADB500` and `RADC500`.

Results of steps 0, A1 and A12: `RESULTS_step0_A1_A12.md`. Tests: `py -m pytest -q analysis_code` (synthetic data only).
