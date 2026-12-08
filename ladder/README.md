# ladder

Fine-tune Qwen2.5-VL-3B on a deduplicated public pool and evaluate on the frozen battery with E0's
instruments. Fifteen arms at seeds 0/1/2: the scale ladder R1-R4, a matched-steps control C, two SLAKE-only
composition/scale arms (S500, S1000), stratified and concentrated 500-item arms (RADB500, RADC500), a learning-rate
control (LRA500, LRB500), base-anchored distillation arms at the 500- and 2,000-item rungs (DIST500, DIST2000) and
two source-mix arms (MIX500, PATH500):
45 fine-tuned runs plus R0, 46 evaluated runs in total. Twenty-four adapters (eight arms: R2-R4, C, LRA500, LRB500,
RADB500, RADC500), plus R0, are
evaluated on MedVH (see "MedVH" below). Imports `pilot/` and
`e0_medvlm/` from where they live, copies nothing. Claims and their status: `CLAIMS.md`.

**Primary instrument: constrained confidence.** Every headline number uses `conf_norm` (the
probability of the constrained answer among the valid answer tokens) scored against `correct_c`
(constrained-answer correctness). `conf_first` — the first-token probability of the strict parser's
answer — is a secondary, format-sensitive instrument: it is undefined when the strict parse fails
and it moves when the model changes answer shape rather than the confidence scale. `--instrument conf_first` on
the scripts below reproduces the secondary view for comparison; it is not the basis for any claim.

| script | GPU | does |
|---|---|---|
| `train_pool.py` | no | merge the three train splits, dedup against the battery, print per-source counts |
| `run_rung.py --rung R1` | yes | `train_rung.py` then `eval_rung.py`, each its own process |
| `train_rung.py` | yes | first N pool items, trained with the pilot's own `cmd_train` (wrapped, not rewritten) |
| `eval_rung.py` | yes | `AdapterRunner` (E0's `Runner` + saved adapter), E0's passes and report |
| `metrics_primary.py` | no | pure ECE / AUROC / confident-wrong / risk@coverage / temperature / transfer functions |
| `primary_table.py` | no | one row per run on the constrained instrument into `primary_table.csv` |
| `ladder_table.py` | no | R0 plus one row per rung into `ladder_table.csv` on the strict first-token instrument (`conf_first`, secondary; `primary_table.csv` is the headline); `--check` refuses a stale table |
| `temperature_xfit.py` | no | cross-fitted logit temperature scaling (NLL and ECE objectives, 100 image splits), plus an image-bootstrap interval on T |
| `temperature.py` | no | legacy `p/T` single-split fit, kept for provenance; superseded by `temperature_xfit.py` |
| `paired_stats.py` | no | paired run-vs-R0 AUROC, accuracy, risk@50% and cw@0.8, image bootstrap, seed t-intervals; the pooled estimate is exploratory only |
| `arms_table.py` | no | per-arm seed-0/mean summary, dose-response fit, realised composition, cw@0.8 splits |
| `composition_check.py` | no | reproduce each rung's draw, report draw and eval-side covariates |
| `build_memorization_sets.py` | no | reconstruct every draw, build the S1000 train and image-disjoint held-out sets, document S500's infeasibility |
| `run_memorization_eval.py --run R0\|S1000` | yes | greedy-only evaluation of the base model and the S1000 adapter on the two memorization sets |
| `memorization_table.py` | no | per-split metrics, train-minus-held-out gaps, and the difference-in-differences against R0 |
| `transplant_decomp.py` | no | confidence-transplant decomposition of each run's rise in cw@0.8 into confidence inflation and accuracy loss, image bootstrap, seed intervals, H1 checks -> `transplant_runs.csv`, `transplant_arms.csv` |
| `run_queue.py --jobs <file>` | yes | run a list of rung, draw, distillation or train-only jobs back to back; skips finished jobs; `STOP` file stops between jobs |
| `pool_metadata.py` | no | SLAKE modality/location sidecar for the pool (`slake_meta.csv`); pool hash untouched |
| `make_draw.py`, `train_draw.py` | no / yes | fixed-N draws from the SLAKE slice (natural, stratified, concentrated) and training from an explicit draw file (the balance arms) |
| `h2_contrast.py` | no | the pre-registered H2 contrast, concentrated minus stratified, paired by seed |
| `train_distill.py` | yes | base-anchored distillation: the pilot's own training plus a KL penalty to the adapter-disabled base; `pilot/src/cli.py` is not modified |
| `distill_contrast.py` | no | the pre-registered distillation contrast against plain LoRA |
| `mix_contrast.py` | no | the pre-registered source-mix contrast (PATH500 minus S500, paired by seed), the
four-level ordering and the decision. `distill_contrast.py` would also run on these arms, but its decision
lines are worded for the distillation prediction and would read backwards here |
| `check_retrain.py` | no | compare a retrained adapter's `train.json` fingerprint with the original (used for the six adapters whose weights were dropped) |
| `medvh_schema_check.py`, `inspect_medvh.py`, `medvh_items.py` | no | structure-only checks of the MedVH archive and the frozen item builder (text-free manifest) |
| `eval_medvh.py` | yes | greedy constrained evaluation of R0 or an adapter on the frozen MedVH items |
| `medvh_table.py` | no | MedVH aggregation and the pre-registered H3a/H3b tests |
| `claims_holm.py` | no | Holm correction over the fixed family of pre-registered tests -> `claims_holm.csv` |
| `make_figures.py` | no | the four figures in `outputs/figures/`, drawn only from committed aggregate tables |
| `reproduce_tables.py` | no | regenerate every CPU table, diff against the copy on disk, restore on mismatch |

```
python train_pool.py     --config configs/ladder.json
python run_rung.py       --config configs/ladder.json --rung R1
python run_rung.py       --config configs/control.json --rung C     # matched-steps control
python primary_table.py  --config configs/ladder_all.json
python arms_table.py     --config configs/ladder_all.json
python ladder_table.py   --config configs/ladder_all.json
# temperature_xfit.py and paired_stats.py: not hand-run from this block. Both need every arm run in
# --extra-rungs; a partial list silently rebuilds a smaller temperature table (16 rows instead of 40)
# and a smaller pooled estimate. reproduce_tables.py below passes the full list and is the source of
# truth for temperature_xfit_table.csv, paired_table.csv and pooled_table.csv.
python composition_check.py
python build_memorization_sets.py --config configs/scale_1000x1.json
python run_memorization_eval.py --config configs/scale_1000x1.json --run R0
python run_memorization_eval.py --config configs/scale_1000x1.json --run S1000
python memorization_table.py --config configs/ladder_all.json
python reproduce_tables.py          # exit 0 means every table is reproducible
python run_rung.py       --config configs/smoke.json --rung SMOKE   # 12 examples, marked partial
```

Optimizer settings are the pilot's, same for every rung: 2 epochs, accum 16, lr 1e-4, rank 16.
Only the example count (and for the control, the epochs) changes.

Python 3.14.6; exact package versions: `requirements-lock.txt`.
Paths recorded in `run_info.json` are local to the training machine.

Outputs: `outputs/ladder/pool/` and `outputs/ladder/qwen25vl_3b/<rung>/` (`train.json`, `adapter/`,
`eval/`, `pilot_work/`). Adapter weights are kept by default (~230 MB per run); `--no-keep-adapter`
drops `adapter/adapter_model.safetensors` after evaluation. `adapter_config.json` is always kept, so
a run can be identified and re-evaluated if the weights are restored.

## The pool

Audit trail in `pool_report.json`; the decisions behind it:

- **VQA-RAD is unusable here.** 5 of 1793 train items survive dedup. The dataset has 315 images and
  the battery holds 312 of them, so training on it means training on the eval set.
- **The near-match removals checked out.** 1473 SLAKE items (148 images) were cut by the
  within-4-bits rule alone, and a 9x8 hash is weak, so those image pairs were re-tested with 64x64
  correlation: 135 real copies against 13 look-alikes. The strict policy stays; it costs the 13
  look-alike images, about 130 items at roughly 10 items per image. Verdicts in
  `outputs/adjudicate_slake.json` (its counts are images, not items).
- **The mix is a chosen 10% SLAKE.** Every rung takes 10% of its items from SLAKE with the rest
  from PathVQA, so the mix does not drift as the rung grows. This is a statement about scale at a
  fixed mix, not about radiology fine-tuning; that needs fixed-N composition arms, which are below.

Rungs are nested in size and per-source order, so the smaller rung is a prefix of the larger.

## Reusing the pilot's `cmd_train`

It loads VQA-RAD itself and writes to relative paths, so `train_wrap.py` swaps in the pool subset
for the call and runs it inside `<rung>/pilot_work/`, then copies the adapter out. If you change
`cmd_train`'s signature, data access, or output paths, the wrapper is what breaks; `train.json`
records a fingerprint of the two pilot files.

## The control

The control trains the same 100 items as R1 but for 10 epochs, which lands at the same 63 optimizer
steps as R2. Without it, R1 vs R2 confounds data amount with training duration.

Pre-registered readings, written before any rung ran. This is the original wording from commit
`1f9f54f`; the section was condensed in `aff8990` after the control had run, and the original is
restored here:

The matched-steps control trains R1's 100 examples for 10 epochs (~63 steps, like R2). Three seeds
on R1, R2, and the control.

- **Control ≈ R2:** the effect tracks optimizer steps, not data. Reword the claim as training
  duration, not data scale.
- **Control ≈ R1, both well below R2:** data amount matters. This licenses "data scale".
- **Between:** report it as mixed.
- Caveat: 10 epochs on 100 items may overfit, so a control-R2 match could also be memorization.

R2 and the control differ in more than steps though: the control also sees the same 100 items ten
times, so a match could be memorization as much as duration. Report each rung's final training
loss alongside (the control reaches 0.003–0.008, R2 about 0.9, R1 1.05–1.53).

## Composition and scale arms

Two arms test the two things the main ladder confounds. All six runs (seeds 0/1/2) are done; the
configs and their guards are committed.

These arms are post-hoc relative to the main ladder: the R1/R2 runs and the control config were
committed on 2026-10-14, the C run and the seed replicates on 2026-10-15, while `slake_only.json`
and `scale_1000x1.json` were added on 2026-10-28 (`2289845`), after the R1/R2/C analysis. The
S500/S1000 contrasts below are therefore exploratory, not pre-declared. The
one pre-declared element is the seed-0 stop rule (written before these runs); it governs escalation
to seeds 1–2, not the contrast itself.

| config | rungs | items | epochs | steps | composition | question |
|---|---|---|---|---|---|---|
| `slake_only.json` | S500, S500s1, S500s2 | 500 | 2 | 63 | 100% SLAKE | is the 10% radiology slice doing the work? |
| `scale_1000x1.json` | S1000, S1000s1, S1000s2 | 1000 | 1 | 63 | same 10% SLAKE mix as R2 | does more data help at the same steps? |

Both are matched to R2's 63 optimizer steps; `config.py` asserts this against
`configs/ladder_all.json`. S500 holds N and steps fixed against R2 and changes only the source mix;
S1000 holds steps fixed against R2 and doubles the data. `train_rung.py` also asserts the realised
composition exactly (`round(n * fraction)` per named source), so a draw that misses the quota stops
before training.

Both configs declare seeds 0/1/2, and each seed writes to its own rung folder (`S500`, `S500s1`,
`S500s2`, …). `paths.rung()` keys outputs by rung name, so running a replicate into the bare rung
would overwrite seed 0's adapter and eval; the suffix follows the existing `R1`/`R1s1`/`R1s2`
convention. `test_configs.py` guards that all three rungs are declared and step-matched.

Run seed 0 first:

```
python run_rung.py --config configs/slake_only.json --rung S500 --seed 0
python run_rung.py --config configs/scale_1000x1.json --rung S1000 --seed 0
```

If the stop rule sends you to seeds 1–2, use the seed-suffixed rungs:

```
python run_rung.py --config configs/slake_only.json --rung S500s1 --seed 1
python run_rung.py --config configs/slake_only.json --rung S500s2 --seed 2
python run_rung.py --config configs/scale_1000x1.json --rung S1000s1 --seed 1
python run_rung.py --config configs/scale_1000x1.json --rung S1000s2 --seed 2
```

**Stop rule, written before the runs.** Compare the seed-0 constrained `cw@0.8` with R2's seed
spread (10.08–10.89%, a 0.81-point band):

- inside the band: stop at seed 0 and report a null;
- more than 2.4 points (3× the band) outside it: run seeds 1–2;
- outside the band but within 2.4 points: report as inconclusive at seed 0.

The band is the seed-0/1/2 spread of R2's `cw@0.8` in `primary_table.csv`; it is a noise scale, not
a significance test.

Seed 0 landed at `cw@0.8` = 5.56% (S500) and 4.96% (S1000), both more than 2.4 points below the
band, so the rule required seeds 1–2 for both arms. All six runs are committed under
`outputs/ladder/qwen25vl_3b/{S500,S500s1,S500s2,S1000,S1000s1,S1000s2}/`.

### Arm results

Five arms are compared on the same frozen battery: R1, S1000, S500, R2 and C. R1, S1000 and S500 have
three seeds; R2 and C have five since the seeds 3-4 extension. They are reported separately from the
primary table. `arms_table.csv` has one row per composition/scale run; `arms_seed_summary.csv` has,
for every arm, both the `seed0` value and the `arm_mean` with a training-seed t-interval at the arm's
own df (df=2, t=4.303 for three seeds; df=4, t=2.776 for five). No cell mixes the two. The ambiguity
is real: R1's `cw@0.8` is 4.44% at seed 0 and 5.01% as the arm mean; C's ΔAUROC is −0.0190 at seed 0
and −0.0375 as the arm mean.

**Per-arm AUROC difference against R0** (`auroc_diff_*` columns, arm mean):

| arm | runs | ΔAUROC mean | seed t-CI | lower bound |
|---|---|---|---|---|
| R1 | 3 | −0.0022 | [−0.0128, +0.0084] | −0.0128 |
| S1000 | 3 | −0.0080 | [−0.0221, +0.0062] | −0.0221 |
| S500 | 3 | −0.0091 | [−0.0214, +0.0031] | −0.0214 |
| R2 | 3 | −0.0175 | [−0.0413, +0.0063] | −0.0413 |
| C | 3 | −0.0375 | [−0.0927, +0.0176] | −0.0927 |

Every arm's interval includes zero, but the bound is arm-dependent: C is the worst case at −0.093,
R2 at −0.041, and the other three between −0.013 and −0.022. An arm-agnostic bound would be wrong.

**Confidence and fixed-coverage risk** (`cw08_*`, `risk*_*`, `conf_*`, `T_nll_*`):

| arm | stat | cw@0.8 | risk@50 | risk@70 | risk@90 | mean conf | T |
|---|---|---|---|---|---|---|---|
| R1 | seed0 | 4.44% | 0.160 | 0.237 | 0.290 | 0.742 | 1.45 |
| R1 | arm_mean | 5.01% | 0.166 | 0.240 | 0.291 | 0.747 | 1.47 |
| S1000 | seed0 | 4.96% | 0.192 | 0.254 | 0.302 | 0.738 | 1.54 |
| S1000 | arm_mean | 5.42% | 0.189 | 0.252 | 0.307 | 0.742 | 1.59 |
| S500 | seed0 | 5.56% | 0.165 | 0.233 | 0.287 | 0.757 | 1.73 |
| S500 | arm_mean | 6.75% | 0.179 | 0.250 | 0.299 | 0.764 | 1.90 |
| R2 | seed0 | 10.89% | 0.204 | 0.265 | 0.319 | 0.791 | 2.35 |
| R2 | arm_mean | 10.45% | 0.195 | 0.260 | 0.312 | 0.791 | 2.31 |
| C | seed0 | 21.38% | 0.175 | 0.233 | 0.286 | 0.910 | 5.11 |
| C | arm_mean | 22.62% | 0.191 | 0.246 | 0.297 | 0.913 | 5.95 |

The seed-0 `cw@0.8` values are the ones that triggered the stop rule: both S arms were more than 2.4
points below R2's seed band. With three seeds, S500 is 6.75% [4.17, 9.33] and S1000 5.42% [4.42,
6.41], both still below the band (10.08–10.89%). Risk at fixed coverage is not uniformly flat: the
arm means span 0.166–0.195 against R0's 0.187, but the paired arm-level risk@50% difference
excludes zero for R1 (−0.0207 [−0.037, −0.005], better top-half ranking) and includes zero for R2
(+0.0086 [−0.043, +0.060]) and C (+0.0040 [−0.029, +0.038]). The corresponding cw@0.8
differences exclude zero for R2 (+0.0645 [+0.054, +0.075]) and C (+0.1861 [+0.142, +0.231]) but
not R1 (+0.0101 [−0.003, +0.023]). So "risk flat" is wrong as a blanket statement.

**cw@0.8 split by eval source and error type** (arm mean; per-run values in `arms_table.csv`):

| arm | SLAKE | VQA-RAD | false-yes | false-no |
|---|---|---|---|---|
| R1 | 5.22% | 4.86% | 0.86% | 3.03% |
| S1000 | 6.31% | 4.76% | 2.49% | 1.61% |
| S500 | 7.02% | 6.56% | 3.50% | 1.47% |
| R2 | 10.96% | 10.08% | 6.68% | 2.04% |
| C | 21.69% | 23.29% | 10.23% | 8.26% |

The source split is close within each arm, so the shift is not a radiology-vs-radiology artefact. The
error-type split separates the arms: R1's confident mistakes are mostly false-no (3.03% vs 0.86%),
while S1000 and S500 add confident false-yes (2.49% and 3.50%), and C raises both (10.23% and 8.26%).

**Dose-response on T** (`dose_response.csv`), regressing per-arm mean ΔAUROC on `log(T_nll)`:

| scope | n | slope | R² |
|---|---|---|---|
| arm mean | 5 | −0.0242 | 0.980 |
| arm mean, C removed | 4 | −0.0300 | 0.907 |
| per run | 15 | −0.0266 | 0.758 |

This is descriptive, not independent evidence, and it is not a test of a monotone ranking loss. T
and AUROC are both computed from the same `conf_norm` column, the five arm means are not
independent, and no interval is attached to the slope. Removing the control — the largest T and the
largest AUROC loss — leaves slope −0.030 and R² 0.91, so the ordering is not created by C alone; but
every per-arm AUROC interval includes zero. The regression orders the point estimates; it does not
override the "not resolvable at three seeds" result, and it should not be read as "ranking degrades
with training".

**Realised composition** (`arm_composition.csv`, arm mean):

| arm | PathVQA | SLAKE | VQA-RAD | n_train | epochs | steps | sec/example |
|---|---|---|---|---|---|---|---|
| R1 | 89 | 10 | 1 | 100 | 2 | 13 | 0.57 |
| S1000 | 899 | 100 | 1 | 1000 | 1 | 63 | 0.66 |
| S500 | 0 | 500 | 0 | 500 | 2 | 63 | 0.62 |
| R2 | 449 | 50 | 1 | 500 | 2 | 63 | 0.54 |
| C | 89 | 10 | 1 | 100 | 10 | 63 | 0.59 |

Eval-side covariates (arm mean):

| arm | yes-rate | mean valid_mass | valid_mass<0.99 | pred≠pred_c | answer tokens | format fail |
|---|---|---|---|---|---|---|
| R1 | 0.307 | 0.9943 | 11.55% | 2.78% | 1.000 | 0.010% |
| S1000 | 0.458 | 0.9980 | 1.90% | 1.59% | 1.000 | 0.000% |
| S500 | 0.530 | 0.9980 | 1.82% | 0.94% | 1.000 | 0.048% |
| R2 | 0.556 | 0.9983 | 1.62% | 1.31% | 1.000 | 0.019% |
| C | 0.452 | 0.9992 | 0.51% | 0.68% | 1.001 | 0.048% |

The composition is exact by construction (`train_rung.py` asserts the quota), so the training columns
have zero seed spread; the eval-side columns carry the t-intervals in `arm_composition.csv`.

## Reading the results

The primary table: R0 plus the twelve ladder and control runs (R1-R3 and C, seed 0 and its replicates),
all on the same frozen battery. `primary_table.csv` is the source of the ladder numbers below; the six
composition/scale runs are in `arms_table.csv`, the arm means in `arms_seed_summary.csv`, and every arm
run, including the balance, learning-rate and distillation arms, in `transplant_runs.csv`. Rows are per
run: a seed-0 row has no suffix (`R1`, `R2`, `C`), a replicate is suffixed (`R1s1`, `C1`, …).

| rung | acc | conf | ECE | AUROC | cw@0.8 | risk@50% | T (NLL) | ECE scaled | cw@0.8 scaled |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 0.662 | 0.728 | 0.067 | 0.732 | 0.040 | 0.187 | 1.50 | 0.032 | 0.016 |
| R1 | 0.684 | 0.742 | 0.058 | 0.735 | 0.044 | 0.160 | 1.45 | 0.022 | 0.022 |
| C | 0.687 | 0.910 | 0.223 | 0.713 | 0.214 | 0.175 | 5.11 | 0.037 | 0.034 |
| R1s1 | 0.683 | 0.754 | 0.071 | 0.729 | 0.055 | 0.165 | 1.52 | 0.032 | 0.021 |
| C1 | 0.669 | 0.900 | 0.231 | 0.701 | 0.218 | 0.198 | 5.15 | 0.034 | 0.029 |
| R1s2 | 0.682 | 0.745 | 0.063 | 0.726 | 0.051 | 0.173 | 1.45 | 0.028 | 0.023 |
| R2 | 0.656 | 0.791 | 0.136 | 0.712 | 0.109 | 0.204 | 2.35 | 0.037 | 0.022 |
| R2s1 | 0.656 | 0.786 | 0.131 | 0.707 | 0.104 | 0.210 | 2.35 | 0.029 | 0.024 |
| R2s2 | 0.678 | 0.797 | 0.119 | 0.725 | 0.101 | 0.172 | 2.22 | 0.027 | 0.029 |
| C2 | 0.681 | 0.930 | 0.250 | 0.670 | 0.247 | 0.199 | 7.59 | 0.020 | 0.037 |

`cw@0.8` is the **joint** rate `mean(wrong & conf >= 0.8)` over all items, not the error rate among
confident items. `risk@50%` is the error rate among the top `ceil(n/2)` items by confidence. `T` and
`ECE scaled` are in-sample fits; the cross-fitted versions are below. `tie_frac` — the share of item
pairs with exactly equal `conf_norm` — is 0.0 for every run in `primary_table.csv` and every arm run,
so the no-ties statement behind the AUROC and bootstrap is generated, not asserted.

Three things separate a confidence-level shift from a discrimination loss:

- **Confidence and raw ECE move a lot; risk@50% moves less, but not uniformly.** Mean confidence
  goes from 0.728 (R0) to 0.742–0.930 on the fine-tuned runs, and raw ECE from 0.058–0.250. The
  error rate among each run's own most-confident half is 0.160–0.210, against R0's 0.187. Paired
  against R0, R1's top half is reliably better (risk@50% difference −0.0265 [−0.036, −0.014]) and
  R2's is reliably worse at seeds 0 and 1 (+0.0179 [+0.006, +0.033] and +0.0230 [+0.009, +0.039]).
  `risk@50%` is invariant to any monotone rescaling, so this is a discrimination-side statement,
  not a calibration one.
- **`cw@0.8` grows with training intensity because confidence crosses the threshold, not because
  the top half gets worse.** R0 4.0%, 13-step rungs 4.4–5.5%, 500-item rungs 10.1–10.9%, control
  21.4–24.7%. The joint rate counts confident mistakes over all items, so a level shift alone
  moves it; it is a useful harm summary, not a discrimination metric.
- **AUROC is flat to slightly lower.** R0 0.732; 13-step 0.726–0.735; 63-step 0.670–0.725. The
  only value above R0 is R1 (0.735), by 0.003. The paired test below is the sharper read.

Two covariates explain part of the confidence shift:

- **Valid mass.** The share of items with `valid_mass < 0.99` falls from 12.2% (R0) and 11.1–12.0%
  (13-step) to 1.6% (R2) and 0.3–0.6% (control). At 63 steps the model puts essentially all
  probability on the valid answer set. That is a format-sharpening effect, and it is why the
  constrained and strict instruments diverge less on those runs.
- **Transfer from R0.** Regressing `logit(conf_norm)` on `logit(R0 conf_norm)` gives, for the
  seed-0 runs, slope 0.97 and R² 0.94 for R1, 1.03 and 0.82 for R2, and 1.50 and 0.48 for the
  control. R1/R2 confidence is close to a monotone rescaling of R0's; the control's is less so,
  consistent with memorization producing a different confidence structure rather than just a higher
  level.

### Temperature scaling

`temperature_xfit.py` fits one logit-space temperature on a random half of the **images** and
evaluates on the other half, over 100 image-half splits. `T_nll` minimises the NLL of
`sigmoid(logit(conf_norm) / T)` against `correct_c`; `T_ece` minimises binned ECE directly and is a
diagnostic. This is Guo-style scaling only for the 2,574 yes/no items (two valid answers). The 897
multiple-choice items mostly have 3 or 4 options (R0 `conf_norm` goes down to 0.28), and for them the
same formula pulls confidences below 0.5 toward 0.5 rather than toward 1/k. One pooled `T` is fitted
across both item types; no per-type fit or per-type scaled ECE is reported. `T_full` is the
full-sample NLL fit and `[T_lo, T_hi]` its 95% percentile interval from 1,000 bootstraps that
resample **images**, not items.

| rung | T_nll | T_full [T_lo, T_hi] | T_ece | ECE scaled | cw@0.8 scaled | risk@50% |
|---|---|---|---|---|---|---|
| R0 | 1.50 | 1.50 [1.38, 1.63] | 1.60 | 0.036 | 0.016 | 0.185 |
| R1 | 1.46 | 1.45 [1.34, 1.58] | 1.52 | 0.028 | 0.021 | 0.160 |
| C | 5.11 | 5.11 [4.75, 5.52] | 5.42 | 0.039 | 0.034 | 0.175 |
| R1s1 | 1.52 | 1.52 [1.41, 1.64] | 1.61 | 0.035 | 0.021 | 0.165 |
| C1 | 5.16 | 5.15 [4.81, 5.56] | 5.31 | 0.038 | 0.030 | 0.197 |
| R1s2 | 1.45 | 1.45 [1.34, 1.56] | 1.47 | 0.034 | 0.024 | 0.172 |
| R2 | 2.36 | 2.35 [2.16, 2.57] | 2.60 | 0.039 | 0.022 | 0.205 |
| R2s1 | 2.36 | 2.35 [2.16, 2.58] | 2.51 | 0.035 | 0.024 | 0.209 |
| R2s2 | 2.22 | 2.22 [2.07, 2.39] | 2.28 | 0.032 | 0.028 | 0.171 |
| C2 | 7.60 | 7.59 [7.06, 8.27] | 7.67 | 0.026 | 0.038 | 0.200 |
| S500 | 1.73 | 1.73 [1.58, 1.89] | 1.78 | 0.020 | 0.023 | 0.166 |
| S500s1 | 2.02 | 2.01 [1.86, 2.18] | 2.10 | 0.030 | 0.021 | 0.189 |
| S500s2 | 1.98 | 1.97 [1.82, 2.15] | 2.16 | 0.030 | 0.021 | 0.185 |
| S1000 | 1.55 | 1.54 [1.41, 1.68] | 1.62 | 0.026 | 0.024 | 0.191 |
| S1000s1 | 1.69 | 1.68 [1.54, 1.84] | 1.80 | 0.034 | 0.021 | 0.203 |
| S1000s2 | 1.55 | 1.54 [1.44, 1.67] | 1.58 | 0.031 | 0.026 | 0.172 |
| R3 | 1.98 | 1.97 [1.81, 2.13] | 2.01 | 0.028 | 0.027 | 0.174 |
| R3s1 | 2.33 | 2.32 [2.14, 2.51] | 2.55 | 0.035 | 0.024 | 0.190 |
| R3s2 | 2.39 | 2.38 [2.21, 2.59] | 2.57 | 0.051 | 0.020 | 0.192 |
| R4 | 2.47 | 2.46 [2.25, 2.68] | 2.70 | 0.048 | 0.021 | 0.209 |
| R4s1 | 2.21 | 2.21 [2.02, 2.41] | 2.25 | 0.041 | 0.026 | 0.189 |
| R4s2 | 2.83 | 2.81 [2.58, 3.10] | 3.01 | 0.044 | 0.022 | 0.212 |
| RADB500 | 1.99 | 1.99 [1.84, 2.15] | 2.09 | 0.032 | 0.026 | 0.163 |
| RADB500s1 | 2.26 | 2.26 [2.11, 2.44] | 2.43 | 0.030 | 0.029 | 0.152 |
| RADB500s2 | 1.80 | 1.80 [1.66, 1.94] | 1.88 | 0.029 | 0.024 | 0.164 |
| RADC500 | 1.82 | 1.82 [1.68, 1.99] | 1.94 | 0.031 | 0.024 | 0.149 |
| RADC500s1 | 2.19 | 2.18 [1.99, 2.38] | 2.39 | 0.034 | 0.019 | 0.191 |
| RADC500s2 | 1.84 | 1.83 [1.66, 2.01] | 1.89 | 0.022 | 0.024 | 0.163 |
| LRA500 | 1.49 | 1.49 [1.36, 1.62] | 1.51 | 0.025 | 0.024 | 0.167 |
| LRA500s1 | 1.52 | 1.51 [1.38, 1.66] | 1.53 | 0.025 | 0.025 | 0.174 |
| LRA500s2 | 1.72 | 1.71 [1.59, 1.85] | 1.73 | 0.029 | 0.026 | 0.163 |
| LRB500 | 3.80 | 3.77 [3.45, 4.18] | 5.50 | 0.058 | 0.009 | 0.258 |
| LRB500s1 | 4.22 | 4.19 [3.80, 4.67] | 8.34 | 0.060 | 0.008 | 0.276 |
| LRB500s2 | 2.29 | 2.28 [2.12, 2.48] | 2.54 | 0.036 | 0.024 | 0.185 |
| DIST500 | 1.63 | 1.62 [1.49, 1.78] | 1.78 | 0.031 | 0.016 | 0.199 |
| DIST500s1 | 1.68 | 1.67 [1.53, 1.83] | 1.84 | 0.030 | 0.017 | 0.205 |
| DIST500s2 | 1.54 | 1.53 [1.41, 1.68] | 1.65 | 0.025 | 0.018 | 0.187 |
| DIST2000 | 1.28 | 1.27 [1.16, 1.40] | 1.32 | 0.023 | 0.019 | 0.177 |
| DIST2000s1 | 1.37 | 1.37 [1.25, 1.49] | 1.49 | 0.024 | 0.020 | 0.193 |
| DIST2000s2 | 1.30 | 1.30 [1.18, 1.43] | 1.41 | 0.029 | 0.017 | 0.189 |

The grid runs to `T = 16`, so no fit is censored: C2's bootstrap upper bound is 8.27, above the old
8.00 ceiling. One pooled scalar closes most of the pooled ECE gap on **every** run: scaled ECE is 0.020–0.039
against R0's 0.036, versus raw ECE 0.058–0.250. The needed `T` grows with training intensity — about
1.5 for 13 steps, 1.5–2.0 for the two S arms, 2.2–2.4 for R2, 5.1–7.6 for the memorized control —
and is stable across seeds and objectives. The image-bootstrap interval is narrow (R2 [2.16, 2.57], C [4.75, 5.52]), so the
between-arm differences are not battery-image sampling noise. This withdraws the earlier claim that
the 13-step rungs keep a +0.02 to +0.05 scaled-ECE residual: that residual was an artifact of the
legacy `p/T` family and a mixed-basis comparison, and it does not survive on the constrained
instrument with cross-fitted logit scaling.

Two caveats. First, ECE after scaling is not zero (about 0.03); temperature scaling fixes the level,
not the shape, and the residual is the part no monotone scalar can remove. Second, equal ECE does
not equal `cw@0.8`. Plain-LoRA arms stay above the scaled base after cross-fitting (R2 2.46% and
R4 2.25% against R0's 1.63%); DIST500 is within 0.2 points of R0 (1.64–1.83%); two LRB500 seeds
fall BELOW R0 (0.80% and 0.92%) because their fitted T is 3.8–4.2. Scaled `cw@0.8` is therefore not
a clean damage measure at high damage: a large fitted T pushes confidences down across the board.
They are different functionals of the same joint distribution, and the harm summary should quote
both.

`temperature_table.csv` is the legacy single-split `p/T` fit, now also on `conf_norm`; it is kept for
provenance and is not the basis for any claim. `risk@50%` is asserted unchanged under scaling on
every split (monotone invariance); a failure would mean the scaling was applied to the wrong items.

## Paired statistics against R0

`paired_stats.py` computes each run's AUROC, accuracy, risk@50% and cw@0.8 on the same 3471
battery items as R0, with a bootstrap over the 493 images. Two uncertainties are reported
separately and never folded together:

- `eval_bootstrap`: item/image sampling noise for **one fixed model**. It answers "if the battery
  were a different draw of images, how much would this run's difference move?"
- `training_seed_t`: run-to-run noise from the training seeds, computed from the per-seed point
  differences only, at the arm's own df (df=2, t=4.303 for three seeds; df=4, t=2.776 for five).
  The bootstrap is not folded in.

Per-run paired AUROC difference against R0 on the constrained instrument:

| run | ΔAUROC | eval bootstrap |
|---|---|---|
| R1 | +0.0025 | [-0.012, +0.017] |
| C | -0.0190 | [-0.038, -0.000] |
| R1s1 | -0.0034 | [-0.020, +0.013] |
| C1 | -0.0314 | [-0.050, -0.013] |
| R1s2 | -0.0057 | [-0.024, +0.012] |
| R2 | -0.0201 | [-0.036, -0.004] |
| R2s1 | -0.0255 | [-0.042, -0.009] |
| R2s2 | -0.0069 | [-0.023, +0.010] |
| C2 | -0.0621 | [-0.084, -0.039] |

Each control seed's image-bootstrap interval excludes zero: C at [-0.038, -0.000] (borderline),
C1 at [-0.050, -0.013], and C2 at [-0.084, -0.039]. At three seeds the t-interval included zero only
because df=2; with the seeds 3-4 extension it is df=4 and excludes zero (see below). The two
uncertainties answer different questions: the bootstrap says the per-seed C point estimate is unlikely
under battery-image resampling; the t-interval bounds the arm mean across training seeds.

Paired risk@50% and cw@0.8 differences against R0, same image bootstrap (`paired_table.csv`):

| run | Δrisk@50% | eval bootstrap | Δcw@0.8 | eval bootstrap |
|---|---|---|---|---|
| R1 | -0.0265 | [-0.036, -0.014] | +0.0043 | [-0.001, +0.009] |
| C | -0.0115 | [-0.026, +0.005] | +0.1737 | [+0.161, +0.187] |
| R1s1 | -0.0219 | [-0.037, -0.005] | +0.0147 | [+0.008, +0.022] |
| C1 | +0.0109 | [-0.003, +0.028] | +0.1780 | [+0.165, +0.191] |
| R1s2 | -0.0138 | [-0.031, +0.003] | +0.0112 | [+0.004, +0.019] |
| R2 | +0.0179 | [+0.006, +0.033] | +0.0689 | [+0.060, +0.077] |
| R2s1 | +0.0230 | [+0.009, +0.039] | +0.0637 | [+0.055, +0.073] |
| R2s2 | -0.0150 | [-0.029, +0.001] | +0.0608 | [+0.052, +0.070] |
| C2 | +0.0127 | [-0.006, +0.035] | +0.2066 | [+0.192, +0.221] |

Per-arm training-seed t-interval (three seeds for R1/S1000/S500, five for R2 and C; `arms_seed_summary.csv`):

| arm | ΔAUROC | seed t | Δaccuracy | seed t |
|---|---|---|---|---|
| R1 (13 steps) | -0.0022 | [-0.0128, +0.0084] | +0.0212 | [+0.0182, +0.0242] |
| S1000 (63 steps, 1000 items) | -0.0080 | [-0.0221, +0.0062] | +0.0034 | [-0.0315, +0.0382] |
| S500 (63 steps, 500 SLAKE) | -0.0091 | [-0.0214, +0.0031] | +0.0128 | [-0.0152, +0.0407] |
| R2 (63 steps, 500 items) | -0.0147 | [-0.0244, -0.0049] | +0.0044 | [-0.0085, +0.0172] |
| C (63 steps, 100 items) | -0.0462 | [-0.0748, -0.0175] | +0.0080 | [-0.0112, +0.0272] |

Per-arm training-seed t-interval for the paired risk@50% and cw@0.8 differences (R1 three seeds,
R2 and C five seeds since the seeds 3-4 extension; `paired_table.csv`):

| config | Δrisk@50% | seed t | Δcw@0.8 | seed t |
|---|---|---|---|---|
| R1 | -0.0207 | [-0.037, -0.005] | +0.0101 | [-0.003, +0.023] |
| R2 | +0.0028 | [-0.019, +0.025] | +0.0633 | [+0.043, +0.084] |
| C | +0.0161 | [-0.011, +0.043] | +0.1949 | [+0.172, +0.218] |

`pooled_table.csv` is retained as an appendix artefact (C, R2, S500 and S1000; twelve runs;
hierarchical bootstrap). It is **exploratory** and is not quoted as a result: four arms cannot
estimate arm-level variance.

How to read this:

- **The 13-step rung reliably raises accuracy** (+2.1 points, seed interval excludes zero) with no
  detectable AUROC change. That is the one clear benefit in the study.
- **None of the four 63-step arms raises accuracy** (C +0.8, S500 +1.3, S1000 +0.3, R2 +0.4; every
  seed interval includes zero) and all four point estimates for AUROC are negative. Per arm the
  AUROC loss is not resolvable for R1, S1000 and S500, whose seed intervals still include zero;
  with five seeds it is resolvable for R2 ([-0.024, -0.005]) and for C ([-0.075, -0.017]).
- **The bound is arm-dependent.** C is the worst case, with a lower bound of -0.075 over five seeds
  (-0.093 over three); R2's is -0.024 (-0.041 over three); the other three are between -0.013 and
  -0.022. An arm-agnostic bound would be wrong.
- **This differs from the `conf_first` view, which was unresolved.** The constrained instrument
  removes the format component that inflated some runs' apparent confidence; under it the 63-step
  point estimates are consistently negative. That is the main reason the instrument change matters.

The largest per-run losses are C2 -0.062, C1 -0.031 and R2s1 -0.026, so `composition_check.py`
re-derives all nine draws from the pool and asserts them fingerprint-exact against `train.json`.
The three 100-item draws share the same 89/10/1 source mix and the 500-item draws 449/50/1. Seed 2's
100-item draw (R1s2 and C2 use the same items) sits inside the other seeds' spread on yes-rate
(0.556 of 45 yes/no answers vs 0.409–0.608) but outside it on answer length (10.7 chars and 1.83
words vs 7.5–7.8 chars and 1.41–1.56 words), and it has the fewest yes/no answers (45 vs 51 and 66).
The 500-item draws do not show this (answer length 10.4 vs 8.9 and 10.7 chars; yes-rate 0.514 vs
0.565 and 0.532). The eval-side covariates also differ: the seed-2 500-item run predicts "yes" on
43.2% of binary items against 61.6–62.0% for seeds 0/1, and its AUROC loss is the smallest of the
three. With three seeds these co-variations are hypotheses, not findings; answer length separates
seed 2's 100-item draw, so a draw effect on C2 (the largest AUROC loss) cannot be ruled out.

## What the arms say

The confidence inflation needs both ingredients: repeated exposure to the same items (**revisits**)
and enough optimizer steps to fit them. The five arm means line up that way:

| arm | revisits | optimizer steps | T (NLL) | cw@0.8 |
|---|---|---|---|---|
| R1 | 2 | 13 | 1.47 | 5.01% |
| S1000 | 1 | 63 | 1.59 | 5.42% |
| S500 | 2 | 63 | 1.90 | 6.75% |
| R2 | 2 | 63 | 2.31 | 10.45% |
| C | 10 | 63 | 5.95 | 22.62% |

Neither ingredient alone reproduces the control's inflation: 63 steps with a single pass (S1000)
stays near R1, and two revisits without enough steps (R1) does too. Both together, on the same 100
items (C), produce the largest shift. This is a confidence-scale effect, not evidence about what the
model "believes"; it is the classical overconfidence-under-overfitting pattern (Guo et al. 2017,
*On Calibration of Modern Neural Networks*). The S1000 train-vs-held-out check below finds no
differential confidence-level gap, so S1000's small shift (T 1.59, cw@0.8 5.42%) is not the adapter
being more confident on items it saw. It does not test C, where revisits and the shift are largest;
see its caveats.

Two single-factor contrasts isolate the ingredients. They are seed-level contrasts, not significance
tests:

- **R2 vs S1000** (same 90/10 mix, same 63 steps; 2 revisits vs 1). Per seed (0/1/2), R2's T is
  2.35/2.35/2.22 and its cw@0.8 is 10.89/10.37/10.08%; S1000's T is 1.54/1.68/1.54 and its cw@0.8
  is 4.96/5.62/5.68%. Arm means: T 2.31 → 1.59, cw 10.45% → 5.42%.
- **R2 vs S500** (500 items each, same 2 epochs, same 63 steps; 90/10 mix vs SLAKE-only; the two
  draws share only R2's 50 SLAKE items). Per seed, R2 is as above; S500's T is 1.73/2.01/1.97 and
  its cw@0.8 is 5.56/7.23/7.46%. Arm means:
  T 2.31 → 1.90, cw 10.45% → 6.75%. This contrast changes two things at once: S500 is 100% SLAKE
  while the frozen battery is 42.15% SLAKE (1,463/3,471; `compositions.csv` `battery_reference`),
  so it also changes train/eval domain match. It cannot separate "more radiology" from "more
  domain-matched training".

The construct-validity limit: the pool is 47.1% open-ended free text (9,421 of 19,987 items;
`compositions.csv` `pool_reference`), while the battery is 100% closed-form (74% binary, 26%
multiple-choice, no free-text answers). So "medical fine-tuning" here is "open-ended histopathology
VQA → closed radiology VQA". That is a limit on what the result generalises to, not a bug in the
measurement.

The reportable claim: fine-tuning shifts the confidence scale, the shift grows with revisits and
optimizer steps together, and one scalar restores ECE on every run. The 13-step rung buys about two
accuracy points with no detectable ranking change. At 63 steps there is no further accuracy gain;
the AUROC loss is arm-dependent, resolvable for the five-seed arms R2 and C and not for the
three-seed arms, with C the worst case. Reading raw ECE alone would have looked like a threefold degradation; it is mostly
level shift.

## Memorization check (S1000)

The arms' confidence inflation could be read as the adapter memorising its training items: a model
that has seen an item may answer it more confidently than a new one. This check tests that directly
on S1000, the arm with the largest closed PathVQA training set. `build_memorization_sets.py`
reconstructs all fifteen committed draws and verifies each against its `train.json` fingerprint, then
defines:

- **train**: the 476 PathVQA closed (yes/no) items in S1000's draw (271 yes / 205 no, 440 images).
  The remaining 524 items are 423 non-closed PathVQA, 100 SLAKE and 1 VQA-RAD; they are outside the
  PathVQA-closed comparison.
- **held-out**: 476 PathVQA closed items (271/205, 389 images) drawn from the 3,084-item PathVQA
  closed pool whose **images** are absent from the union of all fifteen training draws. The sample
  is class-matched to the train set with seed 0.

The held-out pool is 1,728 yes / 1,356 no; the match is 271/205 because that is the S1000 train
set's mix, not the pool's. No image or item is shared between the two sets, and no held-out image
appears in any draw.

**S500 is infeasible and is not run.** The S500 draw is 100% SLAKE; its 204 closed SLAKE items all
share an image with some training draw, so the image-disjoint held-out count is zero. Relaxing image
disjointness would let a held-out question share an image with a training question, which is the
leak the check exists to rule out. S1000 is the arm used here because it has the largest closed
PathVQA training set (476 items) and so supports the full 476-item class-matched comparison. R2 has
232 closed PathVQA items (134 yes / 98 no), enough only for a smaller, differently powered match;
C's draw (R1 seed 0) has 44 (29 yes / 15 no).

`run_memorization_eval.py` evaluates R0 and the S1000 adapter with `Runner.greedy_item` only (no
consistency or verbalised passes). `memorization_table.py` reports per-split metrics with an
image-cluster bootstrap and the train-minus-held-out gap, plus the difference-in-differences against
R0. R0 is the difficulty control: if the two sets differ in difficulty, R0 shows the same gap.

| model | split | acc | conf | ECE | AUROC | cw@0.8 | risk@50% |
|---|---|---|---|---|---|---|---|
| R0 | train | 0.6639 | 0.7494 | 0.1279 | 0.5420 | 11.13% | 0.3067 |
| R0 | held-out | 0.5861 | 0.7371 | 0.1510 | 0.6523 | 9.66% | 0.2815 |
| S1000 | train | 0.8403 | 0.8305 | 0.0386 | 0.8371 | 2.10% | 0.0168 |
| S1000 | held-out | 0.7710 | 0.8263 | 0.0553 | 0.7905 | 6.09% | 0.0546 |

Train-minus-held-out gaps and the DiD (S1000 − R0), image-cluster bootstrap, 1,000 reps. Gaps are in
the metric's own units; `cw@0.8` and `risk@50%` are fractions, so 0.015 is 1.5 percentage points.

| metric | R0 gap | S1000 gap | DiD |
|---|---|---|---|
| acc | +0.078 [+0.019, +0.133] | +0.069 [+0.020, +0.117] | −0.008 [−0.063, +0.047] |
| conf | +0.012 [−0.004, +0.031] | +0.004 [−0.014, +0.021] | −0.008 [−0.031, +0.013] |
| ECE | −0.023 [−0.081, +0.037] | −0.017 [−0.053, +0.025] | +0.006 [−0.056, +0.070] |
| AUROC | −0.110 [−0.178, −0.033] | +0.046 [−0.012, +0.106] | +0.157 [+0.072, +0.245] |
| cw@0.8 | +0.015 [−0.021, +0.056] | −0.040 [−0.064, −0.016] | −0.055 [−0.095, −0.018] |
| risk@50% | +0.025 [−0.058, +0.098] | −0.038 [−0.080, −0.003] | −0.063 [−0.134, +0.022] |

**What it says.** On the level of confidence there is no memorization effect: S1000's
train-minus-held-out confidence gap is +0.004, R0's is +0.012, and the DiD is −0.008 [−0.031, +0.013].
Accuracy behaves the same way: the training items are easier for R0 too (+0.078), so S1000's +0.069
gap is what the difficulty control predicts (DiD −0.008 [−0.063, +0.047]). S1000's confidence shift
is therefore not explained by the adapter being more confident on items it saw.

The one differential effect is discrimination, not level. S1000 ranks its training items better
(AUROC 0.837 vs 0.790) while R0 ranks them worse (0.542 vs 0.652); DiD +0.157 [+0.072, +0.245]. Its
confident-wrong rate is also lower on training items (2.10% vs 6.09%; DiD −0.055 [−0.095, −0.018]).
That is consistent with item-specific fitting, but it is the opposite of the memorization-inflation
story: the adapter is less confidently wrong on the items it saw, not more.

Caveats. The check covers the 476 closed PathVQA items of S1000's 1,000-item draw, not the items the
frozen instrument cannot score, and it is a within-PathVQA check rather than a battery-level one. The
full 476-item match is feasible only for S1000; R2 supports only a smaller match, and the 10-epoch
control C, where revisits are largest, has too few closed items for a matched held-out sample. So the
check rules out a memorization explanation for S1000's small shift, not for C's large one. R2's smaller
232-item match is borderline on level: its train-minus-held-out confidence gap is +0.057 [+0.033,
+0.080], and against R0's +0.020 the difference-in-differences is +0.036 [-0.001, +0.069]. The AUROC
DiD is sensitive to R0's unusually low train-split AUROC (0.542), which is why the raw per-split
values are reported alongside it. The bootstrap resamples images within each split and uses the same
item resample for both models, so the DiD is paired across models but not across splits.

### Balance arms, learning-rate control, distillation (prereg addenda in PREREG_R3_R4.md)
Commands: `make_draw.py` then `run_queue.py --jobs queue_h2.json`; `run_queue.py --jobs queue_lr.json`;
`run_queue.py --jobs queue_distill.json`. Each arm uses R2's exact 500-item draws per seed; DIST2000 repeats
DIST500 at the 2,000-item rung on R3's draws (`queue_distill_r3.json`). Contrasts:
`h2_contrast.py`, `distill_contrast.py`. Results and status: `CLAIMS.md`, claims 5, 5b and 6-7.

### Source-mix arms (pre-registered extension)
Configs `mix.json` and `path.json`, run with `run_queue.py --jobs queue_mix.json`. Both hold 500 items and 63 optimizer
steps, matching R2, and change only the source mix: MIX500 is about 50% SLAKE and 50% PathVQA; PATH500 draws the same quota with no SLAKE, which realises as 499 PathVQA plus 1 VQA-RAD item.
Pre-registered in `PREREG_R3_R4.md`; the contrast is `mix_contrast.py`.

| arm | SLAKE share | cw@0.8, seeds 0/1/2 | mean | accuracy |
|---|---|---|---|---|
| S500 | 100% | 5.56, 7.23, 7.46 | 6.75% | 67.5% |
| MIX500 | 50% | 6.86, 11.15, 8.44 | 8.82% | 67.3% |
| R2 | 10% | 10.89, 10.37, 10.08 | 10.45% | 66.3% |
| PATH500 | 0% | 15.10, 11.84, 12.27 | 13.07% | 64.3% |

Confirmatory contrast PATH500 minus S500, paired by seed: +9.5, +4.6 and +4.8 points; mean **+6.32**, seed t-interval
[-0.61, +13.25], unadjusted p 0.059. The mean clears the +3-point threshold, but the pre-registered rule also requires
the interval to sit above zero and its lower bound does not, so the prediction is **NOT MET** and the post hoc
S500-versus-R2 difference is reported as not confirmed. The secondary ordering S500 <= MIX500 <= R2 <= PATH500 holds
on the arm means, with overlapping seed intervals at n = 3. PATH500's decomposition: total rise +9.07 points, inflation
share 0.98, accuracy loss +0.22 points, accuracy 64.3% against the base's 66.2%, so the saturated mix costs a little
accuracy while inflation still carries almost all of its rise. Cross-fitted scaling collapses the four levels onto
each other: scaled cw@0.8 means 2.15 / 2.37 / 2.46 / 1.96 percent against the base's 1.63 percent, a 0.5-point spread
where the raw contrast is 6.3 points. Outside the Holm family; `CLAIMS.md`, claim 5c.

Save record for the arm that needed one: `PATH500s2_retrain_note.md` (its first save was zero-filled and never
reached evaluation, so the committed number is from the only attempt that produced one).

### MedVH (credentialed data)
MedVH items and every per-item result stay OUTSIDE the repository (`data/medvh_items/`, ignored); the data use agreement
forbids redistributing them. Only text-free aggregates are committed: `outputs/medvh/medvh_manifest.json` (counts, drop
reasons, items hash), `medvh_runs.csv`, `medvh_arms.csv`, `medvh_tasks.csv`, `medvh_h3.json`. `reproduce_tables.py`
therefore cannot regenerate the MedVH tables on a fresh clone; to reproduce them, obtain MedVH from PhysioNet, run
`medvh_items.py` (the hash must match the manifest), then `eval_medvh.py` and `medvh_table.py`.
Task-to-category map: `MEDVH_MAPPING.md`. H3 was not supported (`CLAIMS.md`, claim 8).

### Multiplicity and claims
`claims_holm.py` applies Holm over the family fixed in PREREG_R3_R4.md (7 tests; the distillation scaled prediction is
equivalence-style and outside the family; DIST2000 and the source-mix contrast are extensions outside it as well).
`CLAIMS.md` is the one-line-per-claim summary; if it disagrees with a table, the table wins. `CLAIMS_MAP.md` maps each
claim to where it lives in `paper/main.tex` and lists the corrections the prose still needs; it is a working document
whose line numbers refer to the freeze commit.

### Figures
`python make_figures.py` writes `outputs/figures/` from committed aggregate tables only. PDFs are not byte-reproducible,
so they are not in `reproduce_tables.py`.

## Guards

- Pool refused unless deduped against the frozen battery hash, and `train_pool.jsonl` unchanged.
- Eval re-verifies the battery hash through E0's `load_inputs`.
- `eval_limit > 0` runs are marked `partial`, left out of the table.
- `AdapterRunner` refuses all-zero adapters (they would silently reproduce R0).
- `ladder_table.py` refuses rows from different batteries, warns on dtype/GPU mismatch vs R0, and
  `--check` exits nonzero naming any configured rung that has a `train.json` and eval predictions
  but no row. Regeneration runs the check after writing.
- `primary_table.py` refuses runs whose item set or `manifest_sha` differs from R0, and emits
  `tie_frac` so the no-ties statement is generated.
- `arms_table.py` applies the same item-set and `manifest_sha` checks to all fifteen runs, and every
  summary row carries a `stat` (`seed0` or `arm_mean`) so the two are never mixed.
- `config.py` validates composition fractions (0, 1], sum <= 1, known sources, declared seeds, and
  the 63-step match for S500/S1000; `train_rung.py` asserts the realised draw hits the exact quota.
- `temperature_xfit.py` asserts `risk@50%` is unchanged under scaling on every split and on the full
  sample; `metrics_primary.py` has a unit test for the same invariance, and another that the
  per-image NLL reweighting used by the bootstrap reproduces a full refit exactly.
- `reproduce_tables.py` regenerates every CPU table and diffs it against the copy on disk; it exits
  nonzero on any mismatch and restores the on-disk copy unless `--write` is passed.
- `build_memorization_sets.py` reconstructs all fifteen draws and asserts each against its
  `train.json` fingerprint before building the sets; it refuses a sample that shares an image or item
  with training or with any draw.

## Tests

`py -m pytest -q ladder/tests e0_medvlm/tests` → 41 passed, 8 skipped (needs sibling `pilot/` and
an E0 battery for the end-to-end CPU smoke test). `tests/test_primary_metrics.py` covers ECE, AUROC
ties, the joint confident-wrong rate, risk@coverage invariance, temperature fitting, tie fractions,
the vectorised NLL fit, and the transfer regression. `tests/test_configs.py` guards the seed rungs
and the five-arm reporting order. `tests/test_memorization.py` covers the held-out filter, the
stratified sample, and the set covariates. `tests/demo_cpu_smoke.py` prints a 12-example run.
