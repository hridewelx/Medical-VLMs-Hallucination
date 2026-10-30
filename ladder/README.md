# ladder

Fine-tune Qwen2.5-VL-3B on a deduplicated public pool and evaluate on the frozen battery with E0's
instruments. Three rung sizes plus a matched-steps control, seeds 0/1/2. All ten runs are done.
Imports `pilot/` and `e0_medvlm/` from where they live, copies nothing.

**Primary instrument: constrained confidence.** Every headline number uses `conf_norm` (the
probability of the constrained answer among the valid answer tokens) scored against `correct_c`
(constrained-answer correctness). `conf_first` — the first-token probability of the strict parser's
answer — is a secondary, format-sensitive instrument: it is undefined when the strict parse fails
and it moves when the model changes answer shape rather than belief. `--instrument conf_first` on
the scripts below reproduces the secondary view for comparison; it is not the basis for any claim.

| script | GPU | does |
|---|---|---|
| `train_pool.py` | no | merge the three train splits, dedup against the battery, print per-source counts |
| `run_rung.py --rung R1` | yes | `train_rung.py` then `eval_rung.py`, each its own process |
| `train_rung.py` | yes | first N pool items, trained with the pilot's own `cmd_train` (wrapped, not rewritten) |
| `eval_rung.py` | yes | `AdapterRunner` (E0's `Runner` + saved adapter), E0's passes and report |
| `metrics_primary.py` | no | pure ECE / AUROC / confident-wrong / risk@coverage / temperature / transfer functions |
| `primary_table.py` | no | one row per run on the constrained instrument into `primary_table.csv` |
| `ladder_table.py` | no | R0 plus one row per rung into `ladder_table.csv`; `--check` refuses a stale table |
| `temperature_xfit.py` | no | cross-fitted logit temperature scaling (NLL and ECE objectives, 100 image splits) |
| `temperature.py` | no | legacy `p/T` single-split fit, kept for provenance; superseded by `temperature_xfit.py` |
| `paired_stats.py` | no | paired run-vs-R0 AUROC and accuracy, image bootstrap, seed t-intervals, pooled arms |
| `composition_check.py` | no | reproduce each rung's draw, report draw and eval-side covariates |
| `reproduce_tables.py` | no | regenerate every CPU table, diff against the copy on disk, restore on mismatch |

```
python train_pool.py     --config configs/ladder.json
python run_rung.py       --config configs/ladder.json --rung R1
python run_rung.py       --config configs/control.json --rung C     # matched-steps control
python primary_table.py  --config configs/ladder_all.json
python ladder_table.py   --config configs/ladder_all.json
python temperature_xfit.py --config configs/ladder_all.json
python paired_stats.py   --config configs/ladder_all.json
python composition_check.py
python reproduce_tables.py          # exit 0 means every table is reproducible
python run_rung.py       --config configs/smoke.json --rung SMOKE   # 12 examples, marked partial
```

Optimizer settings are the pilot's, same for every rung: 2 epochs, accum 16, lr 1e-4, rank 16.
Only the example count (and for the control, the epochs) changes.

Outputs: `outputs/ladder/pool/` and `outputs/ladder/qwen25vl_3b/<rung>/` (`train.json`, `adapter/`,
`eval/`, `pilot_work/`). Adapter weights are kept by default (~230 MB per run); `--no-keep-adapter`
drops `adapter/adapter_model.safetensors` after evaluation. `adapter_config.json` is always kept, so
a run can be identified and re-evaluated if the weights are restored.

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
  fixed mix, not about radiology fine-tuning; that needs fixed-N composition arms, which are below.

Rungs are nested in size and per-source order, so the smaller rung is a prefix of the larger.

## Reusing the pilot's `cmd_train`

It loads VQA-RAD itself and writes to relative paths, so `train_wrap.py` swaps in the pool subset
for the call and runs it inside `<rung>/pilot_work/`, then copies the adapter out. If you change
`cmd_train`'s signature, data access, or output paths, the wrapper is what breaks; `train.json`
records a fingerprint of the two pilot files.

## The control

The control trains the same 100 items as R1 but for 10 epochs, which lands at the same 63 optimizer
steps as R2. Without it, R1 vs R2 confounds data amount with training duration. Written down before
it ran:

- **Control ≈ R2:** the effect tracks steps. Reword the claim as training duration.
- **Control ≈ R1, both well below R2:** data amount matters, which licenses "data scale".
- **Between:** report it as mixed.

R2 and the control differ in more than steps though: the control also sees the same 100 items ten
times, so a match could be memorization as much as duration. Report each rung's final training
loss alongside (the control reaches 0.003, the rungs about 0.9).

## Composition and scale arms

Two arms test the two things the main ladder confounds. Seed 0 has been run for both; the configs
and their guards are committed so each seed-1/2 run is one command.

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
spread (10.1–10.9%, a 0.8-point band):

- inside the band: stop at seed 0 and report a null;
- more than 2.4 points (3× the band) outside it: run seeds 1–2;
- outside the band but within 2.4 points: report as inconclusive at seed 0.

The band is the seed-0/1/2 spread of R2's `cw@0.8` in `primary_table.csv`; it is a noise scale, not
a significance test.

Seed 0 landed at `cw@0.8` = 5.56% (S500) and 4.96% (S1000), both more than 2.4 points below the
band, so the rule required seeds 1–2 for both arms. All six runs are committed under
`outputs/ladder/qwen25vl_3b/{S500,S500s1,S500s2,S1000,S1000s1,S1000s2}/`.

### Arm results

The arms are reported separately from the ten-run ladder: `arms_table.csv` has one row per run and
`arms_seed_summary.csv` has each arm's mean with a training-seed t-interval (df=2, t=4.303). They are
not rows in `primary_table.csv`.

| arm | cw@0.8, mean [t-CI] | acc | AUROC | AUROC − R0 | cw@0.8 scaled |
|---|---|---|---|---|---|
| S500 | 6.75% [4.17, 9.33] | 0.675 | 0.723 | −0.009 [−0.021, +0.003] | 2.11% |
| S1000 | 5.42% [4.42, 6.41] | 0.665 | 0.724 | −0.008 [−0.022, +0.006] | 2.32% |

Both intervals lie below R2's seed band (10.1–10.9%), so neither 100% SLAKE nor doubling the data
reproduces R2's confidence inflation. Mean confidence is lower (0.764 and 0.742 vs R2's 0.791), the
AUROC difference vs R0 includes zero, and after temperature scaling the arms are in R2's range
(2.1–2.3% vs 2.2–2.9%). The raw gap is a confidence-level effect, not a discrimination loss.

## Reading the results

Ten runs, three seeds, all on the same frozen battery. `primary_table.csv` is the source of every
number below. Rows are seed 0 for each config, then its replicates.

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
`ECE scaled` are in-sample fits; the cross-fitted versions are below.

Three things separate a confidence-level shift from a discrimination loss:

- **Confidence and raw ECE move a lot; risk@50% barely moves.** Mean confidence goes from 0.728
  (R0) to 0.791–0.930 on the fine-tuned runs, and raw ECE from 0.058–0.250. But the error rate
  among each run's own most-confident half is 0.160–0.210, against R0's 0.187. A run whose ranking
  had genuinely degraded would be worse at the top of its own list; none of the ten clearly is.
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
- **Transfer from R0.** Regressing `logit(conf_norm)` on `logit(R0 conf_norm)` gives slope 0.97 and
  R² 0.94 for R1, 1.03 and 0.82 for R2, and 1.50 and 0.48 for the control. R1/R2 confidence is
  close to a monotone rescaling of R0's; the control's is less so, consistent with memorization
  producing a different confidence structure rather than just a higher level.

### Temperature scaling

`temperature_xfit.py` fits one logit-space temperature on a random half of the **images** and
evaluates on the other half, over 100 image-half splits. `T_nll` minimises NLL (standard
Guo-style scaling); `T_ece` minimises binned ECE directly and is a diagnostic.

| rung | T (NLL) | T (ECE) | ECE scaled | cw@0.8 scaled | risk@50% |
|---|---|---|---|---|---|
| R0 | 1.50 | 1.60 | 0.036 | 0.016 | 0.185 |
| R1 | 1.46 | 1.52 | 0.028 | 0.021 | 0.160 |
| C | 5.11 | 5.42 | 0.039 | 0.034 | 0.175 |
| R1s1 | 1.52 | 1.61 | 0.035 | 0.021 | 0.165 |
| C1 | 5.16 | 5.31 | 0.038 | 0.030 | 0.197 |
| R1s2 | 1.45 | 1.47 | 0.034 | 0.024 | 0.172 |
| R2 | 2.36 | 2.60 | 0.039 | 0.022 | 0.205 |
| R2s1 | 2.36 | 2.51 | 0.035 | 0.024 | 0.209 |
| R2s2 | 2.22 | 2.28 | 0.032 | 0.028 | 0.171 |
| C2 | 7.59 | 7.43 | 0.026 | 0.038 | 0.200 |

One scalar closes most of the ECE gap on **every** rung, including the 13-step ones: scaled ECE is
0.026–0.039 against R0's 0.036, versus raw ECE 0.058–0.250. The spread across runs falls from
0.191 to 0.013 (93%). The needed `T` grows with training intensity — about 1.5 for 13 steps, 2.2–2.4
for 500 items at 63 steps, 5.1–7.6 for the memorized control — and is stable across seeds and
objectives. This withdraws the earlier claim that the 13-step rungs keep a +0.02 to +0.05 scaled-ECE
residual: that residual was an artifact of the legacy `p/T` family and a mixed-basis comparison, and
it does not survive on the constrained instrument with cross-fitted logit scaling.

Two caveats. First, ECE after scaling is not zero (about 0.03); temperature scaling fixes the level,
not the shape, and the residual is the part no monotone scalar can remove. Second, equal ECE does
not equal `cw@0.8`: scaled `cw@0.8` is still 1.3–2.3× R0's on the fine-tuned runs. They are
different functionals of the same joint distribution, and the harm summary should quote both.

`temperature_table.csv` is the legacy single-split `p/T` fit, now also on `conf_norm`; it is kept for
provenance and is not the basis for any claim. `risk@50%` is asserted unchanged under scaling on
every split (monotone invariance); a failure would mean the scaling was applied to the wrong items.

## Paired statistics against R0

`paired_stats.py` computes each run's AUROC and accuracy on the same 3471 battery items as R0, with
a bootstrap over the 493 images. Two uncertainties are reported separately and never folded
together:

- `eval_bootstrap`: item/image sampling noise for **one fixed model**. It answers "if the battery
  were a different draw of images, how much would this run's difference move?"
- `training_seed_t`: run-to-run noise from the three training seeds, computed from the three
  per-seed point differences only (df=2, t=4.303). The bootstrap is not folded in.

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

Per-config training-seed t-interval of the three point differences:

| config | ΔAUROC | seed t | Δaccuracy | seed t |
|---|---|---|---|---|
| R1 (13 steps) | -0.0022 | [-0.013, +0.008] | +0.0212 | [+0.018, +0.024] |
| C (63 steps, 100 items) | -0.0375 | [-0.093, +0.018] | +0.0176 | [-0.005, +0.040] |
| R2 (63 steps, 500 items) | -0.0175 | [-0.041, +0.006] | +0.0014 | [-0.030, +0.033] |

Pooled over the two 63-step arms (C and R2, six runs, hierarchical bootstrap resampling arms, then
seeds, then images): **ΔAUROC = -0.0275 [-0.0560, -0.0068]**, which excludes zero.

How to read this:

- **The 13-step rung reliably raises accuracy** (+2.1 points, seed interval excludes zero) with no
  detectable AUROC change. That is the one clear benefit in the study.
- **The 63-step arms do not raise accuracy** (C +1.8, R2 +0.1, both seed intervals include zero)
  and show a small AUROC loss. Per config the loss is not resolvable at three seeds; pooled over
  both arms it is.
- **The pooled interval is the stronger claim, and the more fragile one.** It has six runs but only
  two arms, so the arm-level variance is estimated from a single between-arm difference (C -0.038
  vs R2 -0.018). Treat the interval as indicative, not decisive. The honest summary is: "a small
  ranking loss at 63 steps, around -0.03 AUROC, consistent across the two arms but only resolvable
  when they are pooled."
- **This differs from the `conf_first` view, which was unresolved.** The constrained instrument
  removes the format component that inflated some runs' apparent confidence; under it the 63-step
  loss becomes visible. That is the main reason the instrument change matters.

Seed 2's runs have the largest per-run losses (C2 -0.062, C1 -0.031), so `composition_check.py`
re-derives all nine draws from the pool and asserts them fingerprint-exact against `train.json`.
The three 100-item draws share the same 89/10/1 source mix and the 500-item draws 449/50/1; seed 2's
draw covariates sit inside the other seeds' spread (yes-rate 0.556 of 45 yes/no answers vs
0.409–0.608; answer length 10.7 vs 7.5–7.8 chars). The eval-side covariates do differ: the seed-2
500-item run predicts "yes" on 43.2% of binary items against 61.6–62.0% for seeds 0/1, and its
AUROC loss is the smallest of the three. With three seeds that co-variation is a hypothesis, not a
finding; no draw covariate separates seed 2.

The reportable claim: fine-tuning shifts the confidence level, the shift grows with training
intensity, and one scalar restores ECE on every rung. The 13-step rung buys about two accuracy
points with no detectable ranking change. At 63 steps there is no further accuracy gain and a small
ranking loss (pooled -0.03 AUROC, fragile interval); whether that loss is a property of 63 steps or
of these two arms is not settled. Reading raw ECE alone would have looked like a threefold
degradation; it is mostly a level shift.

## Guards

- Pool refused unless deduped against the frozen battery hash, and `train_pool.jsonl` unchanged.
- Eval re-verifies the battery hash through E0's `load_inputs`.
- `eval_limit > 0` runs are marked `partial`, left out of the table.
- `AdapterRunner` refuses all-zero adapters (they would silently reproduce R0).
- `ladder_table.py` refuses rows from different batteries, warns on dtype/GPU mismatch vs R0, and
  `--check` exits nonzero naming any configured rung that has a `train.json` and eval predictions
  but no row. Regeneration runs the check after writing.
- `primary_table.py` refuses runs whose item set or `manifest_sha` differs from R0.
- `config.py` validates composition fractions (0, 1], sum <= 1, known sources, declared seeds, and
  the 63-step match for S500/S1000; `train_rung.py` asserts the realised draw hits the exact quota.
- `temperature_xfit.py` asserts `risk@50%` is unchanged under scaling on every split and on the full
  sample; `metrics_primary.py` has a unit test for the same invariance.
- `reproduce_tables.py` regenerates every CPU table and diffs it against the copy on disk; it exits
  nonzero on any mismatch and restores the on-disk copy unless `--write` is passed.

## Tests

`py -m pytest -q ladder/tests e0_medvlm/tests` (needs sibling `pilot/` and an E0 battery for the
end-to-end CPU smoke test). `tests/test_primary_metrics.py` covers ECE, AUROC ties, the joint
confident-wrong rate, risk@coverage invariance, temperature fitting, and the transfer regression.
`tests/demo_cpu_smoke.py` prints a 12-example run.
