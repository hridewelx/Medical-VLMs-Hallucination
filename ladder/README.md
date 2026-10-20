# ladder

Fine-tune Qwen2.5-VL-3B on a deduplicated public pool and evaluate on the frozen battery with E0's
instruments. Three rung sizes plus a matched-steps control, seeds 0/1/2. All ten runs are done.
Imports `pilot/` and `e0_medvlm/` from where they live, copies nothing.

| script | GPU | does |
|---|---|---|
| `train_pool.py` | no | merge the three train splits, dedup against the battery, print per-source counts |
| `run_rung.py --rung R1` | yes | `train_rung.py` then `eval_rung.py`, each its own process |
| `train_rung.py` | yes | first N pool items, trained with the pilot's own `cmd_train` (wrapped, not rewritten) |
| `eval_rung.py` | yes | `AdapterRunner` (E0's `Runner` + saved adapter), E0's passes and report |
| `ladder_table.py` | no | R0 plus one row per rung into `ladder_table.csv` |
| `temperature.py` | no | fit one scalar per rung on half the images, report raw vs scaled ECE plus AUROC |
| `paired_stats.py` | no | paired run vs R0 AUROC and accuracy diffs with an image bootstrap, seed t-intervals |
| `temperature_xfit.py` | no | cross-fitted standard temperature scaling (NLL or ECE objective, 100 image splits), paired scaled-ECE diffs vs R0; supersedes `temperature.py`'s single-split conf/T grid |
| `composition_check.py` | no | reproduce each rung's draw from the pool with fingerprint asserts, report per-seed draw composition (sources, yes-rate, answer length) |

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

Ten runs, three seeds, all on the same frozen battery. Raw ECE moves a lot across rungs, but ECE
here is close to mean confidence minus accuracy, so a confidence shift alone will move it. The
columns that separate a level shift from a discrimination loss:

- **AUROC** stays in the 0.68 to 0.72 band on every rung and seed, and the best value in the table
  (0.723) belongs to a fine-tuned run, not to R0.
- **Temperature scaling**, `temperature_xfit.py`: T picked on half the images (NLL-chosen, or
  ECE-chosen over a 0.02 grid), evaluated on the other half, averaged over 100 random image-half
  splits. After standard scaling (p = sigmoid(logit / T)), every 63-step rung — including the
  memorized control — matches R0's calibration (paired scaled-ECE diffs -0.003 to +0.015, every
  interval touching zero). The 13-step rungs keep +0.02 to +0.05 above R0 under the standard
  family (two of three seeds decisive). One caveat: the earlier `temperature.py` used the
  nonstandard conf/T family, and in that family even the 13-step residual closes, so the residual
  is family-specific, not "any one scalar cannot fix it". The needed T is reproducible and grows
  with intensity: about 1.0 for 13 steps, 2.2 for 63 steps on 500 items, 4.5 for the memorized
  control, stable across seeds and objectives; the memorized control's T is the largest number in
  this study. `temperature_table.csv` (Ts 0.90, 1.15, 1.25-1.30) belongs to the conf/T family and
  is kept for provenance.
- **Final training loss** separates the memorized control (0.003 to 0.008) from the rungs (0.89 to
  1.53).

What holds at 63 steps, on all three seeds: the control sits at ECE 0.197 to 0.236 and R2 at 0.127
to 0.151, so 5x distinct data at a fixed number of steps, with the control's items memorized (final
loss 0.003), pushes back against the confidence shift. Same items, five times the steps: within
each seed, R1 and C train on the same 100 items, and going from 13 to 63 steps moves AUROC by at
most 0.005 while ECE moves 0.11 to 0.15. That pair is the cleanest evidence that steps move the
confidence level and not the discrimination. The 13-step rung does not hold
up the same way; its ECE is 0.053 to 0.076 and one seed overlaps R0, so the small-step effect is
seed dependent and should be reported as such rather than as a trend.

## Paired statistics against R0

`paired_stats.py` computes each run's AUROC and accuracy on the same 3471 battery items as R0,
with a bootstrap over the 493 images for uncertainty, then a seed-level t-interval (df=2) over the
three paired differences per config. Written to `paired_table.csv`.

- No config's paired AUROC interval excludes zero. The means are R1 -0.022 [-0.048, +0.005],
  C -0.022 [-0.059, +0.014], R2 -0.006 [-0.033, +0.020]. Three seeds can only exclude AUROC losses
  larger than about 0.05; anything below that is unresolved, so neither "unharmed" nor "harmed" is
  supportable yet.
- The only two runs whose own bootstrap interval excludes zero are R1s2 (-0.034) and C2 (-0.039),
  both seed 2, which share the same unlucky item draw. R2, the 500-item rung, shows essentially no
  loss.
- Paired accuracy did not fall: R1 +0.016 [+0.000, +0.031], C +0.011 [-0.015, +0.038],
  R2 -0.004 [-0.036, +0.027].

Seed 2's runs are the only ones whose own bootstrap interval excludes zero, so `composition_check.py`
re-derives all nine draws from the pool and asserts them fingerprint-exact against `train.json`.
The three 100-item draws share the same 89/10/1 source mix; seed 2's yes-rate (0.556 of 45 yes/no
answers) and answer length sit inside the other seeds' spread (0.409-0.608, 7.5-7.8 chars).
No measured covariate separates seed 2's draw, so those two outlier intervals read as seed noise
rather than draw composition.

The reportable claim is that fine-tuning shifts the confidence level, that the shift grows with
training intensity, and that 5x distinct data at matched steps pushes back against it. After
standard temperature scaling every 63-step rung, including the memorized control, returns to
R0's calibration; the 13-step rungs keep a +0.02 to +0.05 scaled-ECE residual that is decisive
for two of three seeds, though it closes under the alternative conf/T family, so which
single-parameter family explains the low-intensity case is unresolved. The old
"about three quarters removable, remainder up to 0.07" wording was an artifact of the single-split
conf/T fit and a mixed-basis comparison and is withdrawn. Whether discrimination changes is
unresolvable at three seeds; reading raw ECE alone would have looked like a threefold degradation.

Run it yourself:

```
python ladder_table.py --config configs/ladder_all.json
python temperature.py  --config configs/ladder_all.json
python temperature_xfit.py --config configs/ladder_all.json
python composition_check.py
python paired_stats.py --config configs/ladder_all.json
```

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