# Pre-registration note, 2026-12-12: the margin reading for M1REG

Status: a new dated note, written before any M1REG training run. No `M1REG*` folder exists under
`outputs/ladder/qwen25vl_3b/` at the time of writing. It does not edit `ladder/PREREG_ADDENDUM_2026-12.md`, which stays as
frozen at tag `prereg-addendum-2026-12` (commit `045d5a1`). It does not edit `PREREG_NOTE_M1_class_margin.md` either. It
must be committed before the first job of `queue_T4_reg.json` starts. The commit that adds it is the pin: **`4304cb2`**,
made 12 December 2026, before that first job.

## 1. What runs

Three jobs, `queue_T4_reg.json` (kind `margin`, config `configs/T4_m1reg.json`):

| rung | seed | flags |
|---|---|---|
| `M1REG` | 0 | `--margin-weight 1.0 --margin-level class --margin-norm row` |
| `M1REGs1` | 1 | same |
| `M1REGs2` | 2 | same |

Everything else is R2's setting, unchanged from the addendum's T4 section: R2's exact 500-item draw (10% SLAKE; `first_ids`
and `composition` match R2 and M1), 2 epochs, 63 optimizer steps, lr 1e-4, accum 16, LoRA rank 16. The teacher is the
same network with the adapter disabled.

Loss, as implemented (`ladder/m1/margin.py`, `penalty_term`, `level="class"`, `norm="row"`):

    m    = log sum_{i in C(gold)} exp z_i  -  max_{y' != gold} log sum_{i in C(y')} exp z_i
    loss = CE + 1.0 * ( sum over answer rows in the micro-batch of max(0, m_student - m_base)^2 ) / (answer rows in it)

z holds the raw logits at the first supervised position, and C(y) is the class `Runner._label_ids` returns for label y
(`ladder/m1/classes.py`).

## 2. Which reading of the frozen text, and why

The frozen text (addendum lines 160 to 170) is:

    CE + lambda * mean_over_answers( max(0, m_theta - m_base)^2 )
    m = log p(gold) - max_{other valid answer} log p(other)
    lambda = 1.0

Two readings of `m` exist:

- **Token reading.** p(gold) is the probability of the one token id the training label writes. The competitors are the
  ids of the other answer.
- **Class reading.** p(gold) is the probability of the gold answer, summed over its casing and leading-space variants.
  The competitors are the other answers, summed the same way.

M1REG uses the **class reading**, for two reasons.

1. **"Answer" and "valid answer" are the evaluation's own units.** `e0_medvlm/e0/model.py`, `greedy_item` (lines 140 to
   150), sums the probability of every id in a label's class into `mass[label]`. It calls the total `valid_mass` and reads
   confidence as `conf_norm = mass[pc] / valid_mass`. The class margin is the log-odds of that quantity: on a correctly
   predicted binary row it equals `logit(conf_norm)`. The addendum's prediction and pass rule are stated on cw@0.8, which
   is measured on `conf_norm`.
2. **The token reading cannot be computed on these labels.** See section 3.

The repository has described this differently before, and this note says so plainly:

- `PREREG_NOTE_M1_class_margin.md` (3 December) chose the class reading in its section 3.1, "from how the endpoint is
  defined". But its section 1 and its section 8 ("Deviations") call the class-level margin a departure from a token-level
  registration.
- The same token-level description appears in the addendum's Results section (line 358, written 11 December), in the
  `train_margin.py` docstring (lines 9 to 12, which this commit corrects), and in `paper/main.tex` line 484.

Those statements read the frozen sentence at token level. This note reads it at class level. The frozen sentence supports
either reading, and only the class reading can be run. M1REG is therefore reported as **"the registered weight and
normaliser, with the margin at class level"**. It is not reported as the registered arm without qualification. A reader
who holds the token reading should treat M1REG as the closest runnable arm to T4 as registered. The paper states both
readings and this note's reason for the choice.

## 3. Why the token reading cannot be computed

The base model writes the answer in title case and the training labels mostly write it in lower case:

- **The pool.** PathVQA labels write `yes`/`no` (9,747 binary items) and SLAKE labels write `Yes`/`No` (816). R2's draw
  is 449 PathVQA, 50 SLAKE and 1 VQA-RAD item.
- **The base.** On the 232 R2 training items in `outputs/ladder/qwen25vl_3b/memorization_R2/predictions_R0.csv`
  (`split == "train"`), the base writes `Yes` or `No` on all but one.
- **R2.** After training on these labels, R2 (`predictions_R2RT.csv`) writes `yes`/`no` on all of them.

A token-level margin on the lower-case id would therefore reward the student for a casing shift the base never made.
`penalty_term` guards against this. At token level it raises when the base puts less than `MIN_BASE_SHARE = 0.10` of the
class mass on the scored id. It raises; it does not skip the row.

How often the guard would fire was measured from committed files. Take the rows where the base's greedy answer is a
single title-case token whose class is the gold class (`pred_c == gold`): 156 of the 232. On those rows
`1 - conf_first / (conf_norm * valid_mass)` is an upper bound on the share of class mass held by every other variant, the
lower-case id included. That holds because `conf_first` is the probability of the emitted token and
`conf_norm * valid_mass` is `mass[gold]`. The bound is below 0.10 on 106 of the 156 rows: median 0.070, maximum 0.470,
minimum 0.002. A token-level run would therefore stop within its first few micro-batches.

Two caveats on this measurement. The memorisation pass uses E0's prompt and image path, not the training collate. The
pilot's comment in `pilot/src/common.py` states the binary prompt strings are identical, but the visual token count may
differ, so the shares are close to the training-time values, not equal to them. And the bound covers only the rows the
base gets right. Neither caveat could bring 106 refusals down to zero, and one refusal is enough to stop the run.

Lowering `MIN_BASE_SHARE` would not rescue the token reading. Any floor above about 0.01 still refuses rows, and a floor
of zero would run the casing-shift margin the guard exists to prevent. The 0.10 value is a round number, not a derived
one. It decides nothing here, because the queued arm runs at class level and never reaches the guard.

## 4. Implementation facts stated in advance

- **The normaliser.** The pilot trains one example per micro-batch and divides each micro-batch loss by `accum = 16`
  (`pilot/src/cli.py` lines 102 to 108). With `norm="row"`, a micro-batch that holds an answer row adds that row's full
  penalty, and one without adds nothing. Per optimizer step the margin term is therefore the sum over that step's answer
  rows divided by 16, not by the step's number of answer rows. Over the run, 506 of 1,000 sequences are answer rows
  (M1's `train.json`), so a step-level "mean over answer rows" would weight each row about 1/0.506 times as much. The
  per-example convention is the one the cross-entropy term already uses, so it is kept, and no code changes. The paper
  states it.
- **Strength against M1.** M1 ran at weight 0.10 with the penalty divided by supervised tokens. Its per-row coefficient
  is at least 39.5 times smaller than the registered formula's (`PREREG_NOTE_M1_class_margin.md`, erratum item 3). The
  two arms are not tuned against each other. M1REG is the registered weight. It is not a sweep point chosen after M1.
- **The pin.** `script_sha256` in each `train.json` covers `train_margin.py` and every `m1/*.py` file. This commit
  changes only the docstring of `train_margin.py`, so M1REG's hash will differ from M1's even though `ladder/m1/` is
  unchanged.

## 5. What this note does not change

The pass rule, fail rule and in-between rule (addendum lines 187 to 192). The accuracy floor 0.6518 and the AUROC floor
0.7121. The endpoint (raw cw@0.8, constrained instrument, greedy, 3,471-item battery). Seeds 0, 1 and 2, paired by
seed. The baselines are those the addendum's lines 182 to 184 select, as resolved in its Results section: **DISTL4**
(best fixed-lambda anchor, mean 3.97) and **LSB** (better label-smoothing arm, mean 1.31). No job is stopped, extended or
re-weighted on an interim result. All three seeds run, or none.

## 6. Information available when this note was written

This note is not result-blind. All T1 to T4 results were known, including M1 (weight 0.10: mean cw@0.8 3.68, per seed
3.75, 3.98 and 3.31) and both baselines. To pass, M1REG must sit at least 2 points below LSB in every seed, which means
at or below about -0.7 points, a rate no arm can reach. The reading in section 2 was not chosen to help M1REG pass. It is
the only reading that runs, and the pass rule is unchanged. The expected verdict under the rule is "no gain from the
modification" whatever M1REG scores. M1REG's value is that it closes the open item "the registered lambda = 1.0 M1 arm"
(addendum Results, open items) with a measured number instead of "untested".

## 7. Pre-run check

Before the queue, run one smoke job that writes no M1REG folder:

    py train_margin.py --config configs/distill_smoke.json --rung DISTSMOKE --seed 0 --set epochs=1 --skip-eval --margin-weight 1.0 --margin-level class --margin-norm row

Pass: the run finishes and the loss is finite. The margin block shows `n_answer_rows > 0`, `answer_rows_by_label` holds
yes/no only, and `mean_penalty` is finite. Then move the `DISTSMOKE` folder out of `outputs/` before the queue runs.

## 8. How the result is reported

As "M1REG (registered weight and normaliser, class-level margin; this note)". It sits beside M1 (the declared-deviation
arm at 0.10) under the unchanged T4 rule, against DISTL4 and LSB, with per-seed differences and seed t-intervals. It goes
in a new dated paragraph in the addendum's Results section. The frozen text is not edited. Update `paper/main.tex` line
484 to name the reading and cite this note.

## 9. Erratum, 2026-12-12, recorded after the three M1REG runs

This note is not edited in place. The status line names the pin as `4304cb2`. That commit added the note at 16:09; the
status line was then filled in and the commit amended, and the commit on `main` (pushed to `origin`) is **`aacffc0`**,
made at 16:41. `4304cb2` is not reachable from `main`. The two differ only in the status line (`git diff 4304cb2 aacffc0`).
`aacffc0` is the pin. It precedes the first job, which `queue_log.jsonl` records as finishing at 17:58:46 after 76.5 minutes,
so it started at about 16:42. The code the runs used is fixed independently by `script_sha256 fea4068b57edeb0a` in each
`train.json`, which equals the hash of `train_margin.py` and `m1/*.py` at `aacffc0`.
