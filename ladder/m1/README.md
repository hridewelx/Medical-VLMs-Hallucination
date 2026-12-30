# m1: margin penalty (T4)

Trains with `CE + weight * penalty`. The penalty is a one-sided squared hinge that fires only when the student is more
confident than the frozen base at the answer position:

    m       = logsumexp(z[gold class]) - max over competing classes of logsumexp(z[class])
    penalty = sum over answer rows of max(0, m_student - m_base)^2 / n_supervised_tokens

The definitions are fixed in `../PREREG_NOTE_M1_class_margin.md`. M1REG, the registered weight and normaliser, is fixed in
`../PREREG_NOTE_M1REG_reading.md`.

| file | content |
|---|---|
| `../train_margin.py` | entry point |
| `classes.py` | token classes per label, the same as the evaluation's (`Runner._label_ids`) |
| `margin.py` | margin maths, answer rows, penalty |
| `hook.py` | wraps the model's forward; teacher = adapter off, recomputed every step |
| `report.py` | `margin` block of `train.json` |
| `t3.py` | cap statistics for T3-0 |
| `weight.py` | weight matched to the anchor |
| `legacy.py` | old names, unused |

```
py -m pytest m1/tests -q
py train_margin.py --config configs/T4_m1.json --rung M1 --seed 0
```

Rules:

- An answer row is a supervised span of exactly `[answer token, <|im_end|>]` whose token is in a label class. Other rows get
  cross-entropy only.
- After a run, `margin.n_answer_rows` must equal epochs x yes/no items in the draw.
- `kind`, `weight`, `teacher`, `n_answer_rows`, `mean_penalty`, `mean_margin_gap` and `script_sha256` are read downstream, so
  do not rename them.
