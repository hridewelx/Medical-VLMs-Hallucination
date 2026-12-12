"""T4/M1 entry point: one-sided margin penalty at the answer position. GPU. NOT RUN yet.
Canonical location: ladder/train_margin.py (delete analysis_code/train_margin.py). The logic lives in ladder/m1/;
read ladder/m1/README.md first. This file only parses the CLI, runs the trainer, and writes the result.

  py train_margin.py --config configs/T4_m1.json --rung M1 --seed 0
  py train_margin.py --config configs/distill_smoke.json --rung M1SMOKE --seed 0 --set epochs=1 --skip-eval
A queue config that passes --margin-weight overrides DEFAULT_WEIGHT.

Defaults are the M1 arm (class-level margin, penalty per supervised token, weight 0.10; PREREG_NOTE_M1_class_margin.md).
M1REG is the registered weight and normaliser of PREREG_ADDENDUM_2026-12.md (weight 1.0, mean over answer rows) with the
margin read at class level, as fixed in PREREG_NOTE_M1REG_reading.md. The token level cannot run on these labels: the base
writes `Yes`/`No`, most labels write `yes`/`no`, and penalty_term refuses such rows (see that note, section 3).

  py train_margin.py --config configs/T4_m1reg.json --rung M1REG --seed 0 --margin-weight 1.0 --margin-level class --margin-norm row
"""
from __future__ import annotations

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from m1 import install_margin, margin_block, suspect_skips        # noqa: E402
from m1.legacy import build_valid_sets, other_answers             # noqa: E402,F401  (old imports keep working)
from m1.margin import margin_penalty                              # noqa: E402,F401  (old imports keep working)

DEFAULT_WEIGHT = 0.10   # matched-mean-confidence weight, pinned in the dated prereg note; one value, no sweep


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--margin-weight", type=float, default=DEFAULT_WEIGHT, help="weight on the margin penalty")
    ap.add_argument("--margin-level", choices=["class", "token"], default="class",
                    help="class: logsumexp over the gold class vs the best other class (default, the arm run so far); "
                         "token: gold token vs the best other valid answer token (refused when the base writes another casing; "
                         "see PREREG_NOTE_M1REG_reading.md)")
    ap.add_argument("--margin-norm", choices=["token", "row"], default="token",
                    help="token: divide the summed row penalties by supervised tokens (default); row: by answer rows (registered)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--mc-letters", default="ABCD")
    ap.add_argument("--skip-eval", action="store_true")
    own, rest = ap.parse_known_args()
    assert own.margin_weight > 0, "--margin-weight must be positive"
    from config import SUPPORTED_SEEDS, setup

    def extra(p):
        p.add_argument("--rung", required=True)
        p.add_argument("--seed", type=int)
        p.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)

    sys.argv = [sys.argv[0], *rest]
    cfg, paths, args = setup("One-sided margin arm (T4/M1)", extra)
    if args.seed is not None:
        if cfg.seeds is not None:
            assert args.seed in cfg.seeds
        assert args.seed in SUPPORTED_SEEDS
        cfg.seed = args.seed
    stats = install_margin(paths.pilot, own.margin_weight, own.tokenizer, own.mc_letters,
                           level=own.margin_level, norm=own.margin_norm)
    print(f"margin penalty: weight {own.margin_weight}, {own.margin_level} level, teacher = adapter off, "
          f"per {'supervised token' if own.margin_norm == 'token' else 'answer row'}")
    sys.argv = [str(ROOT / "train_rung.py"), *rest]
    runpy.run_path(str(ROOT / "train_rung.py"), run_name="__main__")

    tj = Path(paths.rung(args.rung)[0]) / "train.json"
    res = json.load(open(tj))
    res["margin"] = blk = margin_block(stats, own.margin_weight, __file__, own.margin_level, own.margin_norm)
    json.dump(res, open(tj, "w"), indent=2)
    print(f"margin rows: {blk['n_answer_rows']} of {blk['n_first_rows']} sequences, by label {blk['answer_rows_by_label']}, "
          f"mean penalty {blk['mean_penalty']:.5f}, mean gap {blk['mean_margin_gap']:.5f} -> {tj}")
    if blk["n_answer_rows"] == 0:
        sys.exit("no answer row got the penalty: the patch did not run or no gold token matched a class. Nothing useful was trained.")
    if suspect_skips(stats):
        sys.exit(f"single-token answers {suspect_skips(stats)} are labels but matched no class: a class is missing a variant.")
    if any(k not in ("yes", "no") for k in blk["answer_rows_by_label"]):
        print(f"WARNING: rows matched MC letters {blk['answer_rows_by_label']}; the 500-item draw should be yes/no only.")
    if not own.skip_eval:
        fwd = (["--config", args.config] if args.config else []) + [x for kv in args.set for x in ("--set", kv)]
        rc = subprocess.call([sys.executable, str(ROOT / "eval_rung.py"), *fwd, "--rung", args.rung, "--seed", str(cfg.seed)])
        if rc != 0:
            sys.exit(f"eval_rung.py failed (exit {rc})")


if __name__ == "__main__":
    main()
