"""T4/M1: one-sided margin penalty. Copy to ladder/ next to train_distill.py. GPU. NOT RUN yet.

The anchor (train_distill.py) adds lambda * KL(p_base || p_theta) on every supervised token. M1 keeps the
cross-entropy and replaces the KL with a one-sided squared-margin penalty at the answer position:

    CE + weight * mean_over_answers( max(0, m_theta - m_base)^2 )
    m = log p(gold) - max_{other valid answer} log p(other)

m_base comes from the same network with the adapter disabled (as in train_distill.py). The penalty is zero
when the student's margin is no larger than the base's, so it removes over-sharpening without forcing the
student to copy a base margin that is already too large. That is the term A1 and A12 point at: k > 1 with b
near 0 and a small not-removable part.

  py train_margin.py --config configs/T4_m1.json --rung M1 --seed 0
  py train_margin.py --config configs/distill_smoke.json --rung M1SMOKE --seed 0 --set epochs=1 --skip-eval

WIRE-UP CHECKS before trusting a run:
  1. The valid answer tokens must match the ones the evaluation uses for conf_norm. The default builds them
     from the tokenizer: yes/no (with and without leading space, both cases) and the letters in --mc-letters.
     If eval_rung.py defines them differently, edit build_valid_sets() to import that definition instead.
  2. train.json gets a `margin` block with n_answer_rows. If it is 0 the penalty never ran and the script exits.
  3. After training, check on the training items that the mean margin gap is near 0 where the base was
     sharper and positive where the student was sharper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def other_answers(gold_id, yes_ids, no_ids, letter_ids):
    """Return the valid answer tokens that are not the gold answer, or None if gold is not a valid answer."""
    gold_id = int(gold_id)
    if gold_id in yes_ids:
        return sorted(int(i) for i in no_ids if i not in yes_ids)
    if gold_id in no_ids:
        return sorted(int(i) for i in yes_ids if i not in no_ids)
    if gold_id in letter_ids:
        return sorted(int(i) for i in letter_ids if i != gold_id)
    return None


def margin_penalty(m_student, m_base):
    """One-sided squared-margin penalty: 0 when the student is no sharper than the base, else (m_s - m_b)^2.

    Works on Python floats, numpy scalars/arrays and torch tensors (the training loop passes 0-dim tensors).
    """
    d = m_student - m_base
    if hasattr(d, "clamp"):
        return d.clamp(min=0.0) ** 2
    return np.maximum(d, 0.0) ** 2


def build_valid_sets(tokenizer, mc_letters):
    def single(strings):
        ids = set()
        for s in strings:
            t = tokenizer.encode(s, add_special_tokens=False)
            if len(t) == 1:
                ids.add(int(t[0]))
        return ids

    yes = single(["Yes", "yes", " Yes", " yes", "YES"])
    no = single(["No", "no", " No", " no", "NO"])
    letters = single(list(mc_letters))
    return yes, no, letters


def install_margin(pilot_dir, weight, tokenizer_name, mc_letters):
    """Patch the pilot's wrap_lora so the returned model adds the one-sided margin penalty while training."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    sys.path.insert(0, str(pilot_dir))
    from src import cli as pilot_cli

    assert hasattr(pilot_cli, "wrap_lora"), "the pilot has no wrap_lora to patch; read pilot/src/cli.py cmd_train"
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    yes_ids, no_ids, letter_ids = build_valid_sets(tok, mc_letters)
    print(f"valid answer tokens: yes {sorted(yes_ids)}, no {sorted(no_ids)}, letters {sorted(letter_ids)}")
    original = pilot_cli.wrap_lora
    stats = {"answer_rows": 0, "penalty_sum": 0.0, "gap_sum": 0.0, "rows": 0}

    def wrap(*wargs, **wkw):
        pm = original(*wargs, **wkw)
        fwd = pm.forward

        def forward(*args, **kw):
            out = fwd(*args, **kw)
            labels = kw.get("labels")
            if not pm.training or labels is None:
                return out
            teacher_kw = {k: v for k, v in kw.items() if k != "labels"}
            with torch.no_grad():
                with pm.disable_adapter():
                    t_logits = fwd(*args, **teacher_kw).logits
            lab = labels[:, 1:]
            mask = lab != -100
            s = out.logits[:, :-1].float()[mask]          # (n_tok, V)
            t = t_logits[:, :-1].float()[mask]
            gold = lab[mask]                              # (n_tok,)
            s_logp = F.log_softmax(s, dim=-1)
            t_logp = F.log_softmax(t, dim=-1)
            # first supervised position of every sequence = the answer token
            first = (mask.int().cumsum(1) == 1) & mask
            rows = torch.nonzero(first[mask]).flatten().tolist()
            penalties, gaps = [], []
            for r in rows:
                g = int(gold[r])
                others = other_answers(g, yes_ids, no_ids, letter_ids)
                if not others:
                    continue
                ids = torch.tensor(others, device=s_logp.device)
                ms = s_logp[r, g] - s_logp[r, ids].max()
                mt = t_logp[r, g] - t_logp[r, ids].max()
                penalties.append(margin_penalty(ms, mt))
                gaps.append(ms - mt)
                stats["answer_rows"] += 1
            if penalties:
                penalty = torch.stack(penalties).mean()
                out.loss = out.loss + weight * penalty
                stats["penalty_sum"] += float(penalty.detach())
                stats["gap_sum"] += float(torch.stack(gaps).mean().detach())
            stats["rows"] += int(gold.numel())
            return out

        pm.forward = forward
        return pm

    pilot_cli.wrap_lora = wrap
    return stats


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--margin-weight", type=float, default=1.0, help="weight on the one-sided squared-margin penalty")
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
    stats = install_margin(paths.pilot, own.margin_weight, own.tokenizer, own.mc_letters)
    print(f"margin penalty: weight {own.margin_weight}, teacher = adapter off, one-sided at the answer position")
    sys.argv = [str(ROOT / "train_rung.py"), *rest]
    runpy.run_path(str(ROOT / "train_rung.py"), run_name="__main__")

    tj = Path(paths.rung(args.rung)[0]) / "train.json"
    res = json.load(open(tj))
    res["margin"] = {
        "kind": "one_sided",
        "weight": own.margin_weight,
        "teacher": "adapter_off",
        "n_answer_rows": stats["answer_rows"],
        "mean_penalty": round(stats["penalty_sum"] / max(stats["answer_rows"], 1), 6),
        "mean_margin_gap": round(stats["gap_sum"] / max(stats["answer_rows"], 1), 6),
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
    }
    json.dump(res, open(tj, "w"), indent=2)
    print(f"margin rows: {stats['answer_rows']}, mean penalty {res['margin']['mean_penalty']:.5f}, "
          f"mean gap {res['margin']['mean_margin_gap']:.5f} -> recorded in {tj}")
    if stats["answer_rows"] == 0:
        sys.exit("no answer row got the margin penalty: the patch did not run or no gold token matched the valid sets. Nothing useful was trained.")
    if not own.skip_eval:
        fwd = []
        if args.config:
            fwd += ["--config", args.config]
        for kv in args.set:
            fwd += ["--set", kv]
        cmd = [sys.executable, str(ROOT / "eval_rung.py"), *fwd, "--rung", args.rung, "--seed", str(cfg.seed)]
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(f"eval_rung.py failed (exit {rc})")


if __name__ == "__main__":
    main()
