"""T3-LS: matched-cap label smoothing. Copy to ladder/ next to train_distill.py. GPU. NOT RUN: written without access to the GPU,
to torch, or to the pilot's tokenizer settings. Run the wiring check below before any real run.

Same structure as train_distill.py: it patches the pilot's wrap_lora so the returned model, while training, replaces the
supervised-token cross-entropy by one whose ANSWER position (the first supervised token) has a soft target:
gold token gets mass c, the remaining 1 - c is shared equally by the other valid answer tokens. All other supervised tokens
(for example the end-of-turn token) keep the ordinary one-hot target. That is the label-smoothing analogue of the anchor,
with the same cap at every item instead of a cap set by what the base model believed.

  py train_labelsmooth.py --config configs/T3_LSA.json --rung LSA --seed 0        # cap and tokenizer from the config's model
  py train_labelsmooth.py --config configs/T3_LSA.json --rung LSA --seed 0 --cap 0.79  # explicit override, Qwen only
  py train_labelsmooth.py --config configs/distill_smoke.json --rung LSSMOKE --seed 0 --set epochs=1 --skip-eval --cap 0.8   # wiring check

WIRE-UP CHECKS before trusting a run:
  1. The valid answer tokens must match the ones the evaluation uses for conf_norm. The default builds them from the tokenizer:
     yes/no (with and without leading space, both cases) and the letters in --mc-letters. If eval_rung.py defines them differently,
     edit build_valid_sets() to import that definition instead. A mismatch silently puts the leftover mass on the wrong tokens.
  2. train.json gets a `label_smoothing` block with n_answer_rows. If it is 0 the soft target never ran and the script exits.
  3. After training, check on the training items that the mean gold probability is close to --cap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# The cap is matched to a base model's mean gold probability p_bar, c = (1 + lambda * p_bar) / (1 + lambda) with lambda = 1,
# taken at the answer position on the base model. It is a property of the model, not of the recipe: 0.7755 from p_bar = 0.551
# on Qwen2.5-VL-3B (D1 memo). A model without an entry has no derived cap, so --cap is then mandatory rather than silently
# reusing Qwen's. The tokenizer is the model's own: InternVL3.5 ships a Qwen2 tokenizer anyway, but the default should not
# have to know that.
MODEL_CAPS = {
    "qwen25vl_3b": dict(hf="Qwen/Qwen2.5-VL-3B-Instruct", cap=0.7755),
    "internvl35_2b": dict(hf="OpenGVLab/InternVL3_5-2B-HF", cap=None),
    "qwen3vl_2b": dict(hf="Qwen/Qwen3-VL-2B-Instruct", cap=None),
}
CAPS = {k: v["cap"] for k, v in MODEL_CAPS.items()}


def target_masses(gold_id, yes_ids, no_ids, letter_ids, c):
    """Pure function. Returns {token_id: mass} for the answer position, or None if gold is not an answer token.
    Gold gets c. The other valid answers share 1 - c equally. Variants of the gold answer itself get nothing."""
    gold_id = int(gold_id)
    if gold_id in yes_ids:
        others = [i for i in no_ids if i not in yes_ids]
    elif gold_id in no_ids:
        others = [i for i in yes_ids if i not in no_ids]
    elif gold_id in letter_ids:
        others = [i for i in letter_ids if i != gold_id]
    else:
        return None
    if not others:
        return None
    m = {gold_id: float(c)}
    for i in others:
        m[int(i)] = (1.0 - c) / len(others)
    return m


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


def install_smoothing(pilot_dir, cap, tokenizer_name, mc_letters):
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
    stats = {"answer_rows": 0, "rows": 0, "gold_logp_sum": 0.0}

    def wrap(*wargs, **wkw):
        pm = original(*wargs, **wkw)
        fwd = pm.forward

        def forward(*args, **kw):
            out = fwd(*args, **kw)
            labels = kw.get("labels")
            if not pm.training or labels is None:
                return out
            lab = labels[:, 1:]
            mask = lab != -100
            logits = out.logits[:, :-1].float()
            logp = F.log_softmax(logits[mask], dim=-1)          # (n_tok, V)
            gold = lab[mask]                                     # (n_tok,)
            ce = -logp.gather(1, gold[:, None]).squeeze(1)       # ordinary per-token CE
            # first supervised position of every sequence = the answer token
            first = (mask.int().cumsum(1) == 1) & mask
            first_rows = first[mask]                             # which of the n_tok rows are answer rows
            row_loss = ce.clone()
            for r in torch.nonzero(first_rows).flatten().tolist():
                m = target_masses(int(gold[r]), yes_ids, no_ids, letter_ids, cap)
                if m is None:
                    continue
                ids = torch.tensor(list(m.keys()), device=logp.device)
                w = torch.tensor(list(m.values()), device=logp.device, dtype=logp.dtype)
                row_loss[r] = -(w * logp[r, ids]).sum()
                stats["answer_rows"] += 1
            stats["rows"] += int(gold.numel())
            stats["gold_logp_sum"] += float((-ce).exp().mean().detach())
            out.loss = row_loss.mean()
            return out

        pm.forward = forward
        return pm

    pilot_cli.wrap_lora = wrap
    return stats


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--cap", type=float, default=None,
                    help="gold-token target mass at the answer position (0 < cap < 1). Default: CAPS[hf id] of the config's model")
    ap.add_argument("--tokenizer", default=None, help="default: the config's model's own tokenizer (registry hf id)")
    ap.add_argument("--mc-letters", default="ABCD")
    ap.add_argument("--skip-eval", action="store_true")
    own, rest = ap.parse_known_args()
    if own.cap is not None:
        assert 0 < own.cap < 1, "--cap must be between 0 and 1"
    from config import setup, SUPPORTED_SEEDS

    def extra(p):
        p.add_argument("--rung", required=True)
        p.add_argument("--seed", type=int)
        p.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)

    sys.argv = [sys.argv[0], *rest]
    cfg, paths, args = setup("Matched-cap label smoothing arm", extra)
    if args.seed is not None:
        if cfg.seeds is not None:
            assert args.seed in cfg.seeds
        assert args.seed in SUPPORTED_SEEDS
        cfg.seed = args.seed
    # per-model defaults: the cap is matched to a base model's mean gold probability, so it cannot be shared across models
    hf = MODEL_CAPS.get(cfg.model)
    assert hf is not None, f"no cap registered for model {cfg.model!r}; known: {sorted(MODEL_CAPS)}. Add one, or pass --cap."
    cap_value = own.cap if own.cap is not None else CAPS.get(cfg.model)
    assert cap_value is not None, (f"no --cap given and none registered for model {cfg.model!r}: the cap is derived from that"
                                  f" model's base mean gold probability (see t3_cap_check.py), so it is per model")
    assert 0 < cap_value < 1, "--cap must be between 0 and 1"
    tok_name = own.tokenizer or hf
    stats = install_smoothing(paths.pilot, cap_value, tok_name, own.mc_letters)
    print(f"label smoothing: model {cfg.model} ({hf}), tokenizer {tok_name}, cap {cap_value}, remaining mass shared by the other valid answers")
    sys.argv = [str(ROOT / "train_rung.py"), *rest]
    runpy.run_path(str(ROOT / "train_rung.py"), run_name="__main__")

    tj = Path(paths.rung(args.rung)[0]) / "train.json"
    res = json.load(open(tj))
    res["label_smoothing"] = {"cap": own.cap, "answer_rows": stats["answer_rows"], "tokenizer": own.tokenizer,
                              "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]}
    json.dump(res, open(tj, "w"), indent=2)
    print(f"answer rows smoothed: {stats['answer_rows']} -> recorded in {tj}")
    if stats["answer_rows"] == 0:
        sys.exit("no answer row was smoothed: the patch did not run or no gold token matched the valid sets. Nothing useful was trained.")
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
