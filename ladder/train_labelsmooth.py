"""T3-LS: matched-cap label smoothing, model-aware version. GPU for training; cap/tokenizer resolution and the smoothing
math are pure Python, unit-tested on CPU in ladder/tests/test_d2_wiring.py.

Status: the committed Qwen LSA arms (outputs/ladder/qwen25vl_3b/LSA*) were trained with analysis_code/train_labelsmooth.py,
the Qwen-only original of this script; a test keeps the two copies' target_masses in agreement. This ladder copy adds
per-model cap/tokenizer resolution for D2 and has not yet produced a training run itself.

Same structure as train_distill.py: it patches the pilot's wrap_lora so the returned model, while training, replaces the
supervised-token cross-entropy by one whose ANSWER position (the first supervised token) has a soft target:
gold token gets mass c, the remaining 1 - c is shared equally by the other valid answer tokens. All other supervised tokens
(for example the end-of-turn token) keep the ordinary one-hot target. That is the label-smoothing analogue of the anchor,
with the same cap at every item instead of a cap set by what the base model believed.

  py train_labelsmooth.py --config configs/T3_LSA.json --rung LSA --seed 0        # Qwen: cap and tokenizer from MODEL_CAPS
  py train_labelsmooth.py --config configs/d2_internvl35_lsa.json --rung LSA --seed 0 --cap <derived>  # D2: --cap is mandatory until InternVL's cap is derived
  py train_labelsmooth.py --config configs/distill_smoke.json --rung LSSMOKE --seed 0 --set epochs=1 --skip-eval --cap 0.8   # wiring check

D2 ORDERING (internvl35_2b): R0 eval of the base model -> analysis_code/t3_cap_check.py derives the cap from the base mean
gold probability p_bar, c = (1 + lambda * p_bar) / (1 + lambda) -> run LSA with that --cap. MODEL_CAPS[internvl35_2b] stays
None until the derived number exists; Qwen's 0.7755 must not be borrowed.

WIRE-UP CHECKS before trusting a run:
  1. The valid answer tokens should match the ones the evaluation uses for conf_norm. E0 builds them with
     Runner._label_ids(["yes", "no", "A", "B", "C", "D", "E", "F"]) (case variants, optional leading space, decode-checked);
     build_valid_sets here keeps single-token yes/no variants and the letters in --mc-letters (default ABCD, which preserves
     the committed Qwen runs). Compare the printed token ids per model before running; a mismatch silently puts the leftover
     mass on the wrong tokens.
  2. train.json gets a `label_smoothing` block with the RESOLVED cap and tokenizer (not the raw CLI values) and answer_rows.
     If answer_rows is 0 the soft target never ran and the script exits.
  3. After training, check on the training items that the mean gold probability is close to the cap.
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
    "internvl35_2b": dict(hf="OpenGVLab/InternVL3_5-2B-HF", cap=0.8124),   # base_gold_prob.py, 253 items, p_bar 0.6248
    "qwen3vl_2b": dict(hf="Qwen/Qwen3-VL-2B-Instruct", cap=0.8161),        # base_gold_prob.py, 253 items, p_bar 0.6322
}


def resolve_smoothing(model, cap=None, tokenizer=None):
    """Effective cap and tokenizer for one run. Pure (no torch, no IO) so the wiring is testable without a GPU.

    `cap`/`tokenizer` are the raw CLI values; the registry supplies the per-model defaults. An unregistered model is
    allowed only with an explicit cap AND tokenizer. Returns dict(cap, cap_source, tokenizer, tokenizer_source, model_hf);
    the sources say whether each value came from the CLI or the registry, for train.json provenance."""
    entry = MODEL_CAPS.get(model)
    model_hf = entry["hf"] if entry else None
    cap_value = cap if cap is not None else (entry["cap"] if entry else None)
    if cap_value is None:
        if entry is None:
            raise ValueError(f"no cap registered for model {model!r}; known: {sorted(MODEL_CAPS)}. "
                             "For an unregistered model pass both --cap and --tokenizer.")
        raise ValueError(f"no --cap given and none registered for model {model!r}: the cap is derived from that model's base "
                         "mean gold probability (analysis_code/t3_cap_check.py), so it is per model. Derive it from the R0 run "
                         "and pass --cap; do not reuse another model's cap.")
    if not 0 < cap_value < 1:
        raise ValueError(f"--cap must be between 0 and 1, got {cap_value}")
    tok_name = tokenizer or model_hf
    if tok_name is None:
        raise ValueError(f"model {model!r} is not in MODEL_CAPS, so its tokenizer is unknown; pass --tokenizer <hf id or path>")
    return dict(cap=cap_value, cap_source="cli" if cap is not None else "registry",
                tokenizer=tok_name, tokenizer_source="cli" if tokenizer else "registry", model_hf=model_hf)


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


def split_args(argv=None):
    """This wrapper's own flags, and the rest, which go to config.setup here and then unchanged to train_rung.py."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--cap", type=float, default=None,
                    help="gold-token target mass at the answer position (0 < cap < 1). Default: the registered cap for the "
                         "config's model key in MODEL_CAPS; mandatory for models whose registered cap is still None")
    ap.add_argument("--tokenizer", default=None,
                    help="HF id or path. Default: the config's model's own tokenizer (its registry hf id). An unregistered "
                         "model needs both --cap and --tokenizer")
    ap.add_argument("--mc-letters", default="ABCD",
                    help="letters whose single-token ids share the leftover mass. E0's conf_norm labels run A-F; the ABCD "
                         "default preserves the committed Qwen runs, so check the battery options and tokenizer per model")
    ap.add_argument("--skip-eval", action="store_true")
    return ap.parse_known_args(argv)


def main():
    own, rest = split_args()
    from config import setup, SUPPORTED_SEEDS
    from train_rung import extra   # train_rung.py's own flags (incl. --save-epochs), so everything in `rest` it accepts parses here too

    sys.argv = [sys.argv[0], *rest]
    cfg, paths, args = setup("Matched-cap label smoothing arm", extra)
    if args.seed is not None:
        if cfg.seeds is not None and args.seed not in cfg.seeds:
            raise SystemExit(f"--seed {args.seed} is not in the config's seeds {cfg.seeds}")
        if args.seed not in SUPPORTED_SEEDS:
            raise SystemExit(f"--seed must be one of {SUPPORTED_SEEDS}")
        cfg.seed = args.seed
    # per-model defaults: the cap is matched to a base model's mean gold probability, so it cannot be shared across models
    try:
        sm = resolve_smoothing(cfg.model, own.cap, own.tokenizer)
    except ValueError as e:
        raise SystemExit(str(e))
    stats = install_smoothing(paths.pilot, sm["cap"], sm["tokenizer"], own.mc_letters)
    print(f"label smoothing: model {cfg.model} ({sm['model_hf'] or 'unregistered'}), tokenizer {sm['tokenizer']} "
          f"({sm['tokenizer_source']}), cap {sm['cap']} ({sm['cap_source']}), remaining mass shared by the other valid answers")
    sys.argv = [str(ROOT / "train_rung.py"), *rest]
    runpy.run_path(str(ROOT / "train_rung.py"), run_name="__main__")

    tj = Path(paths.rung(args.rung)[0]) / "train.json"
    res = json.load(open(tj))
    res["label_smoothing"] = {"cap": sm["cap"], "cap_source": sm["cap_source"],
                              "tokenizer": sm["tokenizer"], "tokenizer_source": sm["tokenizer_source"],
                              "model": cfg.model, "model_hf": sm["model_hf"], "mc_letters": own.mc_letters,
                              "answer_rows": stats["answer_rows"],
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
