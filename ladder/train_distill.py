"""Base-anchored distillation arm (see the distillation prereg addendum). GPU.

Plain LoRA training is the pilot's own cmd_train, run exactly as train_rung.py runs it. This script only changes
one thing: the model returned by the pilot's wrap_lora gets a forward that, during training, adds

    kl_weight * KL( softmax(base logits) || softmax(student logits) )     on the supervised answer tokens

where the "base" teacher is the SAME network with the LoRA adapter disabled (no second copy in memory; this is the
mode the pilot measured at 8.82 GB, 1.34x train time). Everything else (data draw, seeding, schedule, loss masking,
LoRA setup) is unchanged, so the rung's draw is identical to the plain-LoRA rung of the same size and seed.
pilot/src/cli.py and common.py are not modified, so the recorded pilot_src fingerprints stay valid.

  py train_distill.py --config configs/distill.json --rung DIST500 --seed 0           # train, then full evaluation
  py train_distill.py --config configs/distill_smoke.json --rung DISTSMOKE --seed 0 --set epochs=1 --skip-eval   # wiring check

One weight only (1.0, the pilot's default; no sweep). train.json gets a `distill` block with the weight and the
mean KL to the base measured during training: a mean KL of about 0 would mean the penalty never mattered.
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


def split_args(argv):
    """-> (own, rest): own = {kl_weight, skip_eval}; rest = everything train_rung.py / eval_rung.py understand."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--skip-eval", action="store_true")
    own, rest = ap.parse_known_args(argv)
    return own, rest


def install_kl(pilot_dir, weight):
    """Patch the pilot's wrap_lora so the returned model adds the KL-to-base term while training. Returns stats."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(pilot_dir))
    from src import cli as pilot_cli
    assert hasattr(pilot_cli, "wrap_lora"), "the pilot has no wrap_lora to patch; read pilot/src/cli.py cmd_train"
    original = pilot_cli.wrap_lora
    stats = {"kl_sum": 0.0, "kl_n": 0}

    def wrap_with_kl(*wargs, **wkw):                 # accept whatever signature the pilot calls it with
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
            m = labels[:, 1:] != -100
            s = out.logits[:, :-1][m].float()
            t = t_logits[:, :-1][m].float()
            kl = F.kl_div(F.log_softmax(s, -1), F.softmax(t, -1), reduction="batchmean")
            out.loss = out.loss + weight * kl
            stats["kl_sum"] += float(kl.detach())
            stats["kl_n"] += 1
            return out

        pm.forward = forward
        return pm

    pilot_cli.wrap_lora = wrap_with_kl
    return stats


def main():
    own, rest = split_args(sys.argv[1:])
    from config import SUPPORTED_SEEDS, setup

    def extra(ap):                                   # same arguments train_rung.py declares, so setup() accepts them
        ap.add_argument("--rung", required=True)
        ap.add_argument("--seed", type=int)
        ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)

    sys.argv = [sys.argv[0], *rest]
    cfg, paths, args = setup("Distillation arm", extra)
    if args.seed is not None:                        # same rule as train_rung.py / eval_rung.py
        if cfg.seeds is not None:
            assert args.seed in cfg.seeds, f"--seed {args.seed} not in config seeds {cfg.seeds}"
        assert args.seed in SUPPORTED_SEEDS, f"seeds are {SUPPORTED_SEEDS} only"
        cfg.seed = args.seed
    stats = install_kl(paths.pilot, own.kl_weight)
    print(f"distillation: kl_weight {own.kl_weight}, teacher = adapter off (same network)")
    sys.argv = [str(ROOT / "train_rung.py"), *rest]
    runpy.run_path(str(ROOT / "train_rung.py"), run_name="__main__")      # the unchanged training stage

    rung_dir = paths.rung(args.rung)[0]
    tj = Path(rung_dir) / "train.json"
    res = json.load(open(tj))
    mean_kl = stats["kl_sum"] / max(stats["kl_n"], 1)
    res["distill"] = {"kl_weight": own.kl_weight, "teacher": "adapter_off", "mean_kl_to_base": round(mean_kl, 5),
                      "kl_steps": stats["kl_n"], "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]}
    json.dump(res, open(tj, "w"), indent=2)
    print(f"mean KL to base over training: {mean_kl:.5f} on {stats['kl_n']} micro-steps -> recorded in {tj}")
    if stats["kl_n"] == 0:
        sys.exit("the KL term never ran: the patched wrap_lora was not used. Nothing was trained with the penalty.")
    if not own.skip_eval:
        fwd = []
        if args.config:
            fwd += ["--config", args.config]
        for kv in args.set:
            fwd += ["--set", kv]
        cmd = [sys.executable, str(ROOT / "eval_rung.py"), *fwd, "--rung", args.rung, "--seed", str(cfg.seed)]
        print("\n######## eval_rung.py --rung", args.rung, flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(f"eval_rung.py failed (exit {rc}); rerun it alone with the same arguments")


if __name__ == "__main__":
    main()
