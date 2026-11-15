"""Did a retrained adapter reproduce the committed one? CPU only, no evaluation needed.

For each pair (retrain, original) compare the two train.json files: same data (first ids, composition, pool hash),
same schedule (n_train, epochs, optimizer steps) and the same recorded losses (first and last epoch, 4 decimals).
Training here is deterministic: R2RT reproduced R2's battery metrics to every printed digit, so equal losses
are a strong fingerprint that the weights are the same. A FAIL means the retrain is only a replicate and must be
reported as one.

  py check_retrain.py
  py check_retrain.py --model-dir outputs/ladder/qwen25vl_3b
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIRS = [("R2RT", "R2"), ("R2s1RT", "R2s1"), ("R2s2RT", "R2s2"), ("CRT", "C"), ("C1RT", "C1"), ("C2RT", "C2")]
SAME = ["n_train", "epochs", "optimizer_steps", "accum", "lr", "rank", "composition", "pool_sha256", "first_ids",
        "first_epoch_loss", "last_epoch_loss"]


def compare(new, old):
    return [k for k in SAME if new.get(k) != old.get(k)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(ROOT / "outputs/ladder/qwen25vl_3b"))
    a = ap.parse_args()
    mdir = Path(a.model_dir)
    bad = 0
    for new, old in PAIRS:
        tn, to = mdir / new / "train.json", mdir / old / "train.json"
        if not tn.exists():
            print(f"{new:8s} vs {old:5s}: NOT RETRAINED YET"); bad += 1; continue
        diff = compare(json.load(open(tn)), json.load(open(to)))
        weights = (mdir / new / "adapter" / "adapter_model.safetensors").exists()
        status = "PASS" if not diff and weights else "FAIL"
        bad += status == "FAIL"
        print(f"{new:8s} vs {old:5s}: {status}" + (f" (differs in {diff})" if diff else "") + ("" if weights else " (no adapter weights)"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
