"""OE: one run's open-ended answers (PREREG_NOTE_OE_OPEN_ENDED.md). GPU.

  py eval_oe.py --rung R0       # the base model
  py eval_oe.py --rung CRT      # outputs/ladder/qwen25vl_3b/CRT/adapter

Per item: the greedy answer and its sequence probability, then N_SAMPLES answers sampled at temperature 1. The prompt is
the one the models were trained with. Writes outputs/oe/qwen25vl_3b/<rung>/answers.jsonl, one line per item, and resumes
from it. Nothing is scored here. Normally started by run_oe.py.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oe_lib as L

CONFIG = "configs/ladder_all.json"


def sample_seed(uid: str) -> int:
    return int(hashlib.md5(("oe|" + uid).encode()).hexdigest()[:8], 16)


def answer_item(runner, it: dict, n: int = L.N_SAMPLES) -> dict:
    import torch
    from PIL import Image
    from e0.battery import PROMPT_BINARY
    from e0.model import GEN_GREEDY
    msg = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_BINARY.format(q=it["question"])}]}
    with torch.no_grad():
        enc = runner.prep([msg], Image.open(it["path"]).convert("RGB")); k = enc["input_ids"].shape[1]
        out = runner.model.generate(**enc, max_new_tokens=L.MAX_NEW_TOKENS, output_logits=True, return_dict_in_generate=True, **GEN_GREEDY)
        gen = out.sequences[0, k:].tolist()
        text, m = runner._decode(gen)
        used = min(m + 1, len(gen))                                  # the answer's tokens and its end token, if it ended
        lp = sum(float(torch.log_softmax(out.logits[t][0].float(), -1)[gen[t]]) for t in range(used))
        torch.manual_seed(sample_seed(it["uid"]))
        s = runner.model.generate(**enc, max_new_tokens=L.MAX_NEW_TOKENS, do_sample=True, temperature=L.TEMPERATURE, top_p=1.0, top_k=0,
                                  repetition_penalty=1.0, num_return_sequences=n)
    return {"uid": it["uid"], "text": text, "logprob": lp, "n_tokens": m, "ended": m < len(gen),
            "samples": [runner._decode(x[k:].tolist())[0] for x in s]}


def run(runner, items: list, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True); f = out_dir / "answers.jsonl"
    done = {json.loads(l)["uid"] for l in open(f, encoding="utf-8") if l.strip()} if f.exists() else set()
    todo, t0 = [it for it in items if it["uid"] not in done], time.time()
    print(f"[oe] {out_dir.name}: {len(done)} done, {len(todo)} to do", flush=True)
    with open(f, "a", encoding="utf-8") as h:
        for i, it in enumerate(todo, 1):
            h.write(json.dumps(answer_item(runner, it), ensure_ascii=False) + "\n"); h.flush()
            if i % 100 == 0 or i == len(todo):
                r = (time.time() - t0) / i
                print(f"[oe] {out_dir.name} {i}/{len(todo)}  {r:.2f} s per item, {r * (len(todo) - i) / 60:.0f} min left", flush=True)
    return len(todo)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--rung", required=True, choices=L.RUNS); a = ap.parse_args(argv)
    from config import LPaths, add_import_paths, load_config
    cfg = load_config(str(L.HERE / CONFIG)); paths = LPaths(cfg); add_import_paths(paths)
    import torch
    from eval_rung import e0_config
    from eval_e1 import make_runner
    items = L.load_frozen()
    runner, adapter = make_runner(a.rung, e0_config(cfg, paths), {}, paths)
    out = L.OUT / a.rung; run(runner, items, out)
    json.dump({"rung": a.rung, "n_items": len(items), "items_sha256": L.items_sha256(items), "adapter": str(adapter) if adapter else None,
               "n_samples": L.N_SAMPLES, "temperature": L.TEMPERATURE, "max_new_tokens": L.MAX_NEW_TOKENS, "model": runner.spec["hf"],
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}, open(out / "run_info.json", "w"), indent=2)
    print("[oe] done ->", out)


if __name__ == "__main__":
    main()
