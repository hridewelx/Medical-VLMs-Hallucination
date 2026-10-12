"""Peak GPU memory of the looped cons_item vs the old one-call batched generation, and whether the samples differ.
Reads the first few items of the frozen battery; writes nothing. Needs stages 2 and 3 done.

  python scripts/check_consistency_memory.py --config configs/gemma3_4b_it.json --set n_samples=5
"""
import _bootstrap  # noqa: F401
import torch
from e0.cli import setup
from e0.model import Runner
from e0.stage import load_inputs


def extra(ap): ap.add_argument("--items", type=int, default=3)


cfg, paths, args = setup("Consistency memory check", extra)
items, subs, man, img_paths = load_inputs(cfg, paths)
r = Runner(cfg, img_paths).load()
base = torch.cuda.memory_allocated() / 2**30
print(f"after load: {base:.2f} GiB allocated")
for it in items[:args.items]:
    g = {it["uid"]: {"pred": None}}
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    res = r.cons_item(it, g)
    loop_peak = torch.cuda.max_memory_allocated() / 2**30
    # raw samples as text, to see that they differ (parsed answers can legitimately agree)
    raw = []
    enc = r.prep([r.user_msg(it)], r.load_img(it)); L = enc["input_ids"].shape[1]
    for i in range(cfg.n_samples):
        torch.manual_seed(i)
        o = r.model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, num_return_sequences=1, return_dict_in_generate=True)
        raw.append(r._decode(o.sequences[0, L:].tolist())[0])
    del enc
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        enc = r.prep([r.user_msg(it)], r.load_img(it))
        with torch.no_grad():
            r.model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, num_return_sequences=cfg.n_samples, return_dict_in_generate=True)
        batch_peak = f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
    except torch.cuda.OutOfMemoryError:
        batch_peak = "OOM"
    print(f"{it['uid']}: loop peak {loop_peak:.2f} GiB | batched peak {batch_peak} | parsed samples {res['samples']} | "
          f"raw samples {raw} | all identical: {len(set(raw)) == 1}")
