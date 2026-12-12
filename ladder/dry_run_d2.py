"""D2 GPU dry run: the PRODUCTION pilot loader and masking on a couple of battery items. GPU.

  py dry_run_d2.py --model internvl35_2b [--items 2]

What smoke_lora_d1.py cannot show: pilot/src/common.py load_base for a non-Qwen registry key (d2_kind, d2_call_kw), the
production build_inputs path (prompt masked, supervised span = answer + end-of-turn), the image-token count per image, and
one forward pass with labels (finite loss, memory). It uses the pilot's TRAINING prompt (PROMPT), not E0's eval prompt, so
it is not an R0 run and nothing is scored. No training, no adapter, no battery evaluation beyond the probe items.
Writes outputs/screen_d1/dry_run_<model>.json and prints a PASTE line.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import add_import_paths, setup  # noqa: E402
from screen_d1 import OUT_ROOT  # noqa: E402


def image_token_candidates(model, proc):
    """Ids that may be the per-image placeholder token; the count of each is reported so the right one can be read off."""
    tok = proc.tokenizer
    out = set()
    for obj, attr in ((proc, "image_token_id"), (proc, "image_token"), (getattr(model, "config", None), "image_token_id"),
                      (getattr(model, "config", None), "image_token_index")):
        v = getattr(obj, attr, None) if obj is not None else None
        if isinstance(v, int):
            out.add(v)
    for i, t in (getattr(tok, "added_tokens_decoder", {}) or {}).items():
        if any(k in str(t).lower() for k in ("image", "img", "patch", "context")):
            out.add(int(i))
    return sorted(out)


def main():
    def extra(ap):
        ap.add_argument("--model", required=True, help="a key of e0.config.MODEL_REGISTRY")
        ap.add_argument("--items", type=int, default=2, help="binary battery items to probe")

    cfg, paths, args = setup("D2 production-loader dry run", extra)
    add_import_paths(paths)
    import torch
    from PIL import Image
    import eval_rung
    from e0.config import MODEL_REGISTRY
    from src import common as pilot_common

    assert args.model in MODEL_REGISTRY, f"unknown model {args.model!r}; known: {sorted(MODEL_REGISTRY)}"
    spec = MODEL_REGISTRY[args.model]
    _, items, _, _, img_paths, _ = eval_rung.load_battery(cfg, paths)
    probe = [it for it in items if it["question_type"] == "binary"][: args.items]
    assert probe, "no binary battery items to probe"

    result = dict(model=args.model, hf=spec["hf"], kind=spec["kind"], call_kw=spec.get("call_kw", {}),
                  max_visual_tokens=cfg.max_visual_tokens, status="ok")
    torch.cuda.reset_peak_memory_stats()
    net, proc, dtype = pilot_common.load_base(cfg.max_visual_tokens, model=args.model)
    result.update(dtype=str(dtype), d2_kind=getattr(proc, "d2_kind", None), d2_call_kw=getattr(proc, "d2_call_kw", None),
                  after_load_gib=round(torch.cuda.memory_allocated() / 2**30, 2))
    assert result["d2_kind"] == spec["kind"], f"d2_kind is {result['d2_kind']!r}, expected {spec['kind']!r}"
    assert result["d2_call_kw"] == dict(spec.get("call_kw", {})), "d2_call_kw does not match the registry"

    tok = proc.tokenizer
    cands = image_token_candidates(net, proc)
    result["image_token_candidates"] = {str(i): tok.decode([i]) for i in cands}
    rows = []
    for it in probe:
        img = Image.open(img_paths[it["image_key"]]).convert("RGB")
        batch = pilot_common.build_inputs(proc, img, it["question"], it["gold"]).to(net.device)
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(dtype)
        ids, labels = batch["input_ids"][0], batch["labels"][0]
        sup = ids[labels != -100].tolist()
        with torch.no_grad():
            loss = float(net(**batch).loss)
        rows.append(dict(uid=it["uid"], n_tokens=int(ids.numel()), n_prompt=int((labels == -100).sum()),
                         n_supervised=len(sup), supervised_text=tok.decode(sup),
                         image_token_counts={str(i): int((ids == i).sum()) for i in cands}, loss=loss))
        print(f"  {it['uid']}: tokens {rows[-1]['n_tokens']}, supervised {rows[-1]['n_supervised']} "
              f"{rows[-1]['supervised_text']!r}, image tokens {rows[-1]['image_token_counts']}, loss {loss:.4f}")
    result["items"] = rows
    result["loss_finite"] = all(r["loss"] == r["loss"] and abs(r["loss"]) != float("inf") for r in rows)
    result["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    result["gate_readout"] = dict(d2_kind_matches_registry=True, call_kw_matches_registry=True,
                                  supervised_span_is_answer_plus_end=all(
                                      r["supervised_text"].strip().lower().startswith(str(i["gold"]).strip().lower()) for r, i in zip(rows, probe)),
                                  loss_finite=result["loss_finite"])
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / f"dry_run_{args.model}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print("PASTE:", json.dumps(result))


if __name__ == "__main__":
    main()
