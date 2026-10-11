"""Stage 5: load the model, smoke test, then greedy / consistency / verbalised passes. Resume-safe: rerun it after a crash."""
import json

import _bootstrap  # noqa: F401
import torch
from e0.cli import setup
from e0.config import E0_RULE
from e0.model import Runner
from e0.passes import run_all_passes
from e0.stage import load_inputs


def extra(ap): ap.add_argument("--skip-smoke", action="store_true", help="skip the 24-item smoke test (resume after a passed test)")


cfg, paths, args = setup("Run the passes", extra)
items, subs, man, img_paths = load_inputs(cfg, paths)
runner = Runner(cfg, img_paths).load()
if not args.skip_smoke: runner.smoke_test(items, len(subs[1000]))
json.dump({"cfg": cfg.to_dict(), "dtype": str(runner.dtype), "model": runner.spec["hf"], "gpu": torch.cuda.get_device_name(0),
           "e0_rule": E0_RULE, "manifest_sha": man["items_sha256"]}, open(paths.run_info, "w"), indent=2)
run_all_passes(runner, items, subs, cfg, paths)
print("passes done ->", paths.run)
