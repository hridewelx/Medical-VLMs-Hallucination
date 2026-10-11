"""Stage 4 (optional on its own, 05 runs it too): load the model and smoke test 24 items. Fastest way to debug dtype / NaN problems."""
import _bootstrap  # noqa: F401
from e0.cli import setup
from e0.model import Runner
from e0.stage import load_inputs

cfg, paths, _ = setup("Load the model and smoke test")
items, subs, man, img_paths = load_inputs(cfg, paths)
runner = Runner(cfg, img_paths).load()
runner.smoke_test(items, len(subs[1000]))
print("smoke test passed")
