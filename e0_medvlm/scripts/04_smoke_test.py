"""Stage 4: load the model and check 24 items. Stage 5 runs it too."""
import _bootstrap  # noqa: F401
from e0.cli import setup
from e0.model import Runner
from e0.stage import load_inputs

cfg, paths, _ = setup("Load the model and smoke test")
items, subs, man, img_paths = load_inputs(cfg, paths)
runner = Runner(cfg, img_paths).load()
runner.smoke_test(items, len(subs[1000]))
print("smoke test passed")
