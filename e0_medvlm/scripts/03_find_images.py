"""Stage 3: find and hash the battery's images (fetches SLAKE if needed). Fails if any are missing."""
import _bootstrap  # noqa: F401
from e0.cli import setup
from e0.images import locate_images
from e0.stage import load_inputs

cfg, paths, _ = setup("Locate and hash images")
items, subs, man, _ = load_inputs(cfg, paths, need_images=False)
locate_images(items, man, cfg, paths)
