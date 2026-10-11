"""Stage 8: zip the run folder so the download has the figures, tables and raw JSONL."""
import shutil

import _bootstrap  # noqa: F401
from e0.cli import setup

cfg, paths, _ = setup("Zip the run folder")
shutil.make_archive(str(paths.out / f"e0_{cfg.model}"), "zip", paths.run)
print("zipped ->", paths.out / f"e0_{cfg.model}.zip")
print("in the folder:", sorted(p.name for p in paths.run.iterdir()))
