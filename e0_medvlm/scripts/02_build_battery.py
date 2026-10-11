"""Stage 2: clone MedHEval at the pinned commit, build the battery, check the freeze hash, write e0/battery_*.json."""
import _bootstrap  # noqa: F401
from e0.battery import build_and_freeze
from e0.cli import setup

cfg, paths, _ = setup("Build and freeze the battery")
build_and_freeze(cfg, paths)
