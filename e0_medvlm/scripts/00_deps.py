"""Stage 0: make sure the packages are right. Run this first, in its own process, before anything imports transformers."""
import importlib.metadata as md
import os
import subprocess
import sys

import _bootstrap  # noqa: F401
from packaging import version as V

from e0.cli import setup

cfg, paths, _ = setup("Check and fix dependencies")


def ver(p):
    try: return md.version(p)
    except Exception: return None


need = []
tv = ver("transformers")
if tv is None or V.parse(tv) < V.parse("4.50"): need.append("transformers>=4.50")
for p in ("accelerate", "huggingface_hub", "scikit-learn", "tqdm", "matplotlib", "pillow", "pandas"):
    if ver(p) is None: need.append(p)
ta = ver("torchao")     # an old torchao clashes with newer peft/transformers imports
if ta is not None and V.parse(ta) < V.parse("0.16"):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
    print("installed:", need)
paths.out.mkdir(parents=True, exist_ok=True)
(paths.out / "requirements.lock.txt").write_text(
    subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
print("ok")
