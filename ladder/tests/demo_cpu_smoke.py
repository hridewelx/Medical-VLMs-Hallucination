"""Prints what a 12-example smoke run does, on the tiny CPU model (the same wiring as test_end_to_end_cpu.py).
  E0_OUT=<e0_medvlm/outputs> python tests/demo_cpu_smoke.py"""
import sys, tempfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent)); import conftest  # noqa: F401
import pytest
import test_end_to_end_cpu as T

class MP:   # tiny stand-in for pytest's monkeypatch
    def __init__(self): self.undo = []
    def setattr(self, obj, name, val):
        self.undo.append((obj, name, getattr(obj, name))); setattr(obj, name, val)
mp = MP()
root = Path(tempfile.mkdtemp())
class Fac:
    def mktemp(self, n): return root
env = T.env.__wrapped__(Fac()) if hasattr(T.env, "__wrapped__") else None
T.patch_pilot(mp); sys.argv = T.argv(env)
import train_rung; train_rung.main()
T.patch_runner(mp); sys.argv = T.argv(env, "--skip-smoke")
import eval_rung; eval_rung.main()
