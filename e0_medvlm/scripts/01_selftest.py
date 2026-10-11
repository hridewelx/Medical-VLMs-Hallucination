"""Stage 1: offline tests of the pure helpers (and the GPU helpers on a toy model). No GPU, no dataset needed."""
import subprocess
import sys

import _bootstrap  # noqa: F401
from _bootstrap import ROOT

try:
    import pytest  # noqa: F401
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")]))
except ImportError:
    # no pytest: run the plain test functions
    import importlib, pkgutil, traceback
    sys.path.insert(0, str(ROOT / "tests"))
    failed = 0
    for m in sorted(p.name for p in pkgutil.iter_modules([str(ROOT / "tests")]) if p.name.startswith("test_")):
        mod = importlib.import_module(m)
        for n in sorted(dir(mod)):
            if n.startswith("test_"):
                try: getattr(mod, n)(); print("ok  ", m, n)
                except Exception: failed += 1; print("FAIL", m, n); traceback.print_exc()
    sys.exit(1 if failed else 0)
