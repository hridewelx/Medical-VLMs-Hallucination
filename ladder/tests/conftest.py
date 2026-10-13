import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
for rel in ("../../e0_medvlm", "../../pilot"):       # sibling projects, as in the repo layout
    p = (HERE / rel).resolve()
    if p.exists() and str(p) not in sys.path: sys.path.insert(0, str(p))
