"""Run the stages in order, each in its own process (so GPU memory is freed between them). Stops at the first failure.

  python scripts/run_all.py --config configs/gemma3_4b_it.json
  python scripts/run_all.py --config configs/gemma3_4b_it.json --from 5 --to 6     # just passes + report
"""
import subprocess
import sys

import _bootstrap  # noqa: F401
from _bootstrap import ROOT
from e0.cli import make_parser

STAGES = {0: "00_deps.py", 1: "01_selftest.py", 2: "02_build_battery.py", 3: "03_find_images.py",
          5: "05_run_passes.py", 6: "06_report.py", 8: "08_package.py"}   # 4 (smoke test) is inside 5; 7 (paired) needs two runs

ap = make_parser(__doc__)
ap.add_argument("--from", dest="lo", type=int, default=0); ap.add_argument("--to", dest="hi", type=int, default=8)
args = ap.parse_args()
passthrough = (["--config", args.config] if args.config else []) + [x for kv in args.set for x in ("--set", kv)]
for n, f in STAGES.items():
    if not args.lo <= n <= args.hi: continue
    print(f"\n######## stage {n}: {f}", flush=True)
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / f), *([] if n == 1 else passthrough)])
    if rc != 0: sys.exit(f"stage {n} ({f}) failed with exit code {rc}; fix it and rerun with --from {n}")
