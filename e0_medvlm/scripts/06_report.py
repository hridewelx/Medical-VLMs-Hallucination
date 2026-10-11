"""Stage 6: predictions.csv, tables, figures, instrument comparison. Reads the JSONL files; no model, no GPU."""
import _bootstrap  # noqa: F401
from e0.cli import setup
from e0.report import run_report
from e0.stage import load_inputs

cfg, paths, _ = setup("Report")
items, subs, man, _ = load_inputs(cfg, paths, need_images=False)
run_report(items, subs, cfg, paths)
