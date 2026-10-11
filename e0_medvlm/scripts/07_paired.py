"""Stage 7: base vs medical model on the same battery. Needs both runs' predictions.csv."""
import _bootstrap  # noqa: F401
from e0.cli import setup
from e0.paired import compare


def extra(ap):
    ap.add_argument("--base", default="gemma3_4b_it"); ap.add_argument("--med", default="medgemma_4b_it")


cfg, paths, args = setup("Paired comparison", extra)
compare(paths, args.base, args.med)
