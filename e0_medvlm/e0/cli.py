"""Shared command line for every script: --config file.json --set key=value (repeatable)."""
from __future__ import annotations

import argparse

from .config import Config, Paths, load_config


def make_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", help="JSON file with Config fields, e.g. configs/gemma3_4b_it.json")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a Config field, e.g. --set dtype=bf16 --set run_consistency=false")
    return ap


def setup(description: str, extra=None, argv=None):
    """Returns (cfg, paths, args). `extra(ap)` may add script-specific flags."""
    ap = make_parser(description)
    if extra: extra(ap)
    args = ap.parse_args(argv)
    cfg: Config = load_config(args.config, args.set)
    return cfg, Paths(cfg), args
