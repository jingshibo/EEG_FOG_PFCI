#!/usr/bin/env python3
"""Compatibility bridge for additional PFCI validation analyses.

The implementation now lives in ``additional_validation/``. Import this file
when older scripts expect the previous module name; run
``additional_validation/runner.py`` when you want the straightforward
PyCharm-friendly script.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from additional_validation import *  # noqa: F401,F403,E402


def _run_from_legacy_cli() -> None:
    """Preserve the old command-line entry point while the new runner stays plain."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results")
    parser.add_argument("--v2-results")
    parser.add_argument("--clip", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-pseudo", action="store_true")
    args = parser.parse_args()

    if args.raw_results is not None:
        os.environ["PFCI_ADDITIONAL_RAW_RESULTS"] = args.raw_results
    if args.v2_results is not None:
        os.environ["PFCI_ADDITIONAL_V2_RESULTS"] = args.v2_results
    if args.clip is not None:
        os.environ["PFCI_ADDITIONAL_CLIP"] = str(args.clip)
    if args.resume:
        os.environ["PFCI_ADDITIONAL_RESUME"] = "true"
    if args.force_pseudo:
        os.environ["PFCI_ADDITIONAL_FORCE_PSEUDO"] = "true"

    runpy.run_path(str(SCRIPT_DIR / "additional_validation" / "runner.py"), run_name="__main__")


if __name__ == "__main__":
    _run_from_legacy_cli()
