#!/usr/bin/env python3
"""Compatibility bridge for raw EEG PFCI validation.

The implementation now lives in ``raw_pfci_validation/``. Import this file when
older scripts expect the previous module name; run
``raw_pfci_validation/runner.py`` when you want the straightforward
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

from raw_pfci_validation import *  # noqa: F401,F403,E402
from raw_pfci_validation.config import (  # noqa: E402
    DEFAULT_BOOTSTRAP,
    DEFAULT_CAP,
    DEFAULT_FILTERED_DIR,
    DEFAULT_FILTERED_RESULTS,
    DEFAULT_OUTPUT,
    SEED,
)


def _run_from_legacy_cli() -> None:
    """Preserve the old command-line entry point while the new runner stays plain."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-zip", required=True)
    parser.add_argument(
        "--filtered-dir",
        default=str(DEFAULT_FILTERED_DIR),
        help="Filtered task data directory used by runner.py",
    )
    parser.add_argument(
        "--filtered-results",
        default=str(DEFAULT_FILTERED_RESULTS),
        help="Existing filtered-task results directory from runner.py",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Raw-validation output directory",
    )
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--cap", type=int, default=DEFAULT_CAP)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--reuse-features", action="store_true", help="Reuse existing raw feature CSV if present")
    args = parser.parse_args()

    os.environ["PFCI_RAW_ZIP"] = args.raw_zip
    os.environ["PFCI_FILTERED_DIR"] = args.filtered_dir
    os.environ["PFCI_FILTERED_RESULTS"] = args.filtered_results
    os.environ["PFCI_RAW_VALIDATION_OUTPUT"] = args.output
    os.environ["PFCI_RAW_BOOTSTRAP"] = str(args.bootstrap)
    os.environ["PFCI_RAW_CAP"] = str(args.cap)
    os.environ["PFCI_RAW_SEED"] = str(args.seed)
    os.environ["PFCI_RAW_REUSE_FEATURES"] = "1" if args.reuse_features else "0"

    runpy.run_path(str(SCRIPT_DIR / "raw_pfci_validation" / "runner.py"), run_name="__main__")


if __name__ == "__main__":
    _run_from_legacy_cli()
