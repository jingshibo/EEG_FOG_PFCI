#!/usr/bin/env python3
"""Compatibility bridge for raw dataset alignment auditing.

The implementation now lives in ``raw_dataset_alignment/``. Import this file
when older scripts expect the previous module name; run
``raw_dataset_alignment/runner.py`` when you want the straightforward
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

from raw_dataset_alignment import *  # noqa: F401,F403,E402


def _run_from_legacy_cli() -> None:
    """Preserve the old command-line entry point while the new runner stays plain."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-zip", required=True, help="Raw dataset zip path")
    parser.add_argument("--filtered-dir", default="data/filtered", help="Filtered task directory")
    parser.add_argument("--output", default="results_pfci_raw", help="Output directory")
    args = parser.parse_args()

    os.environ["PFCI_RAW_ZIP"] = args.raw_zip
    os.environ["PFCI_FILTERED_DIR"] = args.filtered_dir
    os.environ["PFCI_RAW_ALIGNMENT_OUTPUT"] = args.output

    runpy.run_path(str(SCRIPT_DIR / "raw_dataset_alignment" / "runner.py"), run_name="__main__")


if __name__ == "__main__":
    _run_from_legacy_cli()
