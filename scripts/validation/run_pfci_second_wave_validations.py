#!/usr/bin/env python3
"""Compatibility bridge for second-wave PFCI validation analyses.

The implementation now lives in ``second_wave_validation/``. Import this file
when older scripts expect the previous module name; run
``second_wave_validation/runner.py`` when you want the straightforward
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

from second_wave_validation import *  # noqa: F401,F403,E402


def _run_from_legacy_cli() -> None:
    """Preserve the old command-line entry point while the new runner stays plain."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results")
    parser.add_argument("--v2-results")
    parser.add_argument("--clip", type=float)
    parser.add_argument("--n-pseudo", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.raw_results is not None:
        os.environ["PFCI_SECOND_WAVE_RAW_RESULTS"] = args.raw_results
    if args.v2_results is not None:
        os.environ["PFCI_SECOND_WAVE_V2_RESULTS"] = args.v2_results
    if args.clip is not None:
        os.environ["PFCI_SECOND_WAVE_CLIP"] = str(args.clip)
    if args.n_pseudo is not None:
        os.environ["PFCI_SECOND_WAVE_N_PSEUDO"] = str(args.n_pseudo)
    if args.resume:
        os.environ["PFCI_SECOND_WAVE_RESUME"] = "true"

    runpy.run_path(str(SCRIPT_DIR / "second_wave_validation" / "runner.py"), run_name="__main__")


if __name__ == "__main__":
    _run_from_legacy_cli()
