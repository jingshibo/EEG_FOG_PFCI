#!/usr/bin/env python3
"""Regenerate all code-generated PFCI figures from result CSV files."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent / "pipeline"
spec = importlib.util.spec_from_file_location("pfci_core", PIPELINE_DIR / "run_pfci_end_to_end_fast.py")
core = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(core)

manuscript_spec = importlib.util.spec_from_file_location("pfci_manuscript_figures", SCRIPT_DIR / "make_manuscript_figures.py")
manuscript = importlib.util.module_from_spec(manuscript_spec)
assert manuscript_spec.loader is not None
manuscript_spec.loader.exec_module(manuscript)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    core.figures(results)
    manuscript.generate(results)
    core.write_results_readme(results)
    print(f"figures regenerated from CSVs: {args.results}", flush=True)


if __name__ == "__main__":
    main()
