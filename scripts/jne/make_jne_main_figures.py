#!/usr/bin/env python3
"""Compatibility entry point for the JNE main figure set.

The canonical figure builder is ``make_jne_nature_grade_figures.py``. This
wrapper keeps existing run scripts working while ensuring the manuscript uses
the six-panel JNE/Nature-style figure plan and source-data manifest.
"""
from __future__ import annotations

from make_jne_nature_grade_figures import main


if __name__ == "__main__":
    main()
