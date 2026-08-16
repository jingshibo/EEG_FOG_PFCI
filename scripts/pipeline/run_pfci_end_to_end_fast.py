"""Import-only bridge for the filtered-task PFCI pipeline.

The runnable main pipeline is ``runner.py``. This file intentionally contains no
top-level pipeline execution; it exists so validation, figure, and post-hoc
scripts can import shared constants and helper functions safely.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis_stats import adjust, bootci, decoding, paired_test
from config import *  # noqa: F401,F403
from data_io import acc_gyro_cols, detect_cols, emg_cols_for_recording, list_tasks, load_peripheral, load_task
from epochs import add_epoch, extract_events, make_epochs, valid_post, valid_pre_full
from features import band_analytic, comps_from_analytic, fill_artifact_metrics, power_features, wpli_z
from figures import figure1, figures, savefig, style
from outputs import ensure_dirs, save_csv_aliases, source_tables, write_results_readme
from scoring import add_pfci, capdf
from utils import stable_seed

# Backward-compatible shorter name used by some post-hoc scripts.
paired = paired_test
