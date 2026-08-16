"""Shared constants and imports for additional PFCI validations."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
VALIDATION_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = VALIDATION_DIR.parent.parent
PIPELINE_DIR = VALIDATION_DIR.parent / "pipeline"

if str(VALIDATION_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATION_DIR))

core_spec = importlib.util.spec_from_file_location("pfci_core", PIPELINE_DIR / "run_pfci_end_to_end_fast.py")
core = importlib.util.module_from_spec(core_spec)
assert core_spec.loader is not None
core_spec.loader.exec_module(core)

v2_spec = importlib.util.spec_from_file_location("pfci_v2", VALIDATION_DIR / "run_pfci_measurement_validation_v2.py")
v2 = importlib.util.module_from_spec(v2_spec)
assert v2_spec.loader is not None
v2_spec.loader.exec_module(v2)

FS = core.FS
DS = core.DS
FS_FEAT = core.FS_FEAT
EEG_CHANNELS = core.EEG_CHANNELS
ROI_IDX = core.ROI_IDX
PFCI_COMPONENTS = v2.PFCI_COMPONENTS
SEED = v2.SEED

DEFAULT_RAW_RESULTS = PROJECT_ROOT / "results_pfci_console"
DEFAULT_V2_RESULTS = PROJECT_ROOT / "results_pfci_console_v2"

BAND_DEFS = {
    "theta": (4, 8),
    "alpha": (8, 12),
    "low_beta": (13, 30),
    "low_beta_13_20": (13, 20),
    "beta_20_30": (20, 30),
}
GLOBAL_ROIS = ["frontal", "fronto_central", "central_motor", "parietal", "occipital"]
COL = v2.COL
