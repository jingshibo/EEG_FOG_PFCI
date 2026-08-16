"""Shared constants and imported helper modules for second-wave validations."""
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

add_spec = importlib.util.spec_from_file_location("pfci_additional", VALIDATION_DIR / "run_pfci_additional_validations.py")
add = importlib.util.module_from_spec(add_spec)
assert add_spec.loader is not None
add_spec.loader.exec_module(add)

FS = core.FS
DS = core.DS
FS_FEAT = core.FS_FEAT
SEED = v2.SEED
EEG_CHANNELS = core.EEG_CHANNELS
ROI_IDX = core.ROI_IDX
PFCI_COMPONENTS = v2.PFCI_COMPONENTS
GLOBAL_ROIS = ["frontal", "fronto_central", "central_motor", "parietal", "occipital"]
PLOT_ROIS = ["frontal", "fronto_central", "central_motor", "parietal", "occipital", "parieto_occipital"]
COL = v2.COL

DEFAULT_RAW_RESULTS = PROJECT_ROOT / "results_pfci_console"
DEFAULT_V2_RESULTS = PROJECT_ROOT / "results_pfci_console_v2"
