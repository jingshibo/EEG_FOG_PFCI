"""Constants and default paths for raw dataset alignment auditing."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_ZIP = ""
DEFAULT_FILTERED_DIR = PROJECT_ROOT / "data" / "filtered"
DEFAULT_OUTPUT = PROJECT_ROOT / "results_pfci_raw"

EEG_NAMES = {
    "FP1",
    "FP2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "P7",
    "P8",
    "FZ",
    "CZ",
    "PZ",
    "FC1",
    "FC2",
    "CP1",
    "CP2",
    "FC5",
    "FC6",
    "CP5",
    "CP6",
}
