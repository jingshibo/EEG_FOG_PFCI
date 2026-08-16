"""Constants and default paths for raw EEG PFCI validation."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_ZIP = ""
DEFAULT_FILTERED_DIR = Path(r"D:\Data\EEG_FoG\r8gmbtv7w2-3\Filtered Data")
DEFAULT_FILTERED_RESULTS = PROJECT_ROOT / "results_pfci_console"
DEFAULT_OUTPUT = PROJECT_ROOT / "results_pfci_console_raw"
DEFAULT_BOOTSTRAP = 5000
DEFAULT_CAP = 10
SEED = 20260528
FS_RAW = 1000
FS = 500
PFCI_COMPONENTS = [
    "low_beta_global",
    "low_beta_frontal_frontocentral",
    "low_beta_frontocentral_motor",
    "alpha_frontal_frontocentral",
    "alpha_parieto_occipital",
]
EEG_CHANNELS = [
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
]
ROIS = {
    "frontal": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "fronto_central": ["FZ", "CZ", "FC1", "FC2", "FC5", "FC6"],
    "central_motor": ["C3", "C4", "CZ"],
    "parietal": ["P3", "P4", "P7", "P8", "PZ", "CP1", "CP2", "CP5", "CP6"],
    "occipital": ["O1", "O2"],
    "parieto_occipital": ["P3", "P4", "P7", "P8", "PZ", "O1", "O2"],
}
ROI_IDX = {roi: [EEG_CHANNELS.index(ch) for ch in chans] for roi, chans in ROIS.items()}
BANDS = {"alpha": (8, 12), "low_beta": (13, 30)}
COL = {
    "ink": "#14213D",
    "blue": "#0057B8",
    "cyan": "#00A896",
    "coral": "#E76F51",
    "gray": "#7A7F8A",
    "light": "#E9EEF5",
}
