"""Constants and default paths for PFCI v2 measurement validation."""
from __future__ import annotations

from pathlib import Path

SEED = 20260528
PFCI_COMPONENTS = [
    "low_beta_global",
    "low_beta_frontal_frontocentral",
    "low_beta_frontocentral_motor",
    "alpha_frontal_frontocentral",
    "alpha_parieto_occipital",
]
COMPONENT_LABELS = {
    "low_beta_global": "low-beta global",
    "low_beta_frontal_frontocentral": "low-beta F-FC",
    "low_beta_frontocentral_motor": "low-beta FC-M",
    "alpha_frontal_frontocentral": "alpha F-FC",
    "alpha_parieto_occipital": "alpha P-O",
}
STATE_LABELS = {
    "PreEarly": "-5 to -2 s",
    "PreWide": "-3 to 0 s",
    "PreLate": "-2 to 0 s",
    "PreControl": "-2 to -0.5 s",
    "FoG": "0 to +3 s FoG",
    "Post": "0 to +3 s post",
}
COL = {
    "navy": "#0B3C78",
    "teal": "#0D9488",
    "gray": "#6B7280",
    "light": "#D7DCE2",
    "pale": "#F4F6F8",
    "black": "#111827",
}

SCRIPT_DIR = Path(__file__).resolve().parent
VALIDATION_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = VALIDATION_DIR.parent.parent
DEFAULT_SOURCE_RESULTS = PROJECT_ROOT / "results_pfci_console"
DEFAULT_OUTPUT = PROJECT_ROOT / "results_pfci_console_v2"
