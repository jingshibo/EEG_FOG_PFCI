"""Shared PFCI pipeline constants."""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Analysis configuration
# ---------------------------------------------------------------------------
# The public filtered task files used by this pipeline are sampled at 500 Hz.
# Connectivity features are computed after deterministic downsampling by DS,
# which gives a 100 Hz feature-sampling rate.
FS = 500
DS = 5
FS_FEAT = FS // DS
SEED = 20260528

# EEG channel order expected in the filtered task text files.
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
CH = {name: i for i, name in enumerate(EEG_CHANNELS)}

# Region-of-interest definitions used to average channel-level EEG into the
# frontal, fronto-central, motor, parietal, and occipital signals used by PFCI.
ROIS = {
    "frontal": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "fronto_central": ["FZ", "CZ", "FC1", "FC2", "FC5", "FC6"],
    "central_motor": ["C3", "C4", "CZ"],
    "parietal": ["P3", "P4", "P7", "P8", "PZ", "CP1", "CP2", "CP5", "CP6"],
    "occipital": ["O1", "O2"],
    "parieto_occipital": ["P3", "P4", "P7", "P8", "PZ", "O1", "O2"],
}
ROI_IDX = {name: [CH[ch] for ch in chans] for name, chans in ROIS.items()}

# Frequency bands. PFCI uses alpha and low-beta connectivity; theta/alpha/
# low-beta power is also retained for supplemental decoding analyses.
BANDS = {
    "theta": (4, 8),
    "alpha": (8, 12),
    "low_beta": (13, 30),
    "beta": (13, 30),
}
CONNECTIVITY_BANDS = ("alpha", "low_beta")
DECODING_BANDS = ("theta", "alpha", "low_beta")

# The five predefined connectivity components that are z-scored and averaged
# to form the first-version PFCI score.
PFCI_COMPONENTS = [
    {
        "component": "low_beta_global",
        "band": "low_beta",
        "roi_a": "global",
        "roi_b": "global",
        "label": "low-beta global wPLI",
    },
    {
        "component": "low_beta_frontal_frontocentral",
        "band": "low_beta",
        "roi_a": "frontal",
        "roi_b": "fronto_central",
        "label": "low-beta frontal-fronto-central wPLI",
    },
    {
        "component": "low_beta_frontocentral_motor",
        "band": "low_beta",
        "roi_a": "fronto_central",
        "roi_b": "central_motor",
        "label": "low-beta fronto-central-motor wPLI",
    },
    {
        "component": "alpha_frontal_frontocentral",
        "band": "alpha",
        "roi_a": "frontal",
        "roi_b": "fronto_central",
        "label": "alpha frontal-fronto-central wPLI",
    },
    {
        "component": "alpha_parieto_occipital",
        "band": "alpha",
        "roi_a": "parietal",
        "roi_b": "occipital",
        "label": "alpha parieto-occipital wPLI",
    },
]

# Supplemental spectral-power markers retained alongside connectivity
# features for secondary decoding and interpretability analyses. Each entry
# defines a human-readable marker derived by averaging band-limited power
# within the named ROI. These markers are not part of the core PFCI score,
# but provide complementary regional oscillatory summaries.
POWER_MARKERS = [
    {
        "marker": "fronto_central_theta",
        "roi": "fronto_central",
        "band": "theta",
        "label": "Fronto-central theta",
    },
    {
        "marker": "fronto_central_alpha",
        "roi": "fronto_central",
        "band": "alpha",
        "label": "Fronto-central alpha",
    },
    {
        "marker": "fronto_central_beta",
        "roi": "fronto_central",
        "band": "beta",
        "label": "Fronto-central beta",
    },
    {
        "marker": "central_beta",
        "roi": "central_motor",
        "band": "beta",
        "label": "Central beta",
    },
    {
        "marker": "central_low_beta",
        "roi": "central_motor",
        "band": "low_beta",
        "label": "Central low-beta",
    },
]

# Event-aligned windows. Pre* windows are relative to FoG onset, FoG is the
# event itself, and Post is relative to FoG offset.
WINDOW_DEFS = [
    ("PreEarly", -5.0, -2.0, "pre"),
    ("PreWide", -3.0, 0.0, "pre"),
    ("PreLate", -2.0, 0.0, "pre"),
    ("PreControl", -2.0, -0.5, "pre"),
    ("FoG", 0.0, 3.0, "fog"),
    ("Post", 0.0, 3.0, "post"),
]

COL = {
    "navy": "#0B3C78",
    "teal": "#0D9488",
    "gray": "#6B7280",
    "light_gray": "#D1D5DB",
    "pale_gray": "#F3F4F6",
    "black": "#111827",
}


