"""Raw EEG PFCI validation package."""
from __future__ import annotations

from .config import *  # noqa: F401,F403
from .features import compute_features
from .outputs import ensure, make_figure, style, write_report
from .raw_signal import (
    band_roi_analytic,
    channel_map,
    compute_components,
    make_variants,
    normalize_channel,
    read_raw_recording,
    resample_to_500,
    roi_timeseries,
    wpli,
)
from .scoring import add_pfci, add_raw_samples, bootstrap_ci, capdf, paired_stats

__all__ = [
    "BANDS",
    "COL",
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_CAP",
    "DEFAULT_FILTERED_DIR",
    "DEFAULT_FILTERED_RESULTS",
    "DEFAULT_OUTPUT",
    "DEFAULT_RAW_ZIP",
    "EEG_CHANNELS",
    "FS",
    "FS_RAW",
    "PFCI_COMPONENTS",
    "PROJECT_ROOT",
    "ROIS",
    "ROI_IDX",
    "SEED",
    "add_pfci",
    "add_raw_samples",
    "band_roi_analytic",
    "bootstrap_ci",
    "capdf",
    "channel_map",
    "compute_components",
    "compute_features",
    "ensure",
    "make_figure",
    "make_variants",
    "normalize_channel",
    "paired_stats",
    "read_raw_recording",
    "resample_to_500",
    "roi_timeseries",
    "style",
    "wpli",
    "write_report",
]
