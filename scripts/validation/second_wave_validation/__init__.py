"""Reusable functions for second-wave PFCI validation analyses."""
from __future__ import annotations

from .config import *  # noqa: F401,F403
from .stats import (
    adjust,
    bootstrap_ci,
    capdf,
    done,
    load_v2_all,
    load_v2_cap,
    paired_stats_from_diffs,
    recording_diffs,
    score_with_baseline,
    subject_from_recording,
)
from .analyses import (
    components_from_roi_an_metric,
    connectivity_metric_sensitivity,
    connectivity_metric_value,
    event_gap_table,
    extended_reliability,
    make_pseudo_candidates,
    matched_pseudo_permutation,
    mixed_models_with_artifacts,
    nw_baseline_sensitivity,
    nw_distance_table,
    roi_pair_wpli_map,
    strict_event_sensitivity,
    subject_level_stats,
)
from .figures import fmt_p, make_figures, savefig, style
