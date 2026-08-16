"""Direct script for second-wave PFCI validation analyses.

Edit the fixed parameters below, then run this file in PyCharm. The old
``run_pfci_second_wave_validations.py`` file is now only a compatibility bridge
for imports and old entry-point paths.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __package__ in {None, ""}:
    SCRIPT_DIR = Path(__file__).resolve().parent
    VALIDATION_DIR = SCRIPT_DIR.parent
    if str(VALIDATION_DIR) not in sys.path:
        sys.path.insert(0, str(VALIDATION_DIR))
    from second_wave_validation.analyses import (  # type: ignore
        connectivity_metric_sensitivity,
        extended_reliability,
        matched_pseudo_permutation,
        mixed_models_with_artifacts,
        nw_baseline_sensitivity,
        roi_pair_wpli_map,
        strict_event_sensitivity,
        subject_level_stats,
    )
    from second_wave_validation.config import DEFAULT_RAW_RESULTS, DEFAULT_V2_RESULTS  # type: ignore
    from second_wave_validation.figures import make_figures  # type: ignore
    from second_wave_validation.stats import done  # type: ignore
else:
    from .analyses import (
        connectivity_metric_sensitivity,
        extended_reliability,
        matched_pseudo_permutation,
        mixed_models_with_artifacts,
        nw_baseline_sensitivity,
        roi_pair_wpli_map,
        strict_event_sensitivity,
        subject_level_stats,
    )
    from .config import DEFAULT_RAW_RESULTS, DEFAULT_V2_RESULTS
    from .figures import make_figures
    from .stats import done


def env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment override for launcher compatibility."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}


def ensure(out: Path) -> None:
    """Create output folders used by second-wave validations."""
    for rel in ["features", "statistics", "source_data", "figures/supplementary", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(msg, flush=True)


# Fixed run parameters. Edit these values directly for PyCharm runs.
# The run_all_reproducible_v2 scripts override them with environment variables.
RAW_RESULTS = Path(os.environ.get("PFCI_SECOND_WAVE_RAW_RESULTS", str(DEFAULT_RAW_RESULTS)))
V2_RESULTS = Path(os.environ.get("PFCI_SECOND_WAVE_V2_RESULTS", str(DEFAULT_V2_RESULTS)))
CLIP = float(os.environ.get("PFCI_SECOND_WAVE_CLIP", "5.0"))
N_PSEUDO = int(os.environ.get("PFCI_SECOND_WAVE_N_PSEUDO", "2000"))
RESUME = env_bool("PFCI_SECOND_WAVE_RESUME", False)

raw_results = Path(RAW_RESULTS)
out = Path(V2_RESULTS)
ensure(out)
run_config = {
    "raw_results": str(raw_results),
    "v2_results": str(out),
    "clip": CLIP,
    "n_pseudo": N_PSEUDO,
    "resume": RESUME,
}
with open(out / "logs" / "second_wave_validations_config.json", "w", encoding="utf-8") as fh:
    json.dump(run_config, fh, indent=2)

pseudo_path = out / "statistics" / "pfci_v2_matched_pseudo_permutation.csv"
pseudo_null_path = out / "statistics" / "pfci_v2_matched_pseudo_permutation_null.csv"
pseudo_rec_path = out / "source_data" / "pfci_v2_matched_pseudo_recording_source_data.csv"
if done(RESUME, pseudo_path, pseudo_null_path, pseudo_rec_path):
    log("skip matched pseudo-onset permutation")
else:
    log("run matched pseudo-onset permutation")
    pseudo, null, rec = matched_pseudo_permutation(raw_results, out, N_PSEUDO, CLIP)
    pseudo.to_csv(pseudo_path, index=False)
    null.to_csv(pseudo_null_path, index=False)
    rec.to_csv(pseudo_rec_path, index=False)

strict_path = out / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv"
strict_events_path = out / "source_data" / "pfci_v2_strict_event_eligible_events.csv"
if done(RESUME, strict_path, strict_events_path):
    log("skip strict event sensitivity")
else:
    log("run strict event sensitivity")
    strict, events = strict_event_sensitivity(raw_results, out)
    strict.to_csv(strict_path, index=False)
    events.to_csv(strict_events_path, index=False)

baseline_path = out / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv"
baseline_features_path = out / "features" / "pfci_v2_nw_baseline_sensitivity_features.csv"
if done(RESUME, baseline_path, baseline_features_path):
    log("skip NW baseline sensitivity")
else:
    log("run NW baseline sensitivity")
    stats, features = nw_baseline_sensitivity(raw_results, out, CLIP)
    stats.to_csv(baseline_path, index=False)
    features.to_csv(baseline_features_path, index=False)

subject_path = out / "source_data" / "pfci_v2_subject_level_diffs.csv"
subject_stats_path = out / "statistics" / "pfci_v2_subject_level_stats.csv"
subject_loo_path = out / "statistics" / "pfci_v2_leave_one_subject_out.csv"
if done(RESUME, subject_path, subject_stats_path, subject_loo_path):
    log("skip subject-level statistics")
else:
    log("run subject-level statistics")
    diffs, stats, loo = subject_level_stats(out)
    diffs.to_csv(subject_path, index=False)
    stats.to_csv(subject_stats_path, index=False)
    loo.to_csv(subject_loo_path, index=False)

mixed_path = out / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv"
if done(RESUME, mixed_path):
    log("skip artifact-adjusted mixed models")
else:
    log("run artifact-adjusted mixed models")
    mixed_models_with_artifacts(out).to_csv(mixed_path, index=False)

metric_features_path = out / "features" / "pfci_v2_connectivity_metric_sensitivity_features.csv"
metric_stats_path = out / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv"
if done(RESUME, metric_features_path, metric_stats_path):
    log("skip connectivity metric sensitivity")
else:
    log("run connectivity metric sensitivity")
    features, stats = connectivity_metric_sensitivity(out, CLIP)
    features.to_csv(metric_features_path, index=False)
    stats.to_csv(metric_stats_path, index=False)

roi_features_path = out / "features" / "pfci_v2_roi_pair_wpli_map_features.csv"
roi_stats_path = out / "statistics" / "pfci_v2_roi_pair_wpli_map_stats.csv"
if done(RESUME, roi_features_path, roi_stats_path):
    log("skip ROI-pair wPLI maps")
else:
    log("run ROI-pair wPLI maps")
    features, stats = roi_pair_wpli_map(out)
    features.to_csv(roi_features_path, index=False)
    stats.to_csv(roi_stats_path, index=False)

reliability_path = out / "statistics" / "pfci_v2_reliability_extended_stats.csv"
if done(RESUME, reliability_path):
    log("skip extended reliability")
else:
    log("run extended reliability")
    extended_reliability(out).to_csv(reliability_path, index=False)

log("make second-wave supplementary figures")
make_figures(out)
print(f"second-wave PFCI validations complete: {out}", flush=True)
