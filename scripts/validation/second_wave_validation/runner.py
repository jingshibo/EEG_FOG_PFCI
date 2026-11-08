"""Direct script for second-wave PFCI validation analyses.

This runner is the follow-up validation layer after
``measurement_validation_v2/runner.py`` and the first-wave
``additional_validation/runner.py``. It uses the same original pipeline outputs
and saved PFCI v2 outputs to run stricter or more targeted checks, including
matched pseudo-onset permutation, strict-event sensitivity, NW-baseline
sensitivity, subject-level statistics, artifact-adjusted mixed models,
connectivity-metric sensitivity, ROI-pair maps, and extended reliability.

Edit the fixed parameters below, then run this file in PyCharm. The old
``run_pfci_second_wave_validations.py`` file is now only a compatibility bridge
for imports and old entry-point paths.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Support both direct PyCharm execution and package-style imports.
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


def ensure(out: Path) -> None:
    """Create output folders used by second-wave validations."""
    for rel in ["features", "statistics", "source_data", "figures/supplementary", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


# Fixed run parameters. Edit these values directly for PyCharm runs.
# The run_all_reproducible_v2 scripts override them with environment variables.
RAW_RESULTS = Path(os.environ.get("PFCI_SECOND_WAVE_RAW_RESULTS", str(DEFAULT_RAW_RESULTS)))
V2_RESULTS = Path(os.environ.get("PFCI_SECOND_WAVE_V2_RESULTS", str(DEFAULT_V2_RESULTS)))
CLIP = float(os.environ.get("PFCI_SECOND_WAVE_CLIP", "5.0"))
N_PSEUDO = int(os.environ.get("PFCI_SECOND_WAVE_N_PSEUDO", "2000"))

raw_results = Path(RAW_RESULTS)
out = Path(V2_RESULTS)
ensure(out)

# Save the exact input/output settings used for this validation run.
run_config = {
    "raw_results": str(raw_results),
    "v2_results": str(out),
    "clip": CLIP,
    "n_pseudo": N_PSEUDO,
}
with open(out / "logs" / "second_wave_validations_config.json", "w", encoding="utf-8") as fh:
    json.dump(run_config, fh, indent=2)

# Matched pseudo-onset permutation: compare the true pre-FoG effect against
# many matched pseudo-event effects to test event specificity.
pseudo_path = out / "statistics" / "pfci_v2_matched_pseudo_permutation.csv"
pseudo_null_path = out / "statistics" / "pfci_v2_matched_pseudo_permutation_null.csv"
pseudo_rec_path = out / "source_data" / "pfci_v2_matched_pseudo_recording_source_data.csv"
print("run matched pseudo-onset permutation", flush=True)
pseudo, null, rec = matched_pseudo_permutation(raw_results, out, N_PSEUDO, CLIP)
pseudo.to_csv(pseudo_path, index=False)
null.to_csv(pseudo_null_path, index=False)
rec.to_csv(pseudo_rec_path, index=False)

# Strict-event sensitivity: rerun the analysis using stricter event eligibility
# rules and save the retained events for audit.
strict_path = out / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv"
strict_events_path = out / "source_data" / "pfci_v2_strict_event_eligible_events.csv"
print("run strict event sensitivity", flush=True)
strict, events = strict_event_sensitivity(raw_results, out)
strict.to_csv(strict_path, index=False)
events.to_csv(strict_events_path, index=False)

# NW-baseline sensitivity: test how the PFCI v2 result changes when the NW
# normalization baseline is defined in alternate ways.
baseline_path = out / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv"
baseline_features_path = out / "features" / "pfci_v2_nw_baseline_sensitivity_features.csv"
print("run NW baseline sensitivity", flush=True)
stats, features = nw_baseline_sensitivity(raw_results, out, CLIP)
stats.to_csv(baseline_path, index=False)
features.to_csv(baseline_features_path, index=False)

# Subject-level statistics: aggregate recording effects to subjects, then run
# subject-level and leave-one-subject-out robustness checks.
subject_path = out / "source_data" / "pfci_v2_subject_level_diffs.csv"
subject_stats_path = out / "statistics" / "pfci_v2_subject_level_stats.csv"
subject_loo_path = out / "statistics" / "pfci_v2_leave_one_subject_out.csv"
print("run subject-level statistics", flush=True)
diffs, stats, loo = subject_level_stats(out)
diffs.to_csv(subject_path, index=False)
stats.to_csv(subject_stats_path, index=False)
loo.to_csv(subject_loo_path, index=False)

# Artifact-adjusted mixed models: test the effect while modeling artifact
# covariates at the epoch level. Singular random-effects warnings mean the
# MixedLM fit is fragile; the cluster-robust OLS row is the more stable
# artifact-adjusted corroboration.
mixed_path = out / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv"
print("run artifact-adjusted mixed models", flush=True)
mixed_models_with_artifacts(out).to_csv(mixed_path, index=False)

# Connectivity-metric sensitivity: repeat the validation using alternate
# connectivity metrics to check whether the result is specific to wPLI.
metric_features_path = out / "features" / "pfci_v2_connectivity_metric_sensitivity_features.csv"
metric_stats_path = out / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv"
print("run connectivity metric sensitivity", flush=True)
features, stats = connectivity_metric_sensitivity(out, CLIP)
features.to_csv(metric_features_path, index=False)
stats.to_csv(metric_stats_path, index=False)

# ROI-pair wPLI maps: compute and test individual ROI-pair effects for spatial
# specificity of the connectivity pattern.
roi_features_path = out / "features" / "pfci_v2_roi_pair_wpli_map_features.csv"
roi_stats_path = out / "statistics" / "pfci_v2_roi_pair_wpli_map_stats.csv"
print("run ROI-pair wPLI maps", flush=True)
features, stats = roi_pair_wpli_map(out)
features.to_csv(roi_features_path, index=False)
stats.to_csv(roi_stats_path, index=False)

# Extended reliability: summarize additional reliability diagnostics beyond the
# first-wave split-half checks.
reliability_path = out / "statistics" / "pfci_v2_reliability_extended_stats.csv"
print("run extended reliability", flush=True)
extended_reliability(out).to_csv(reliability_path, index=False)

# Draw the supplementary figures that summarize the second-wave validations.
print("make second-wave supplementary figures", flush=True)
make_figures(out)
print(f"second-wave PFCI validations complete: {out}", flush=True)
