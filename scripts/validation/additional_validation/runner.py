"""Direct script for first-wave additional PFCI validation analyses.

This runner is meant to be run after ``measurement_validation_v2/runner.py``.
It uses both the original pipeline outputs and the saved PFCI v2 outputs to add
reviewer-facing robustness checks such as pseudo-onset controls, sliding-window
trajectories, component ablation, artifact matching, channel jackknife,
influence diagnostics, and split-half reliability.

The later ``second_wave_validation/runner.py`` builds on the same raw/v2 result
folders and adds stricter follow-up checks. Edit the fixed parameters below,
then run this file in PyCharm. The old ``run_pfci_additional_validations.py``
file is now only a compatibility bridge for imports and old entry-point paths.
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
    from additional_validation.analyses import (  # type: ignore
        add_ecg_io_metrics,
        artifact_matching,
        band_network_specificity,
        channel_jackknife,
        component_ablation,
        ecg_io_stats,
        influence_diagnostics,
        low_beta_sensitivity,
        make_pseudo_onset,
        make_sliding,
        mixed_effects,
        split_half_reliability,
    )
    from additional_validation.config import DEFAULT_RAW_RESULTS, DEFAULT_V2_RESULTS  # type: ignore
    from additional_validation.figures import make_figures  # type: ignore
else:
    from .analyses import (
        add_ecg_io_metrics,
        artifact_matching,
        band_network_specificity,
        channel_jackknife,
        component_ablation,
        ecg_io_stats,
        influence_diagnostics,
        low_beta_sensitivity,
        make_pseudo_onset,
        make_sliding,
        mixed_effects,
        split_half_reliability,
    )
    from .config import DEFAULT_RAW_RESULTS, DEFAULT_V2_RESULTS
    from .figures import make_figures


def ensure(out: Path) -> None:
    """Create output folders used by the additional validation script."""
    for rel in ["statistics", "features", "source_data", "figures/supplementary", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


# Fixed run parameters. Edit these values directly for PyCharm runs.
# The run_all_reproducible_v2 scripts override them with environment variables.
RAW_RESULTS = Path(os.environ.get("PFCI_ADDITIONAL_RAW_RESULTS", str(DEFAULT_RAW_RESULTS)))
V2_RESULTS = Path(os.environ.get("PFCI_ADDITIONAL_V2_RESULTS", str(DEFAULT_V2_RESULTS)))
CLIP = float(os.environ.get("PFCI_ADDITIONAL_CLIP", "5.0"))

raw_results = Path(RAW_RESULTS)
out = Path(V2_RESULTS)
ensure(out)

# Save the exact input/output settings used for this validation run.
run_config = {
    "raw_results": str(raw_results),
    "v2_results": str(out),
    "clip": CLIP,
}
with open(out / "logs" / "additional_validations_config.json", "w", encoding="utf-8") as fh:
    json.dump(run_config, fh, indent=2)


# Pseudo-onset negative control: test whether the effect appears at matched
# non-FoG event times where no true pre-FoG effect should be expected.
pseudo_feature_path = out / "features" / "pfci_v2_pseudo_onset_features.csv"
pseudo_stat_path = out / "statistics" / "pfci_v2_pseudo_onset_negative_control.csv"
print("run pseudo-onset negative control", flush=True)
pseudo_feat, pseudo_stats = make_pseudo_onset(raw_results, out, CLIP)
pseudo_feat.to_csv(pseudo_feature_path, index=False)
pseudo_stats.to_csv(pseudo_stat_path, index=False)

# Sliding-window trajectory: recompute recording-level effects across event
# aligned time windows to show when the PFCI v2 increase emerges.
slide_feature_path = out / "features" / "pfci_v2_sliding_window_features.csv"
slide_stat_path = out / "statistics" / "pfci_v2_sliding_window_stats.csv"
slide_source_path = out / "source_data" / "pfci_v2_sliding_window_recording_diffs.csv"
print("run sliding event-aligned trajectory", flush=True)
slide_feat, slide_stats, slide_rec = make_sliding(raw_results, out)
slide_feat.to_csv(slide_feature_path, index=False)
slide_stats.to_csv(slide_stat_path, index=False)
slide_rec.to_csv(slide_source_path, index=False)

# Mixed-effects corroboration: fit model-based checks using epoch-level data.
# If statsmodels warns that the random-effects covariance is singular, interpret
# this as a fragile supplementary model; the recording-level paired result is
# still the primary evidence.
mixed_path = out / "statistics" / "pfci_v2_mixed_effects_stats.csv"
print("run mixed-effects corroboration", flush=True)
mixed_effects(out).to_csv(mixed_path, index=False)

# Component ablation: remove one component at a time to see whether the effect
# depends on a single PFCI v2 term.
ablation_path = out / "statistics" / "pfci_v2_component_ablation_stats.csv"
print("run component ablation", flush=True)
component_ablation(out).to_csv(ablation_path, index=False)

# Band/network specificity: test whether the finding is specific to the chosen
# frequency-band and ROI-network components.
specificity_feature_path = out / "features" / "pfci_v2_band_network_specificity_features.csv"
specificity_stat_path = out / "statistics" / "pfci_v2_band_network_specificity_stats.csv"
print("run band/network specificity", flush=True)
specificity_feat, specificity_stats = band_network_specificity(raw_results, out)
specificity_feat.to_csv(specificity_feature_path, index=False)
specificity_stats.to_csv(specificity_stat_path, index=False)

# Low-beta boundary sensitivity: repeat scoring with alternate low-beta ranges.
band_feature_path = out / "features" / "pfci_v2_low_beta_sensitivity_features.csv"
band_stat_path = out / "statistics" / "pfci_v2_low_beta_sensitivity_stats.csv"
print("run low-beta boundary sensitivity", flush=True)
band_feat, band_stats = low_beta_sensitivity(out)
band_feat.to_csv(band_feature_path, index=False)
band_stats.to_csv(band_stat_path, index=False)

# Artifact matching: match NW and PreLate epochs on artifact levels before
# retesting the PFCI v2 effect.
matched_path = out / "features" / "pfci_v2_artifact_matched_epochs.csv"
match_stat_path = out / "statistics" / "pfci_v2_artifact_matching_stats.csv"
match_balance_path = out / "statistics" / "pfci_v2_artifact_matching_balance.csv"
print("run artifact matching", flush=True)
matched, match_stats, match_balance = artifact_matching(out)
matched.to_csv(matched_path, index=False)
match_stats.to_csv(match_stat_path, index=False)
match_balance.to_csv(match_balance_path, index=False)

# ECG/IO controls: attach peripheral physiology metrics and test whether they
# explain the PFCI v2 effect.
ecg_feature_path = out / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv"
ecg_stat_path = out / "statistics" / "pfci_v2_ecg_io_control_stats.csv"
print("run ECG/IO controls", flush=True)
ecg_data = add_ecg_io_metrics(out)
ecg_data.to_csv(ecg_feature_path, index=False)
ecg_io_stats(ecg_data).to_csv(ecg_stat_path, index=False)

# Channel jackknife: repeat the effect after leaving out channels to assess
# whether one channel dominates the result.
jack_path = out / "statistics" / "pfci_v2_channel_jackknife_stats.csv"
print("run channel jackknife", flush=True)
channel_jackknife(out).to_csv(jack_path, index=False)

# Recording influence diagnostics: quantify how much each recording contributes
# to the primary result.
influence_path = out / "statistics" / "pfci_v2_recording_influence_diagnostics.csv"
print("run recording influence diagnostics", flush=True)
influence_diagnostics(out, raw_results).to_csv(influence_path, index=False)

# Split-half reliability: test whether recording-level effects are consistent
# across independent halves of the data.
split_path = out / "statistics" / "pfci_v2_split_half_recording_effects.csv"
rel_path = out / "statistics" / "pfci_v2_reliability_stats.csv"
print("run split-half reliability", flush=True)
split, rel = split_half_reliability(out)
split.to_csv(split_path, index=False)
rel.to_csv(rel_path, index=False)

# Draw the supplementary figures that summarize the additional validations.
print("make supplementary figures", flush=True)
make_figures(out)
print(f"additional PFCI validations complete: {out}", flush=True)
