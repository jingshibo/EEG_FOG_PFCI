"""Direct script for additional PFCI validation analyses.

Edit the fixed parameters below, then run this file in PyCharm. The old
``run_pfci_additional_validations.py`` file is now only a compatibility bridge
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


def env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment override for launcher compatibility."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}


def ensure(out: Path) -> None:
    """Create output folders used by the additional validation script."""
    for rel in ["statistics", "features", "source_data", "figures/supplementary", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


# Fixed run parameters. Edit these values directly for PyCharm runs.
# The run_all_reproducible_v2 scripts override them with environment variables.
RAW_RESULTS = Path(os.environ.get("PFCI_ADDITIONAL_RAW_RESULTS", str(DEFAULT_RAW_RESULTS)))
V2_RESULTS = Path(os.environ.get("PFCI_ADDITIONAL_V2_RESULTS", str(DEFAULT_V2_RESULTS)))
CLIP = float(os.environ.get("PFCI_ADDITIONAL_CLIP", "5.0"))
RESUME = env_bool("PFCI_ADDITIONAL_RESUME", False)
FORCE_PSEUDO = env_bool("PFCI_ADDITIONAL_FORCE_PSEUDO", False)

raw_results = Path(RAW_RESULTS)
out = Path(V2_RESULTS)
ensure(out)
run_config = {
    "raw_results": str(raw_results),
    "v2_results": str(out),
    "clip": CLIP,
    "resume": RESUME,
    "force_pseudo": FORCE_PSEUDO,
}
with open(out / "logs" / "additional_validations_config.json", "w", encoding="utf-8") as fh:
    json.dump(run_config, fh, indent=2)


def done(*paths: Path) -> bool:
    return RESUME and all(path.exists() for path in paths)


def log(message: str) -> None:
    print(message, flush=True)


pseudo_feature_path = out / "features" / "pfci_v2_pseudo_onset_features.csv"
pseudo_stat_path = out / "statistics" / "pfci_v2_pseudo_onset_negative_control.csv"
if done(pseudo_feature_path, pseudo_stat_path) and not FORCE_PSEUDO:
    log("skip pseudo-onset negative control")
else:
    log("run pseudo-onset negative control")
    pseudo_feat, pseudo_stats = make_pseudo_onset(raw_results, out, CLIP)
    pseudo_feat.to_csv(pseudo_feature_path, index=False)
    pseudo_stats.to_csv(pseudo_stat_path, index=False)

slide_feature_path = out / "features" / "pfci_v2_sliding_window_features.csv"
slide_stat_path = out / "statistics" / "pfci_v2_sliding_window_stats.csv"
slide_source_path = out / "source_data" / "pfci_v2_sliding_window_recording_diffs.csv"
if done(slide_feature_path, slide_stat_path, slide_source_path):
    log("skip sliding event-aligned trajectory")
else:
    log("run sliding event-aligned trajectory")
    slide_feat, slide_stats, slide_rec = make_sliding(raw_results, out)
    slide_feat.to_csv(slide_feature_path, index=False)
    slide_stats.to_csv(slide_stat_path, index=False)
    slide_rec.to_csv(slide_source_path, index=False)

mixed_path = out / "statistics" / "pfci_v2_mixed_effects_stats.csv"
if done(mixed_path):
    log("skip mixed-effects corroboration")
else:
    log("run mixed-effects corroboration")
    mixed_effects(out).to_csv(mixed_path, index=False)

ablation_path = out / "statistics" / "pfci_v2_component_ablation_stats.csv"
if done(ablation_path):
    log("skip component ablation")
else:
    log("run component ablation")
    component_ablation(out).to_csv(ablation_path, index=False)

specificity_feature_path = out / "features" / "pfci_v2_band_network_specificity_features.csv"
specificity_stat_path = out / "statistics" / "pfci_v2_band_network_specificity_stats.csv"
if done(specificity_feature_path, specificity_stat_path):
    log("skip band/network specificity")
else:
    log("run band/network specificity")
    specificity_feat, specificity_stats = band_network_specificity(raw_results, out)
    specificity_feat.to_csv(specificity_feature_path, index=False)
    specificity_stats.to_csv(specificity_stat_path, index=False)

band_feature_path = out / "features" / "pfci_v2_low_beta_sensitivity_features.csv"
band_stat_path = out / "statistics" / "pfci_v2_low_beta_sensitivity_stats.csv"
if done(band_feature_path, band_stat_path):
    log("skip low-beta boundary sensitivity")
else:
    log("run low-beta boundary sensitivity")
    band_feat, band_stats = low_beta_sensitivity(out)
    band_feat.to_csv(band_feature_path, index=False)
    band_stats.to_csv(band_stat_path, index=False)

matched_path = out / "features" / "pfci_v2_artifact_matched_epochs.csv"
match_stat_path = out / "statistics" / "pfci_v2_artifact_matching_stats.csv"
match_balance_path = out / "statistics" / "pfci_v2_artifact_matching_balance.csv"
if done(matched_path, match_stat_path, match_balance_path):
    log("skip artifact matching")
else:
    log("run artifact matching")
    matched, match_stats, match_balance = artifact_matching(out)
    matched.to_csv(matched_path, index=False)
    match_stats.to_csv(match_stat_path, index=False)
    match_balance.to_csv(match_balance_path, index=False)

ecg_feature_path = out / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv"
ecg_stat_path = out / "statistics" / "pfci_v2_ecg_io_control_stats.csv"
if done(ecg_feature_path, ecg_stat_path):
    log("skip ECG/IO controls")
else:
    log("run ECG/IO controls")
    ecg_data = add_ecg_io_metrics(out)
    ecg_data.to_csv(ecg_feature_path, index=False)
    ecg_io_stats(ecg_data).to_csv(ecg_stat_path, index=False)

jack_path = out / "statistics" / "pfci_v2_channel_jackknife_stats.csv"
if done(jack_path):
    log("skip channel jackknife")
else:
    log("run channel jackknife")
    channel_jackknife(out).to_csv(jack_path, index=False)

influence_path = out / "statistics" / "pfci_v2_recording_influence_diagnostics.csv"
if done(influence_path):
    log("skip recording influence diagnostics")
else:
    log("run recording influence diagnostics")
    influence_diagnostics(out, raw_results).to_csv(influence_path, index=False)

split_path = out / "statistics" / "pfci_v2_split_half_recording_effects.csv"
rel_path = out / "statistics" / "pfci_v2_reliability_stats.csv"
if done(split_path, rel_path):
    log("skip split-half reliability")
else:
    log("run split-half reliability")
    split, rel = split_half_reliability(out)
    split.to_csv(split_path, index=False)
    rel.to_csv(rel_path, index=False)

log("make supplementary figures")
make_figures(out)
print(f"additional PFCI validations complete: {out}", flush=True)
