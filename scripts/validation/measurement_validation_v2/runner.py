"""Direct script for PFCI v2 measurement validation.

This file is intentionally written as a straightforward PyCharm-friendly script:
set the fixed parameters below, then run the file. Reusable constants, scoring,
statistics, and figure helpers live in the neighboring
measurement_validation_v2 modules.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd


def _resolve_script_dir() -> Path:
    """Find this script's folder when __file__ is unavailable in IPython."""
    # Normal script execution defines __file__, so the script location is direct.
    if "__file__" in globals():
        return Path(__file__).resolve().parent

    # IPython/PyCharm selection execution may not define __file__. In that case,
    # search common project-relative locations starting from the current cwd.
    cwd = Path.cwd().resolve()
    candidates = [
        cwd,
        cwd / "measurement_validation_v2",
        cwd / "scripts" / "validation" / "measurement_validation_v2",
    ]
    for parent in cwd.parents:
        candidates.append(parent / "scripts" / "validation" / "measurement_validation_v2")

    for candidate in candidates:
        if (candidate / "runner.py").exists() and (candidate / "config.py").exists():
            return candidate

    # Fail with an actionable message if the script folder cannot be inferred.
    raise RuntimeError(
        "Could not locate scripts/validation/measurement_validation_v2. "
        "Run this file from the project root or as a normal Python script."
    )


# Allow this file to run either as part of the measurement_validation_v2 package
# or as a top-level script in PyCharm.
if __package__ in {None, ""}:
    # Direct execution: add scripts/validation to sys.path so the package can be imported.
    SCRIPT_DIR = _resolve_script_dir()
    VALIDATION_DIR = SCRIPT_DIR.parent
    if str(VALIDATION_DIR) not in sys.path:
        sys.path.insert(0, str(VALIDATION_DIR))
    from measurement_validation_v2.config import (  # type: ignore
        COMPONENT_LABELS,
        DEFAULT_OUTPUT,
        DEFAULT_SOURCE_RESULTS,
        PFCI_COMPONENTS,
        SEED,
        STATE_LABELS,
    )
    from measurement_validation_v2.figures import figure1, figure2, figure3, figure4, style  # type: ignore
    from measurement_validation_v2.outputs import write_results_readme  # type: ignore
    from measurement_validation_v2.scoring import add_pfci_v2, residualize_artifacts  # type: ignore
    from measurement_validation_v2.stats import adjust_family, capdf, paired_stats, recording_diffs, support_score  # type: ignore
else:
    # Package execution: use relative imports, for example python -m ...
    from .config import (
        COMPONENT_LABELS,
        DEFAULT_OUTPUT,
        DEFAULT_SOURCE_RESULTS,
        PFCI_COMPONENTS,
        SEED,
        STATE_LABELS,
    )
    from .figures import figure1, figure2, figure3, figure4, style
    from .outputs import write_results_readme
    from .scoring import add_pfci_v2, residualize_artifacts
    from .stats import adjust_family, capdf, paired_stats, recording_diffs, support_score


# Fixed run parameters. Edit these values directly when you want a different run.
# The run_all_reproducible_v2 scripts can override these with environment
# variables while this file remains simple to run directly in PyCharm.
RESULTS = Path(os.environ.get("PFCI_V2_SOURCE_RESULTS", str(DEFAULT_SOURCE_RESULTS)))
OUT = Path(os.environ.get("PFCI_V2_OUTPUT", str(DEFAULT_OUTPUT)))
CLIP = float(os.environ.get("PFCI_V2_CLIP", "5.0"))
SEED_VALUE = int(os.environ.get("PFCI_V2_SEED", str(SEED)))


def ensure(out: Path) -> None:
    """Create the output folders used by this validation script."""
    for rel in ["features", "statistics", "source_data", "figures/main", "figures/supplementary", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


def make_validation_matrix(
    primary: pd.DataFrame,
    window: pd.DataFrame,
    sampling: pd.DataFrame,
    artifact: pd.DataFrame,
    channel: pd.DataFrame,
) -> pd.DataFrame:
    """Combine key validation statistics into one summary table."""
    rows = []

    # Select the main validation checks that summarize the evidence for PFCI v2.
    selected = [
        ("Primary late pre-FoG", primary.iloc[0], "Primary"),
        ("Onset-contamination control", window.loc[window["state"] == "PreControl"].iloc[0], "Temporal specificity"),
        ("Early pre-FoG negative control", window.loc[window["state"] == "PreEarly"].iloc[0], "Temporal specificity"),
        ("Channel-pair validation", channel.iloc[0], "Connectivity validation"),
    ]

    # Add one row for each named core validation check.
    for label, row, category in selected:
        item = row.to_dict()
        item["validation_label"] = label
        item["category"] = category
        rows.append(item)

    # Add rows for epoch-count robustness checks.
    for _, row in sampling.iterrows():
        item = row.to_dict()
        item["validation_label"] = f"Sampling: {row['label']}"
        item["category"] = "Sampling robustness"
        rows.append(item)

    # Add rows for artifact-control checks.
    for _, row in artifact.iterrows():
        item = row.to_dict()
        item["validation_label"] = row["label"]
        item["category"] = "Artifact control"
        rows.append(item)

    # Convert FDR-adjusted p-values into a compact support score for reporting.
    mat = pd.DataFrame(rows)
    mat["support_score"] = mat["fdr_p"].apply(support_score)
    return mat


# Resolve fixed run parameters into local variables used by the script below.
results = Path(RESULTS)
out = Path(OUT)
clip = CLIP
seed = SEED_VALUE

# Prepare output directories, apply plotting style, and save the run settings.
ensure(out)
style()
with open(out / "logs" / "run_config.json", "w", encoding="utf-8") as fh:
    json.dump({"source_results": str(results), "output": str(out), "clip": clip, "seed": seed}, fh, indent=2)

# Load the ROI-average wPLI feature table produced by the original pipeline.
# Then compute PFCI v2 once on all available epochs so every downstream analysis
# uses the same recording-specific NW baseline parameters.
roi_raw = pd.read_csv(results / "features" / "roi_average_wpli_features_all_epochs.csv")
roi = add_pfci_v2(roi_raw, clip)
baseline = roi.attrs["baseline"]
roi.attrs = {}

# Save the full PFCI v2 epoch table and the baseline parameters used to create it.
roi.to_csv(out / "features" / "pfci_v2_epoch_roi_all_available.csv", index=False)
baseline.to_csv(out / "features" / "pfci_v2_nw_baseline_parameters.csv", index=False)

# Create the primary balanced dataset: at most 10 NW and 10 PreLate epochs per recording.
roi_cap10 = capdf(roi, ["NW", "PreLate"], 10) # For each recording, keep only NW and PreLate epochs. Within each recording/state group, keep at most 10 epochs.
roi_cap10.to_csv(out / "features" / "pfci_v2_epoch_roi_cap10.csv", index=False)

# Load the slower channel-pair validation features from the original pipeline and
# score them with the same PFCI v2 normalization procedure.
cp_raw = pd.read_csv(results / "features" / "pfci_epoch_channel_pair_cap10.csv")
cp = add_pfci_v2(cp_raw, clip)
cp.attrs = {}
cp.to_csv(out / "features" / "pfci_v2_epoch_channel_pair_cap10.csv", index=False)

# Primary hypothesis test: compare PFCI v2 in late pre-FoG epochs against NW.
primary = adjust_family(pd.DataFrame([paired_stats(roi_cap10, "PreLate", "PFCI v2 ROI-average", family="primary")]))
primary.to_csv(out / "statistics" / "pfci_v2_primary_stats.csv", index=False)

# State-specificity checks: repeat paired comparisons for each analysis state.
# This tests whether the effect is specific to late pre-FoG or also appears in
# earlier/control/FoG/post windows.
state_rows = []
state_rec_rows = []
for state, label in STATE_LABELS.items():
    state_df = capdf(roi, ["NW", state], 10)
    state_rows.append(paired_stats(state_df, state, label, family="state_specificity"))

    # Save per-recording differences for Figure V2.2 source data.
    rec = recording_diffs(state_df, state)
    rec["state"] = state
    state_rec_rows.append(rec)
state_stats = adjust_family(pd.DataFrame(state_rows))
state_stats.to_csv(out / "statistics" / "pfci_v2_state_specificity_stats.csv", index=False)
pd.concat(state_rec_rows, ignore_index=True).to_csv(out / "source_data" / "FigureV2_2_state_recording_diffs.csv", index=False)

# Sampling robustness: repeat the primary comparison with different per-state
# epoch caps to check whether the finding depends on using exactly cap=10.
sampling_rows = []
for cap, label in [(5, "Cap 5"), (10, "Cap 10"), (20, "Cap 20"), (None, "All epochs")]:
    sampling_rows.append(paired_stats(capdf(roi, ["NW", "PreLate"], cap), "PreLate", label, family="sampling"))
sampling = adjust_family(pd.DataFrame(sampling_rows))
sampling.to_csv(out / "statistics" / "pfci_v2_sampling_stats.csv", index=False)

# Artifact controls: first exclude each recording's highest 20% artifact epochs,
# then test whether the NW-vs-PreLate effect remains.
artifact_rows = []
base = roi[roi["state"].isin(["NW", "PreLate"])]
for metric, label in [("emg_rms", "Remove high EMG"), ("acc_rms", "Remove high ACC/Gyro")]:
    parts = []
    for _, rec_df in base.groupby("recording_id"):
        threshold = rec_df[metric].quantile(0.8)
        part = rec_df[rec_df[metric] <= threshold].copy()
        part.attrs = {}
        parts.append(part)
    artifact_rows.append(paired_stats(capdf(pd.concat(parts), ["NW", "PreLate"], 10), "PreLate", label, family="artifact"))

# Artifact residualization: remove linear EMG and ACC/Gyro contributions from
# PFCI v2 within each recording, then repeat the primary paired comparison.
resid = residualize_artifacts(base)
artifact_rows.append(
    paired_stats(
        capdf(resid, ["NW", "PreLate"], 10),
        "PreLate",
        "Residualized EMG + ACC/Gyro",
        value="PFCI_v2_artifact_resid",
        family="artifact",
    )
)
artifact = adjust_family(pd.DataFrame(artifact_rows))
artifact.to_csv(out / "statistics" / "pfci_v2_artifact_stats.csv", index=False)

# Channel-pair validation: confirm the result using channel-pair averaged wPLI
# rather than ROI-average analytic signals.
channel = adjust_family(pd.DataFrame([paired_stats(cp, "PreLate", "PFCI v2 channel-pair", family="channel_pair")]))
channel.to_csv(out / "statistics" / "pfci_v2_channel_pair_stats.csv", index=False)
cp_rec = recording_diffs(cp, "PreLate")
cp_rec.to_csv(out / "source_data" / "FigureV2_3_channel_pair_recording_diffs.csv", index=False)

# Save the per-recording differences for the main Figure V2.1 source data.
main_rec = recording_diffs(roi_cap10, "PreLate")
main_rec.to_csv(out / "source_data" / "FigureV2_1_recording_diffs.csv", index=False)

# Leave-one-recording-out robustness: repeat the primary test after removing
# each recording once to check whether one recording drives the effect.
loo_rows = []
for rec_id in main_rec["recording_id"]:
    kept = roi_cap10[roi_cap10["recording_id"] != rec_id]
    stat = paired_stats(kept, "PreLate", "leave-one-out", family="leave_one_out")
    stat["excluded_recording"] = rec_id
    loo_rows.append(stat)
loo = adjust_family(pd.DataFrame(loo_rows))
loo.to_csv(out / "statistics" / "pfci_v2_leave_one_recording_out.csv", index=False)

# Combine the most important validation results into one compact report table.
validation = make_validation_matrix(primary, state_stats, sampling, artifact, channel)
validation.to_csv(out / "statistics" / "pfci_v2_validation_matrix.csv", index=False)

# Component-level v2 effects: test each normalized component separately to show
# which terms contribute to the mean PFCI v2 score.
component_rows = []
for component in PFCI_COMPONENTS:
    z_col = f"z_{component}"
    stat = paired_stats(roi_cap10, "PreLate", COMPONENT_LABELS[component], value=z_col, family="components")
    stat["component"] = component
    component_rows.append(stat)
components = adjust_family(pd.DataFrame(component_rows))
components.to_csv(out / "statistics" / "pfci_v2_component_stats.csv", index=False)

# Generate the main/supplementary figures from the saved tables.
figure1(out, results)
figure2(out)
figure3(out)
figure4(out, results)

# Write a README inside the output folder summarizing produced files and results.
write_results_readme(out)

print(f"PFCI v2 measurement validation complete: {out}", flush=True)
