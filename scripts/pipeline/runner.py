"""Direct script for the filtered-task PFCI pipeline.

Edit the fixed parameters below, then run this file in PyCharm. Other scripts
should import reusable helpers from ``run_pfci_end_to_end_fast.py``, not from
this direct runner, so importing helpers does not accidentally run the pipeline.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# PyCharm console/selection execution may not define __file__. In normal script
# execution it is available; otherwise infer the pipeline folder from cwd.
if "__file__" in globals():
    SCRIPT_DIR = Path(__file__).resolve().parent
else:
    cwd = Path.cwd()
    candidates = [cwd, cwd / "scripts" / "pipeline"]
    SCRIPT_DIR = next((path for path in candidates if (path / "analysis_stats.py").exists()), cwd)

PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_INPUT_ROOTS = Path("D:/Data/EEG_FoG/r8gmbtv7w2-3/Filtered Data")
DEFAULT_OUTPUT = PROJECT_ROOT / "results_pfci_console"

# Make sibling pipeline modules importable before the local imports below.
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis_stats import adjust, decoding, paired_test
from config import EEG_CHANNELS, FS, PFCI_COMPONENTS, POWER_MARKERS, SEED, WINDOW_DEFS
from data_io import list_tasks, load_task
from epochs import extract_events, make_epochs
from features import band_analytic, comps_from_analytic, fill_artifact_metrics, power_features
from figures import figures
from outputs import ensure_dirs, save_csv_aliases, source_tables, write_results_readme
from scoring import add_pfci, capdf


# Fixed run parameters. Edit these values directly when you want a different run.
# The run_all_reproducible scripts can override these with environment variables
# without requiring command-line argument parsing in this PyCharm-friendly script.
def env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment override for launcher compatibility."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}


INPUT_ROOTS = os.environ.get("PFCI_INPUT_ROOTS", str(DEFAULT_INPUT_ROOTS))
OUTPUT = Path(os.environ.get("PFCI_OUTPUT", str(DEFAULT_OUTPUT)))
N_PERM = int(os.environ.get("PFCI_N_PERM", "1000"))
MAX_NW_PER_TASK = int(os.environ.get("PFCI_MAX_NW_PER_TASK", "10"))
CHANNELPAIR_CAP = int(os.environ.get("PFCI_CHANNELPAIR_CAP", "10"))
SKIP_CHANNEL_PAIR = env_bool("PFCI_SKIP_CHANNEL_PAIR", False)
SKIP_DECODING = env_bool("PFCI_SKIP_DECODING", False)
SEED_VALUE = int(os.environ.get("PFCI_SEED", str(SEED)))


def pre_fog_windows() -> list[tuple[str, str, float]]:
    """Return pre-FoG window state, label, and midpoint from WINDOW_DEFS."""
    return [
        (state, f"{t0:g} to {t1:g} s", (t0 + t1) / 2)
        for state, t0, t1, kind in WINDOW_DEFS
        if kind == "pre"
    ]


def keep_recordings_with_state_counts(df: pd.DataFrame, required: dict[str, int]) -> pd.DataFrame:
    """Keep recordings with enough epochs in each required state."""
    counts = df.groupby(["recording_id", "state"]).size().unstack(fill_value=0)
    keep_mask = pd.Series(True, index=counts.index)
    for state, min_count in required.items():
        state_counts = counts[state] if state in counts.columns else pd.Series(0, index=counts.index)
        keep_mask &= state_counts >= min_count
    keep = counts.index[keep_mask]
    return df[df["recording_id"].isin(keep)].copy()


run_config = {
    "input": INPUT_ROOTS,
    "output": str(OUTPUT),
    "n_perm": N_PERM,
    "max_nw_per_task": MAX_NW_PER_TASK,
    "channelpair_cap": CHANNELPAIR_CAP,
    "skip_channel_pair": SKIP_CHANNEL_PAIR,
    "skip_decoding": SKIP_DECODING,
    "seed": SEED_VALUE,
}

out = Path(OUTPUT)
ensure_dirs(out) # generate result folders in the output directory
roots = [Path(x.strip()) for x in INPUT_ROOTS.split(",") if x.strip()]
with open(out / "logs" / "run_config.json", "w", encoding="utf-8") as fh:
    json.dump(run_config, fh, indent=2) # Writes the run settings to a JSON file: results_pfci_console/logs/run_config.json

# Discover all input task files and write a manifest before computation.
tasks = list_tasks(roots) # Searches inside your input folder recursively for files named task_*.txt and returns a list of dictionaries
pd.DataFrame(tasks).to_csv(out / "audit" / "task_file_manifest.csv", index=False) # saves task list as:results_pfci_console/audit/task_file_manifest.csv
print(f"tasks {len(tasks)}", flush=True)

audit_rows: list[dict] = []
epoch_rows: list[dict] = []
event_rows: list[dict] = []
wpli_rows: list[dict] = []
power_rows: list[dict] = []

# For each task: load labels/EEG, create epochs, and compute per-epoch connectivity and power features.
for i, task in enumerate(tasks, 1):
    print(f"[{i}/{len(tasks)}] {task['recording_id']}/{task['task_id']}", flush=True)
    df, spec = load_task(Path(task["file_path"])) # load data from each task
    labels = df["label"].to_numpy(int)
    events = extract_events(labels) # extract FoG events, between (starting_index, ending_index)
    audit_rows.append(
        {
            "recording_id": task["recording_id"],
            "subject_id": task["subject_id"],
            "task_id": task["task_id"],
            "file_path": task["file_path"],
            "path": task["file_path"],
            "n_rows": int(len(df)),
            "n_samples": int(len(df)),
            "n_columns": int(spec["n_columns"]),
            "duration_sec": float(len(df) / FS),
            "has_fog": bool(np.any(labels == 1)),
            "fog_samples": int(np.sum(labels == 1)),
            "fog_duration_sec": float(np.sum(labels == 1) / FS),
            "fog_ratio": float(np.mean(labels == 1)),
            "n_fog_events": int(len(events)),
            "missing_values": int(spec["missing_values"]),
            "format_detected": spec["format_detected"],
        }
    )
    task_events, task_epochs = make_epochs(task, labels, MAX_NW_PER_TASK, SEED_VALUE)
    event_rows.extend(task_events)
    epoch_rows.extend(task_epochs)
    if not task_epochs:
        continue

    eeg = df[EEG_CHANNELS].to_numpy(float)
    for er in task_epochs:
        start = int(er["start"])
        end = int(er["end"])
        seg_eeg = eeg[start:end, :]
        ch_an, roi_an = band_analytic(seg_eeg) ## filter EEG and convert into analytic signals
        feat_end = ch_an["low_beta"].shape[0]
        base = {  # This metadata lets later tables know which recording, task, and event each epoch came from.
            key: er[key]
            for key in [
                "epoch_id",
                "recording_id",
                "subject_id",
                "task_id",
                "event_id",
                "state",
                "start_sample",
                "end_sample",
                "start",
                "end",
                "duration_sec",
                "valid",
                "file_path",
                "path",
            ]
        }
        wpli_rows.append({**base, **comps_from_analytic(ch_an, roi_an, 0, feat_end, "channel_average")})
        power_rows.append({**base, **power_features(seg_eeg)}) # total power as spectral features
    print(f"completed {task['recording_id']}/{task['task_id']} epochs={len(task_epochs)}", flush=True)

# Save audit, event, epoch, and feature tables. Downstream statistics and
# figures read these CSVs instead of recomputing silently.
audit = pd.DataFrame(audit_rows)
save_csv_aliases(audit, out / "audit" / "task_audit.csv", out / "audit" / "task_audit_from_raw.csv") # one row per task
recording = (
    audit.groupby("recording_id")
    .agg(
        subject_id=("subject_id", "first"),
        n_tasks=("task_id", "count"),
        n_rows=("n_rows", "sum"),
        n_samples=("n_samples", "sum"),
        duration_sec=("duration_sec", "sum"),
        fog_samples=("fog_samples", "sum"),
        fog_duration_sec=("fog_duration_sec", "sum"),
        n_fog_events=("n_fog_events", "sum"),
        missing_values=("missing_values", "sum"),
    )
    .reset_index()
)
recording["has_fog"] = recording["fog_samples"] > 0
recording["fog_ratio"] = recording["fog_samples"] / recording["n_samples"]
save_csv_aliases(recording, out / "audit" / "recording_audit.csv", out / "audit" / "recording_audit_from_raw.csv") # one row per recording

pd.DataFrame(event_rows).to_csv(out / "events" / "fog_events_from_raw.csv", index=False)
epochs = pd.DataFrame(epoch_rows)
epochs.to_csv(out / "epochs" / "epoch_index_from_raw.csv", index=False)

wpli_artifact = fill_artifact_metrics(pd.DataFrame(wpli_rows))
wpli_artifact.to_csv(out / "features" / "roi_average_wpli_features_all_epochs.csv", index=False)
power = pd.DataFrame(power_rows)
# copy the artifact metrics: emg_rms and acc_rms to the spectral power feature table before saving it
if not wpli_artifact.empty and "epoch_id" in wpli_artifact.columns:
    artifact = wpli_artifact[["epoch_id", "emg_rms", "acc_rms"]]
    power = power.drop(columns=[c for c in ["emg_rms", "acc_rms"] if c in power.columns], errors="ignore")
    power = power.merge(artifact, on="epoch_id", how="left")
power.to_csv(out / "features" / "spectral_power_features_all_epochs.csv", index=False)

# PFCI computation and primary statistics / hypothesis test
main_states = ["NW", "PreLate"] # compare the late pre-FoG window against NW baseline.
main_roi_raw = capdf(wpli_artifact, main_states, 10, SEED_VALUE)
main_roi_raw = keep_recordings_with_state_counts(main_roi_raw, {"NW": 2, "PreLate": 1})
main_roi = add_pfci(main_roi_raw)
main_roi.to_csv(out / "features" / "pfci_epoch_main_roi_average_cap10.csv", index=False)
# The primary test is if PFCI value in PreLate epochs is higher than in NW epochs?
main_stats = [paired_test(main_roi, "PFCI", "PreLate", "Main ROI-average")]

# Component-level hypothesis tests: if each component value in PreLate epochs is also higher than in NW epochs?
comp_stats = adjust(
    pd.DataFrame(
        [
        paired_test(main_roi, component["component"], "PreLate", component["label"])
            for component in PFCI_COMPONENTS
        ]
    )
)
comp_stats.to_csv(out / "statistics" / "pfci_component_stats.csv", index=False)

# Channel-pair analysis is slower, so the runner can skip it and compute
# it later with compute_channel_pair_posthoc.py.
if not SKIP_CHANNEL_PAIR:
    # it keeps at most 10 NW epochs and at most 10 PreLate epochs.
    selected = capdf(epochs, main_states, CHANNELPAIR_CAP, SEED_VALUE)
    selected = keep_recordings_with_state_counts(selected, {"NW": 2, "PreLate": 1})
    cp_rows = []
    for path, group in selected.groupby("path"): # each path corresponds to a task
        df, _ = load_task(Path(path))
        eeg = df[EEG_CHANNELS].to_numpy(float)
        for _, er in group.iterrows(): # Loops through each selected epoch from this task.
            seg_eeg = eeg[int(er.start) : int(er.end), :]
            ch_an, roi_an = band_analytic(seg_eeg)
            feat_end = ch_an["low_beta"].shape[0]
            base = {
                key: er[key]
                for key in [
                    "epoch_id",
                    "recording_id",
                    "subject_id",
                    "task_id",
                    "event_id",
                    "state",
                    "start_sample",
                    "end_sample",
                    "start",
                    "end",
                    "duration_sec",
                    "valid",
                    "file_path",
                    "path",
                ]
            }
            cp_rows.append({**base, "emg_rms": np.nan, "acc_rms": np.nan, **comps_from_analytic(ch_an, roi_an, 0, feat_end, "channel_pair")})
    cp = add_pfci(pd.DataFrame(cp_rows))
    cp.to_csv(out / "features" / "pfci_epoch_channel_pair_cap10.csv", index=False)
    main_stats.append(paired_test(cp, "PFCI", "PreLate", "Channel-pair"))

main_stats_df = adjust(pd.DataFrame(main_stats))  # There are two tests to adjust: Main ROI-average and Channel-pair (n=2)
# output both main and channel stats
main_stats_df.to_csv(out / "statistics" / "pfci_main_and_channel_pair_stats.csv", index=False)
# copy only main stats from pfci_main_and_channel_pair_stats.csv to output
main_stats_df.query("label == 'Main ROI-average'").to_csv(out / "statistics" / "pfci_main_stats.csv", index=False)

# Window sensitivity tests the performance of windows from different pre-fog states.
window_stats = []
window_midpoints = {}
for state, label, midpoint in pre_fog_windows():
    window_midpoints[label] = midpoint
    data_raw = capdf(wpli_artifact, ["NW", state], 10, SEED_VALUE)
    data_raw = keep_recordings_with_state_counts(data_raw, {"NW": 2, state: 1})
    data = add_pfci(data_raw)
    stat = paired_test(data, "PFCI", state, label)
    stat["state_b"] = state
    window_stats.append(stat)
window_stats_df = adjust(pd.DataFrame(window_stats))
window_stats_df.to_csv(out / "statistics" / "pfci_window_sensitivity_stats.csv", index=False)
pd.DataFrame(
    [
        {
            "window": row.label,
            "time_mid_sec": window_midpoints[row.label],
            "mean_diff": row.mean_diff,
            "ci_low": row.ci_low,
            "ci_high": row.ci_high,
        }
        for _, row in window_stats_df.iterrows()
    ]
).to_csv(out / "statistics" / "pfci_window_profile_summary.csv", index=False)

# Sampling sensitivity repeats the main test under several epoch caps.
sampling_rows = []
for cap in [5, 10, 20, None]:
    sampling_raw = capdf(wpli_artifact, main_states, cap, SEED_VALUE)
    sampling_raw = keep_recordings_with_state_counts(sampling_raw, {"NW": 2, "PreLate": 1})
    sampling_rows.append(
        paired_test(
            add_pfci(sampling_raw),
            "PFCI",
            "PreLate",
            f"Cap {cap}" if cap is not None else "All epochs",
        )
    )
sampling = adjust(pd.DataFrame(sampling_rows))
sampling.to_csv(out / "statistics" / "pfci_sampling_sensitivity_stats.csv", index=False)

# Simple artifact exclusion recomputes PFCI values after removing high EMG or ACC/Gyro epochs.
artifact_removal_stats = []
base = wpli_artifact[wpli_artifact["state"].isin(main_states)] # keeps only NW and PreLate
for metric, label in [("emg_rms", "Remove high EMG"), ("acc_rms", "Remove high ACC/Gyro")]:
    parts = []
    for recording_id, rec_df in base.groupby("recording_id"): # Processes each recording separately.
        threshold = rec_df[metric].quantile(0.8) # Finds the 80th percentile for that recording.
        parts.append(rec_df[rec_df[metric] <= threshold]) # Keeps only epochs at or below that threshold.
    artifact_raw = capdf(pd.concat(parts), main_states, 10, SEED_VALUE)
    artifact_raw = keep_recordings_with_state_counts(artifact_raw, {"NW": 2, "PreLate": 1})
    artifact_removal_stats.append(
        paired_test(
            add_pfci(artifact_raw),
            "PFCI",
            "PreLate",
            label,
        )
    )
artifact_removal_stats_df = adjust(pd.DataFrame(artifact_removal_stats))
artifact_removal_stats_df.to_csv(out / "statistics" / "pfci_artifact_exclusion_stats.csv", index=False)

# Power features are analyzed separately from PFCI connectivity features.
power_stats = []
power_main = capdf(power, main_states, 10, SEED_VALUE)
power_main = keep_recordings_with_state_counts(power_main, {"NW": 1, "PreLate": 1})
for marker in POWER_MARKERS:
    stat = paired_test(power_main, marker["marker"], "PreLate", marker["label"])
    stat["marker"] = marker["marker"]
    power_stats.append(stat)
power_stats_df = adjust(pd.DataFrame(power_stats))
power_stats_df.to_csv(out / "statistics" / "spectral_power_primary_stats.csv", index=False)

# Optional supplemental decoding uses power features only, not PFCI.
if not SKIP_DECODING:
    dec, null = decoding(power, SEED_VALUE, N_PERM)
    dec.to_csv(out / "statistics" / "classification_fixed_score_permutation.csv", index=False)
    null.to_csv(out / "statistics" / "classification_fixed_score_permutation_null.csv", index=False)

# Final presentation layer: source-data tables, figures, and result README.
source_tables(out)
figures(out)
write_results_readme(out)
print(f"done {out}", flush=True)
