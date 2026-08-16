"""Direct script for raw EEG PFCI validation.

Edit the fixed parameters below, then run this file in PyCharm. The parent
``run_pfci_raw_validation.py`` file remains a compatibility bridge for old
imports and old command-line usage.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    SCRIPT_DIR = Path(__file__).resolve().parent
    RAW_DIR = SCRIPT_DIR.parent
    if str(RAW_DIR) not in sys.path:
        sys.path.insert(0, str(RAW_DIR))
    from audit_raw_dataset_alignment import audit_alignment, audit_raw_zip  # type: ignore
    from raw_pfci_validation.config import (  # type: ignore
        DEFAULT_BOOTSTRAP,
        DEFAULT_CAP,
        DEFAULT_FILTERED_DIR,
        DEFAULT_FILTERED_RESULTS,
        DEFAULT_OUTPUT,
        DEFAULT_RAW_ZIP,
        SEED as DEFAULT_SEED,
    )
    from raw_pfci_validation.features import compute_features  # type: ignore
    from raw_pfci_validation.outputs import ensure, make_figure, write_report  # type: ignore
    from raw_pfci_validation.scoring import add_pfci, add_raw_samples, paired_stats  # type: ignore
else:
    from audit_raw_dataset_alignment import audit_alignment, audit_raw_zip
    from .config import (
        DEFAULT_BOOTSTRAP,
        DEFAULT_CAP,
        DEFAULT_FILTERED_DIR,
        DEFAULT_FILTERED_RESULTS,
        DEFAULT_OUTPUT,
        DEFAULT_RAW_ZIP,
        SEED as DEFAULT_SEED,
    )
    from .features import compute_features
    from .outputs import ensure, make_figure, write_report
    from .scoring import add_pfci, add_raw_samples, paired_stats


# Fixed run parameters. Edit these values directly for PyCharm runs.
# The old bridge and raw launcher override them with environment variables.
RAW_ZIP = os.environ.get("PFCI_RAW_ZIP", str(DEFAULT_RAW_ZIP)).strip()
FILTERED_DIR = Path(os.environ.get("PFCI_FILTERED_DIR", str(DEFAULT_FILTERED_DIR)))
FILTERED_RESULTS = Path(os.environ.get("PFCI_FILTERED_RESULTS", str(DEFAULT_FILTERED_RESULTS)))
OUTPUT = Path(os.environ.get("PFCI_RAW_VALIDATION_OUTPUT", os.environ.get("PFCI_RAW_RESULTS", str(DEFAULT_OUTPUT))))
BOOTSTRAP = int(os.environ.get("PFCI_RAW_BOOTSTRAP", str(DEFAULT_BOOTSTRAP)))
CAP = int(os.environ.get("PFCI_RAW_CAP", str(DEFAULT_CAP)))
SEED = int(os.environ.get("PFCI_RAW_SEED", str(DEFAULT_SEED)))
REUSE_FEATURES = os.environ.get("PFCI_RAW_REUSE_FEATURES", "").strip().lower() in {"1", "true", "yes", "y"}

if not RAW_ZIP:
    raise ValueError("Set RAW_ZIP near the top of this file, or set PFCI_RAW_ZIP before running.")

raw_zip = Path(RAW_ZIP)
filtered_dir = Path(FILTERED_DIR)
filtered_results = Path(FILTERED_RESULTS)
out = Path(OUTPUT)
ensure(out)

with open(out / "logs" / "raw_pfci_validation_config.json", "w", encoding="utf-8") as fh:
    json.dump(
        {
            "raw_zip": str(raw_zip),
            "filtered_dir": str(filtered_dir),
            "filtered_results": str(filtered_results),
            "output": str(out),
            "bootstrap": BOOTSTRAP,
            "cap": CAP,
            "seed": SEED,
            "reuse_features": REUSE_FEATURES,
        },
        fh,
        indent=2,
    )

rec_df, sensor_df = audit_raw_zip(raw_zip)
align_df = audit_alignment(filtered_dir, rec_df)
rec_df.to_csv(out / "audit" / "raw_recording_audit.csv", index=False)
sensor_df.to_csv(out / "audit" / "raw_sensor_csv_audit.csv", index=False)
align_df.to_csv(out / "audit" / "raw_filtered_alignment_audit.csv", index=False)

epochs = pd.read_csv(filtered_results / "epochs" / "epoch_index_from_raw.csv")
epochs = epochs[epochs["valid"].astype(bool)].copy()
epochs = epochs[epochs["state"].isin(["NW", "PreEarly", "PreLate", "PreControl"])].copy()
epochs = add_raw_samples(epochs, align_df)
epochs.to_csv(out / "features" / "raw_epoch_alignment_index.csv", index=False)

feature_path = out / "features" / "pfci_raw_epoch_roi_average.csv"
baseline_path = out / "features" / "pfci_raw_baseline_scaling.csv"
if REUSE_FEATURES and feature_path.exists():
    features = pd.read_csv(feature_path)
    if "raw_average_ref" not in set(features["variant"].astype(str)):
        print("Existing raw feature CSV lacks raw_average_ref; recomputing raw features.", flush=True)
        features = compute_features(raw_zip, rec_df, epochs)
        features = add_pfci(features)
        baseline = features.attrs.get("baseline", pd.DataFrame())
        features.to_csv(feature_path, index=False)
        baseline.to_csv(baseline_path, index=False)
else:
    features = compute_features(raw_zip, rec_df, epochs)
    features = add_pfci(features)
    baseline = features.attrs.get("baseline", pd.DataFrame())
    features.to_csv(feature_path, index=False)
    baseline.to_csv(baseline_path, index=False)

stats, diffs = paired_stats(features, cap=CAP, n_boot=BOOTSTRAP, seed=SEED)
stats.to_csv(out / "statistics" / "pfci_raw_preprocessing_sensitivity_stats.csv", index=False)
diffs.to_csv(out / "statistics" / "pfci_raw_recording_differences.csv", index=False)
make_figure(stats, diffs, out)
write_report(out, stats)
print("Raw PFCI validation complete.", flush=True)
