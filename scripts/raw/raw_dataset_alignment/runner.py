"""Direct script for raw BrainVision-to-filtered-task alignment auditing.

Edit the fixed parameters below, then run this file in PyCharm. The parent
``audit_raw_dataset_alignment.py`` file is now a compatibility bridge for old
imports and old command-line usage.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __package__ in {None, ""}:
    SCRIPT_DIR = Path(__file__).resolve().parent
    RAW_DIR = SCRIPT_DIR.parent
    if str(RAW_DIR) not in sys.path:
        sys.path.insert(0, str(RAW_DIR))
    from raw_dataset_alignment.audit import audit_alignment, audit_raw_zip  # type: ignore
    from raw_dataset_alignment.config import DEFAULT_FILTERED_DIR, DEFAULT_OUTPUT, DEFAULT_RAW_ZIP  # type: ignore
    from raw_dataset_alignment.outputs import write_readme_summary  # type: ignore
else:
    from .audit import audit_alignment, audit_raw_zip
    from .config import DEFAULT_FILTERED_DIR, DEFAULT_OUTPUT, DEFAULT_RAW_ZIP
    from .outputs import write_readme_summary


# Fixed run parameters. Edit these values directly for PyCharm runs.
# The raw launchers and old bridge override them with environment variables.
RAW_ZIP = os.environ.get("PFCI_RAW_ZIP", str(DEFAULT_RAW_ZIP)).strip()
FILTERED_DIR = Path(os.environ.get("PFCI_FILTERED_DIR", str(DEFAULT_FILTERED_DIR)))
OUTPUT = Path(os.environ.get("PFCI_RAW_ALIGNMENT_OUTPUT", str(DEFAULT_OUTPUT)))

if not RAW_ZIP:
    raise ValueError("Set RAW_ZIP near the top of this file, or set PFCI_RAW_ZIP before running.")

raw_zip = Path(RAW_ZIP)
filtered_dir = Path(FILTERED_DIR)
out = Path(OUTPUT)
audit_dir = out / "audit"
audit_dir.mkdir(parents=True, exist_ok=True)
(out / "logs").mkdir(parents=True, exist_ok=True)

with open(out / "logs" / "raw_alignment_audit_config.json", "w", encoding="utf-8") as fh:
    json.dump({"raw_zip": str(raw_zip), "filtered_dir": str(filtered_dir), "output": str(out)}, fh, indent=2)

rec_df, sensor_df = audit_raw_zip(raw_zip)
align_df = audit_alignment(filtered_dir, rec_df)

rec_df.to_csv(audit_dir / "raw_recording_audit.csv", index=False)
sensor_df.to_csv(audit_dir / "raw_sensor_csv_audit.csv", index=False)
align_df.to_csv(audit_dir / "raw_filtered_alignment_audit.csv", index=False)
write_readme_summary(out, raw_zip, rec_df, align_df)

print(f"raw recordings: {len(rec_df)}", flush=True)
print(f"sensor csv files: {len(sensor_df)}", flush=True)
print(f"filtered tasks aligned within raw EEG: {int(align_df['within_raw_recording'].sum())}/{len(align_df)}", flush=True)
