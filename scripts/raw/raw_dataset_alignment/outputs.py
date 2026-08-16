"""Output helpers for raw dataset alignment auditing."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

def write_readme_summary(out: Path, raw_zip: Path, rec_df: pd.DataFrame, align_df: pd.DataFrame) -> None:
    ok = int(align_df["within_raw_recording"].sum()) if not align_df.empty else 0
    text = f"""# Raw Dataset Alignment Audit

Raw zip: `{raw_zip}`

## Summary

- Raw BrainVision recordings: {len(rec_df)}
- Participants: {rec_df['subject_id'].nunique() if not rec_df.empty else 0}
- Filtered tasks checked: {len(align_df)}
- Tasks with absolute clock column: {int(align_df['has_absolute_clock_column'].sum()) if not align_df.empty else 0}
- Tasks falling within matching raw EEG recording: {ok}/{len(align_df)}

## Interpretation

The raw dataset contains continuous 1000 Hz BrainVision EEG/EMG/EOG recordings.
The public FoG labels are attached to the filtered 500 Hz task files. Therefore,
raw-level validation should map filtered task timestamps back to raw EEG samples
and reuse the public labels without changing event definitions.
"""
    (out / "README_raw_alignment_audit.md").write_text(text, encoding="utf-8")
