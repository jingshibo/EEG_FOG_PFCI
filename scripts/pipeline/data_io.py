"""Input discovery and filtered-task file loading."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from config import EEG_CHANNELS


def list_tasks(roots: Iterable[Path]) -> list[dict]:
    """Find task_*.txt files and infer subject/recording/task identifiers."""
    rows: list[dict] = []
    for root in roots:
        for path in sorted(root.rglob("task_*.txt")):
            parent = path.parent.name
            grand = path.parent.parent.name
            if grand == "008" and parent.upper().startswith("OFF_"):
                subject_id = "008"
                recording_id = f"008-{parent.split('_')[-1]}"
            else:
                subject_id = parent if re.match(r"^\d{3}$", parent) else grand
                recording_id = subject_id
            if not re.match(r"^\d{3}(-\d+)?$", recording_id):
                continue
            rows.append(
                {
                    "file_path": str(path),
                    "path": str(path),
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "task_id": path.stem,
                }
            )
    return sorted(rows, key=lambda r: (r["recording_id"], r["task_id"], r["file_path"]))
def detect_cols(path: Path) -> dict:
    """Detect whether a task file uses the observed 60- or 61-column format."""
    first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    n_cols = len(first_line.split(","))
    if n_cols == 61:
        return {
            "sample_col": 0,
            "eeg_cols": list(range(2, 27)),
            "emg_cols": list(range(27, 32)),
            "acc_cols": list(range(32, 60)),
            "label_col": 60,
            "n_columns": n_cols,
            "format_detected": "61-column",
        }
    if n_cols == 60:
        return {
            "sample_col": 0,
            "eeg_cols": list(range(1, 26)),
            "emg_cols": list(range(26, 31)),
            "acc_cols": list(range(31, 59)),
            "label_col": 59,
            "n_columns": n_cols,
            "format_detected": "60-column",
        }
    raise ValueError(f"Unexpected {n_cols} columns in {path}")
def load_task(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load one filtered task file as sample. Only EEG channels and FoG label, no peripheral."""
    spec = detect_cols(path)
    usecols = [spec["sample_col"], *spec["eeg_cols"], spec["label_col"]]
    names = ["sample", *EEG_CHANNELS, "label"] # Assigns readable names to the selected columns.
    raw = pd.read_csv(path, header=None, usecols=usecols, names=names, low_memory=False)
    df = raw.apply(pd.to_numeric, errors="coerce")
    spec["missing_values"] = int(df.isna().sum().sum())
    df = df.dropna(subset=["sample", "label"]).reset_index(drop=True)
    df["label"] = df["label"].round().astype(int)
    eeg = df[EEG_CHANNELS].interpolate(limit_direction="both").fillna(0.0)
    df.loc[:, EEG_CHANNELS] = eeg
    return df, spec
def emg_cols_for_recording(recording_id: str, n_columns: int) -> list[int]:
    """Return true EMG columns from the README's subject-specific order table.

    README columns 27-31 mix EMG with ECG, IO, or blank channels. In the observed
    61-column files, the extra absolute-time string is inserted at Python index 1,
    so README column numbers map directly to Python indices. In the documented
    60-column layout, README column numbers map to zero-based indices.
    """
    offset = 0 if n_columns == 61 else -1
    if str(recording_id) == "009": # some recordings have slightly different EMG channel layouts
        readme_columns = [27, 28, 30]  # L-TA, R-TA, R-GS; col 31 is ECG
    else:
        readme_columns = [27, 28, 31]  # TA/TA/GS or TA/GS/TA depending on subject
    return [col + offset for col in readme_columns]
def acc_gyro_cols(n_columns: int) -> list[int]:
    """Return ACC/Gyro columns, excluding each block's NC/SC seventh column."""
    start = 32 if n_columns == 61 else 31
    cols: list[int] = []
    for block in range(4):
        block_start = start + 7 * block
        cols.extend(range(block_start, block_start + 6))
    return cols
def load_peripheral(path: Path, recording_id: str | None = None) -> pd.DataFrame | None:
    """Load EMG and accelerometer/gyroscope channels for artifact summaries."""
    spec = detect_cols(path)
    emg_cols = emg_cols_for_recording(recording_id or "", spec["n_columns"])
    acc_cols = acc_gyro_cols(spec["n_columns"])
    usecols = [*emg_cols, *acc_cols]
    if not usecols:
        return None
    names = [f"emg{i + 1}" for i in range(len(emg_cols))] + [f"accgyro{i + 1}" for i in range(len(acc_cols))]
    raw = pd.read_csv(path, header=None, usecols=usecols, names=names, low_memory=False)
    return raw.apply(pd.to_numeric, errors="coerce").interpolate(limit_direction="both")
