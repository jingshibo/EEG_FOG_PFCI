"""Raw BrainVision and filtered-task alignment audit logic."""
from __future__ import annotations

import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .config import EEG_NAMES
from .parsing import (
    discover_filtered_tasks,
    first_last_file_lines,
    first_last_zip_lines,
    parse_csv_time,
    parse_task_clock,
    parse_vhdr,
    parse_vmrk,
    rec_from_raw_path,
    split_csv_line,
)

def audit_raw_zip(zip_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rec_parts: dict[str, dict[str, str]] = {}
    sensor_rows = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for name in names:
            if not name.startswith("Raw/") or name.endswith("/"):
                continue
            subject_id, recording_id, raw_dir = rec_from_raw_path(name)
            rec = rec_parts.setdefault(recording_id, {"subject_id": subject_id, "raw_dir": raw_dir})
            lower = name.lower()
            if lower.endswith(".vhdr"):
                rec["vhdr"] = name
            elif lower.endswith(".vmrk"):
                rec["vmrk"] = name
            elif lower.endswith(".eeg"):
                rec["eeg"] = name
            elif lower.endswith(".csv"):
                first, last, n_rows = first_last_zip_lines(zf, name)
                first_cols = split_csv_line(first) if first else []
                last_cols = split_csv_line(last) if last else []
                t0 = parse_csv_time(first_cols[0]) if first_cols else None
                t1 = parse_csv_time(last_cols[0]) if last_cols else None
                sensor_rows.append(
                    {
                        "recording_id": recording_id,
                        "subject_id": subject_id,
                        "sensor_file": name,
                        "sensor_location": Path(name).stem,
                        "n_rows": n_rows,
                        "start_time": t0.isoformat(sep=" ") if t0 else "",
                        "end_time": t1.isoformat(sep=" ") if t1 else "",
                        "duration_sec": (t1 - t0).total_seconds() if t0 and t1 else float("nan"),
                        "n_columns_first_row": len(first_cols),
                    }
                )

        rec_rows = []
        for recording_id, rec in sorted(rec_parts.items()):
            vhdr = rec.get("vhdr", "")
            vmrk = rec.get("vmrk", "")
            eeg = rec.get("eeg", "")
            vhdr_text = zf.read(vhdr).decode("utf-8", errors="replace")
            vmrk_text = zf.read(vmrk).decode("utf-8", errors="replace")
            n_ch, sampling_interval, binary_format, channels = parse_vhdr(vhdr_text)
            start, n_markers, n_sync = parse_vmrk(vmrk_text)
            eeg_bytes = zf.getinfo(eeg).file_size
            bytes_per_sample = 2 if binary_format.upper() == "INT_16" else float("nan")
            eeg_samples = int(eeg_bytes / (n_ch * bytes_per_sample)) if bytes_per_sample == 2 else 0
            fs = 1_000_000.0 / sampling_interval
            rec_rows.append(
                {
                    "recording_id": recording_id,
                    "subject_id": rec["subject_id"],
                    "raw_dir": rec["raw_dir"],
                    "vhdr_path": vhdr,
                    "vmrk_path": vmrk,
                    "eeg_path": eeg,
                    "n_channels": n_ch,
                    "sampling_interval_us": sampling_interval,
                    "fs_hz": fs,
                    "binary_format": binary_format,
                    "eeg_bytes": eeg_bytes,
                    "eeg_samples": eeg_samples,
                    "duration_sec": eeg_samples / fs,
                    "start_time": start.isoformat(sep=" ") if start else "",
                    "n_markers": n_markers,
                    "n_sync_markers": n_sync,
                    "channel_names": ";".join(channels),
                    "n_eeg_channels_expected": sum(1 for ch in channels if ch.upper() in EEG_NAMES),
                    "has_tp9_tp10": {"TP9", "TP10"}.issubset({ch.upper() for ch in channels}),
                    "has_io": "IO" in {ch.upper() for ch in channels},
                }
            )
    return pd.DataFrame(rec_rows), pd.DataFrame(sensor_rows)


def audit_alignment(filtered_dir: Path, rec_df: pd.DataFrame) -> pd.DataFrame:
    raw_by_rec = rec_df.set_index("recording_id").to_dict(orient="index")
    rows = []
    for task in discover_filtered_tasks(filtered_dir):
        path = Path(task["file_path"])
        first, last, n_rows = first_last_file_lines(path)
        first_cols = split_csv_line(first)
        last_cols = split_csv_line(last)
        n_cols = len(first_cols)
        has_clock = n_cols == 61
        raw = raw_by_rec.get(task["recording_id"])
        raw_start = datetime.fromisoformat(raw["start_time"]) if raw and raw.get("start_time") else None
        task_start = parse_task_clock(first_cols[1], raw_start) if has_clock and raw_start else None
        task_end = parse_task_clock(last_cols[1], raw_start) if has_clock and raw_start else None
        if task_start and task_end and task_end < task_start:
            task_end += timedelta(days=1)
        raw_start_sample = round((task_start - raw_start).total_seconds() * raw["fs_hz"]) if task_start and raw_start else None
        raw_end_sample = round((task_end - raw_start).total_seconds() * raw["fs_hz"]) if task_end and raw_start else None
        within = (
            raw_start_sample is not None
            and raw_end_sample is not None
            and raw_start_sample >= 0
            and raw_end_sample < int(raw["eeg_samples"])
        )
        expected_raw_span = (n_rows - 1) * 2 if has_clock else None
        observed_raw_span = raw_end_sample - raw_start_sample if raw_start_sample is not None and raw_end_sample is not None else None
        rows.append(
            {
                **task,
                "n_rows": n_rows,
                "n_columns": n_cols,
                "has_absolute_clock_column": has_clock,
                "task_start_clock": first_cols[1] if has_clock else "",
                "task_end_clock": last_cols[1] if has_clock else "",
                "task_start_abs": task_start.isoformat(sep=" ") if task_start else "",
                "task_end_abs": task_end.isoformat(sep=" ") if task_end else "",
                "raw_recording_start": raw_start.isoformat(sep=" ") if raw_start else "",
                "raw_start_sample_est": raw_start_sample,
                "raw_end_sample_est": raw_end_sample,
                "expected_raw_span_samples_from_500hz": expected_raw_span,
                "observed_raw_span_samples": observed_raw_span,
                "span_error_samples": observed_raw_span - expected_raw_span if observed_raw_span is not None and expected_raw_span is not None else float("nan"),
                "within_raw_recording": bool(within),
            }
        )
    return pd.DataFrame(rows)
