"""Data containers for raw dataset alignment auditing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

@dataclass
class RawRec:
    recording_id: str
    subject_id: str
    raw_dir: str
    vhdr: str
    vmrk: str
    eeg: str
    n_channels: int
    sampling_interval_us: float
    fs_hz: float
    binary_format: str
    eeg_bytes: int
    eeg_samples: int
    duration_sec: float
    start_time: datetime | None
    n_markers: int
    n_sync_markers: int
    channel_names: list[str]
