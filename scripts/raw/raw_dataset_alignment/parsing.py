"""Parsing helpers for BrainVision files and filtered task timestamps."""
from __future__ import annotations

import csv
import io
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

def rec_from_raw_path(path: str) -> tuple[str, str, str]:
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != "Raw":
        raise ValueError(path)
    subject_id = parts[1]
    if subject_id == "008" and len(parts) >= 4 and parts[2] in {"1", "2"}:
        recording_id = f"008-{parts[2]}"
        raw_dir = "/".join(parts[:3]) + "/"
    else:
        recording_id = subject_id
        raw_dir = "/".join(parts[:2]) + "/"
    return subject_id, recording_id, raw_dir


def parse_vhdr(text: str) -> tuple[int, float, str, list[str]]:
    n_channels = None
    sampling_interval = None
    binary_format = ""
    channels: list[tuple[int, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("NumberOfChannels="):
            n_channels = int(line.split("=", 1)[1])
        elif line.startswith("SamplingInterval="):
            sampling_interval = float(line.split("=", 1)[1])
        elif line.startswith("BinaryFormat="):
            binary_format = line.split("=", 1)[1]
        else:
            m = re.match(r"Ch(\d+)=(.*?)(?:,|$)", line)
            if m:
                channels.append((int(m.group(1)), m.group(2).strip()))
    if n_channels is None or sampling_interval is None:
        raise ValueError("Missing BrainVision channel or sampling metadata")
    channels = sorted(channels)
    return n_channels, sampling_interval, binary_format, [name for _, name in channels]


def parse_brainvision_time(value: str) -> datetime | None:
    value = value.strip()
    if not re.match(r"^\d{14,20}$", value):
        return None
    core = value[:14]
    frac = value[14:20].ljust(6, "0")
    return datetime.strptime(core + frac, "%Y%m%d%H%M%S%f")


def parse_vmrk(text: str) -> tuple[datetime | None, int, int]:
    start = None
    n_markers = 0
    n_sync = 0
    for line in text.splitlines():
        if not line.startswith("Mk"):
            continue
        n_markers += 1
        if "SyncStatus" in line:
            n_sync += 1
        fields = line.split("=", 1)[1].split(",")
        if fields and fields[0] == "New Segment" and len(fields) >= 6:
            start = parse_brainvision_time(fields[5])
    return start, n_markers, n_sync


def parse_csv_time(value: str) -> datetime | None:
    value = value.strip().strip(",")
    m = re.match(r"^(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{1,6})$", value)
    if not m:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), int(frac.ljust(6, "0")))


def parse_task_clock(value: str, raw_start: datetime) -> datetime | None:
    value = str(value).strip()
    m = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?$", value)
    if not m:
        return None
    h, mi, s, frac = m.groups()
    dt = raw_start.replace(
        hour=int(h),
        minute=int(mi),
        second=int(s),
        microsecond=int((frac or "0").ljust(6, "0")),
    )
    while dt < raw_start - timedelta(minutes=5):
        dt += timedelta(days=1)
    return dt


def first_last_zip_lines(zf: zipfile.ZipFile, name: str) -> tuple[str, str, int]:
    first = ""
    last = ""
    n = 0
    with zf.open(name) as fh:
        for raw in fh:
            line = raw.decode("utf-8", errors="replace").strip()
            if not first:
                first = line
            last = line
            n += 1
    return first, last, n


def first_last_file_lines(path: Path) -> tuple[str, str, int]:
    first = ""
    last = ""
    n = 0
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not first:
                first = line
            last = line
            n += 1
    return first, last, n


def discover_filtered_tasks(root: Path) -> list[dict]:
    rows = []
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
                "subject_id": subject_id,
                "recording_id": recording_id,
                "task_id": path.stem,
                "file_path": str(path),
            }
        )
    return rows


def split_csv_line(line: str) -> list[str]:
    return next(csv.reader(io.StringIO(line)))
