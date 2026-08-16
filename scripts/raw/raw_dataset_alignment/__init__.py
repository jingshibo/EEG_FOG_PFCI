"""Reusable raw dataset alignment audit helpers."""
from __future__ import annotations

from .config import DEFAULT_FILTERED_DIR, DEFAULT_OUTPUT, DEFAULT_RAW_ZIP, EEG_NAMES
from .models import RawRec
from .parsing import (
    discover_filtered_tasks,
    first_last_file_lines,
    first_last_zip_lines,
    parse_brainvision_time,
    parse_csv_time,
    parse_task_clock,
    parse_vhdr,
    parse_vmrk,
    rec_from_raw_path,
    split_csv_line,
)
from .audit import audit_alignment, audit_raw_zip
from .outputs import write_readme_summary
