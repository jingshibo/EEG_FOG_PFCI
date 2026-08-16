"""FoG event extraction and epoch construction."""
from __future__ import annotations

import numpy as np

from config import FS, WINDOW_DEFS
from utils import stable_seed


def extract_events(labels: np.ndarray) -> list[tuple[int, int]]:
    """Convert a binary FoG label vector into onset/offset sample pairs."""
    lab = labels.astype(int)
    d = np.diff(np.r_[0, lab, 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def valid_pre(labels: np.ndarray, onset: int, seconds: float = 2.0) -> bool:
    """Check that the immediate pre-onset window is label-free."""
    width = int(round(seconds * FS))
    return onset >= width and np.all(labels[onset - width : onset] == 0)
def valid_pre_full(labels: np.ndarray, onset: int) -> bool:
    """Check that the full five-second pre-onset window is label-free."""
    width = 5 * FS
    return onset >= width and np.all(labels[onset - width : onset] == 0)
def valid_post(labels: np.ndarray, offset: int) -> bool:
    """Check that the post-offset window is label-free."""
    width = 3 * FS
    return offset + width <= len(labels) and np.all(labels[offset : offset + width] == 0)
def add_epoch(
    rows: list[dict],
    task: dict,
    state: str,
    event_id: str,
    event_num: int | None,
    start: int,
    end: int,
) -> None:
    """Append one epoch row using the common epoch metadata schema."""
    epoch_event = f"_E{event_num:03d}" if event_num is not None else ""
    epoch_id = f"{task['recording_id']}_{task['task_id']}_{state}{epoch_event}"
    if event_num is None:
        epoch_id = event_id
    rows.append(
        {
            "epoch_id": epoch_id,
            "recording_id": task["recording_id"],
            "subject_id": task["subject_id"],
            "task_id": task["task_id"],
            "state": state,
            "event_id": event_id if event_num is not None else "",
            "start_sample": int(start),
            "end_sample": int(end),
            "start": int(start),
            "end": int(end),
            "duration_sec": float((end - start) / FS),
            "valid": True,
            "file_path": task["file_path"],
            "path": task["file_path"],
        }
    )
def make_epochs(task: dict, labels: np.ndarray, max_nw: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Create FoG event rows and event-aligned/NW analysis epochs for a task."""
    """
    1. Find FoG events.
    2. Save event metadata.
    3. Create pre-FoG, FoG, and post-FoG windows around each event.
    4. Reject invalid/contaminated windows.
    5. Create non-FoG baseline NW windows far away from events.
    6. Limit NW windows to max_nw per task.
    7. Return event table rows and epoch table rows.
    """
    n = len(labels)
    events = extract_events(labels)
    event_rows: list[dict] = []
    epoch_rows: list[dict] = []
    unsafe = labels.astype(bool).copy()
    margin = 10 * FS

    # First create event-centered epochs around each labeled FoG episode.
    for event_num, (onset, offset) in enumerate(events, 1):
        unsafe[max(0, onset - margin) : min(n, offset + margin)] = True
        event_id = f"{task['recording_id']}_{task['task_id']}_E{event_num:03d}"
        event_rows.append(
            {
                "recording_id": task["recording_id"],
                "subject_id": task["subject_id"],
                "task_id": task["task_id"],
                "event_id": event_id,
                "onset_sample": int(onset),
                "offset_sample": int(offset),
                "onset_time_sec": float(onset / FS),
                "offset_time_sec": float(offset / FS),
                "duration_sec": float((offset - onset) / FS),
                "valid_for_pre_fog": bool(valid_pre_full(labels, onset)),
                "valid_for_post_fog": bool(valid_post(labels, offset)),
            }
        )

        for state, t0, t1, kind in WINDOW_DEFS:
            if kind == "post":
                start = int(round(offset + t0 * FS))
                end = int(round(offset + t1 * FS))
            else:
                start = int(round(onset + t0 * FS))
                end = int(round(onset + t1 * FS))
            if start < 0 or end > n or end <= start or end - start < FS:
                continue
            segment = labels[start:end]
            # Reject invalid/contaminated windows
            if kind == "pre" and np.any(segment != 0): # 0: FoG, 1: non-FoG
                continue
            if kind == "fog" and np.mean(segment == 1) < 0.8:
                continue
            if kind == "post" and np.any(segment != 0):
                continue
            # Add valid windows
            add_epoch(epoch_rows, task, state, event_id, event_num, start, end)

    # Then create normal-walking/non-FoG baseline epochs away from every event.
    epoch_len = 3 * FS
    candidates: list[tuple[int, int]] = []
    for start in range(0, n - epoch_len + 1, epoch_len):
        end = start + epoch_len
        # Reject invalid/contaminated windows
        if np.all(labels[start:end] == 0) and not np.any(unsafe[start:end]):
            candidates.append((start, end))
    if max_nw and len(candidates) > max_nw:
        rng = np.random.default_rng(stable_seed(seed, task["file_path"], "NW"))
        keep = sorted(rng.choice(len(candidates), size=max_nw, replace=False))
        candidates = [candidates[i] for i in keep]
    for i, (start, end) in enumerate(candidates, 1):
        nw_epoch_id = f"{task['recording_id']}_{task['task_id']}_NW_{i:03d}"
        add_epoch(epoch_rows, task, "NW", nw_epoch_id, None, start, end)

    return event_rows, epoch_rows
