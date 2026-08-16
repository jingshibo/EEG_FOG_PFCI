"""Feature extraction loop for raw EEG PFCI validation."""
from __future__ import annotations

from pathlib import Path
import zipfile

import pandas as pd

from .config import BANDS
from .raw_signal import band_roi_analytic, channel_map, compute_components, make_variants, read_raw_recording, roi_timeseries


def compute_features(raw_zip: Path, rec_df: pd.DataFrame, epochs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rec_df = rec_df.set_index("recording_id")
    with zipfile.ZipFile(raw_zip) as zf:
        for i, (recording_id, rec_epochs) in enumerate(epochs.groupby("recording_id"), 1):
            rec = rec_df.loc[str(recording_id)]
            print(f"[{i}/{len(rec_df)}] raw PFCI {recording_id}: reading EEG", flush=True)
            raw = read_raw_recording(zf, rec)
            chmap = channel_map(rec["channel_names"])
            variants = make_variants(raw, chmap)
            del raw
            for variant, eeg in variants.items():
                print(f"  variant {variant}: ROI wPLI", flush=True)
                roi_ts = roi_timeseries(eeg)
                analytic = {band: band_roi_analytic(roi_ts, band) for band in BANDS}
                for _, ep in rec_epochs.iterrows():
                    comps = compute_components(analytic, int(ep["raw_500_start"]), int(ep["raw_500_end"]))
                    rows.append(
                        {
                            "variant": variant,
                            "epoch_id": ep["epoch_id"],
                            "recording_id": ep["recording_id"],
                            "subject_id": ep["subject_id"],
                            "task_id": ep["task_id"],
                            "state": ep["state"],
                            "event_id": ep.get("event_id", ""),
                            "raw_500_start": int(ep["raw_500_start"]),
                            "raw_500_end": int(ep["raw_500_end"]),
                            "duration_sec": float(ep["duration_sec"]),
                            **comps,
                        }
                    )
                del eeg
    return pd.DataFrame(rows)
