"""EEG feature recomputation helpers for additional validations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

from .config import DS, EEG_CHANNELS, FS_FEAT, GLOBAL_ROIS, PFCI_COMPONENTS, ROI_IDX, core

def band_analytic(eeg: np.ndarray, bands: dict[str, tuple[float, float]], leaveout: str | None = None):
    eeg_ds = eeg[::DS, :]
    out = {}
    for band, (lo, hi) in bands.items():
        sos = butter(4, [lo, hi], btype="bandpass", fs=FS_FEAT, output="sos")
        try:
            filtered = sosfiltfilt(sos, eeg_ds, axis=0)
        except ValueError:
            filtered = np.zeros_like(eeg_ds)
        roi_an = {}
        for roi, idx in ROI_IDX.items():
            use_idx = list(idx)
            if leaveout is not None and leaveout in EEG_CHANNELS:
                leave_idx = EEG_CHANNELS.index(leaveout)
                use_idx = [i for i in use_idx if i != leave_idx]
            if not use_idx:
                roi_an[roi] = np.full(filtered.shape[0], np.nan + 0j)
            else:
                roi_an[roi] = hilbert(np.nanmean(filtered[:, use_idx], axis=1))
        out[band] = roi_an
    return out


def band_analytic_from_filtered(filtered_by_band: dict[str, np.ndarray], leaveout: str | None = None):
    out = {}
    leave_idx = EEG_CHANNELS.index(leaveout) if leaveout in EEG_CHANNELS else None
    for band, filtered in filtered_by_band.items():
        roi_an = {}
        for roi, idx in ROI_IDX.items():
            use_idx = list(idx)
            if leave_idx is not None:
                use_idx = [i for i in use_idx if i != leave_idx]
            if not use_idx:
                roi_an[roi] = np.full(filtered.shape[0], np.nan + 0j)
            else:
                roi_an[roi] = hilbert(np.nanmean(filtered[:, use_idx], axis=1))
        out[band] = roi_an
    return out


def wpli(zx: np.ndarray, zy: np.ndarray) -> float:
    if np.any(~np.isfinite(zx)) or np.any(~np.isfinite(zy)):
        return np.nan
    im = np.imag(zx * np.conj(zy))
    den = np.mean(np.abs(im))
    if not np.isfinite(den) or den <= 1e-12:
        return np.nan
    return float(np.abs(np.mean(im)) / den)


def components_from_roi_an(roi_an: dict[str, dict[str, np.ndarray]], low_band: str = "low_beta") -> dict[str, float]:
    vals = [
        wpli(roi_an[low_band][GLOBAL_ROIS[i]], roi_an[low_band][GLOBAL_ROIS[j]])
        for i in range(len(GLOBAL_ROIS))
        for j in range(i + 1, len(GLOBAL_ROIS))
    ]
    return {
        "low_beta_global": float(np.nanmean(vals)),
        "low_beta_frontal_frontocentral": wpli(roi_an[low_band]["frontal"], roi_an[low_band]["fronto_central"]),
        "low_beta_frontocentral_motor": wpli(roi_an[low_band]["fronto_central"], roi_an[low_band]["central_motor"]),
        "alpha_frontal_frontocentral": wpli(roi_an["alpha"]["frontal"], roi_an["alpha"]["fronto_central"]),
        "alpha_parieto_occipital": wpli(roi_an["alpha"]["parietal"], roi_an["alpha"]["occipital"]),
    }


def control_components_from_roi_an(roi_an: dict[str, dict[str, np.ndarray]]) -> dict[str, float]:
    theta_vals = [
        wpli(roi_an["theta"][GLOBAL_ROIS[i]], roi_an["theta"][GLOBAL_ROIS[j]])
        for i in range(len(GLOBAL_ROIS))
        for j in range(i + 1, len(GLOBAL_ROIS))
    ]
    return {
        "theta_global": float(np.nanmean(theta_vals)),
        "theta_frontal_frontocentral": wpli(roi_an["theta"]["frontal"], roi_an["theta"]["fronto_central"]),
        "theta_frontocentral_motor": wpli(roi_an["theta"]["fronto_central"], roi_an["theta"]["central_motor"]),
        "alpha_frontocentral_motor_control": wpli(roi_an["alpha"]["fronto_central"], roi_an["alpha"]["central_motor"]),
        "low_beta_parieto_occipital_control": wpli(roi_an["low_beta"]["parietal"], roi_an["low_beta"]["occipital"]),
    }


def compute_rows_from_epochs(epoch_rows: pd.DataFrame, bands: dict[str, tuple[float, float]], low_band: str = "low_beta", leaveout: str | None = None) -> pd.DataFrame:
    rows = []
    for path, group in epoch_rows.groupby("path"):
        df, _ = core.load_task(Path(path))
        eeg = df[EEG_CHANNELS].to_numpy(float)
        for _, er in group.iterrows():
            seg = eeg[int(er["start"]) : int(er["end"]), :]
            roi_an = band_analytic(seg, bands, leaveout=leaveout)
            base = {k: er[k] for k in er.index if k not in PFCI_COMPONENTS}
            base.update(components_from_roi_an(roi_an, low_band=low_band))
            if "theta" in bands:
                base.update(control_components_from_roi_an(roi_an))
            rows.append(base)
    return pd.DataFrame(rows)
