"""Raw EEG loading, referencing, filtering, and wPLI component helpers."""
from __future__ import annotations

import zipfile

import numpy as np
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

from .config import BANDS, EEG_CHANNELS, FS, ROI_IDX


def normalize_channel(name: str) -> str:
    return name.strip().upper()


def channel_map(channel_names: str) -> dict[str, int]:
    names = [normalize_channel(x) for x in str(channel_names).split(";") if x]
    return {name: i for i, name in enumerate(names)}


def read_raw_recording(zf: zipfile.ZipFile, rec: pd.Series) -> np.ndarray:
    n_ch = int(rec["n_channels"])
    payload = zf.read(str(rec["eeg_path"]))
    raw = np.frombuffer(payload, dtype="<i2")
    if raw.size % n_ch:
        raw = raw[: raw.size - (raw.size % n_ch)]
    return raw.reshape(-1, n_ch).astype(np.float32) * 0.5


def resample_to_500(x: np.ndarray) -> np.ndarray:
    return resample_poly(x, up=1, down=2, axis=0).astype(np.float32, copy=False)


def make_variants(raw: np.ndarray, chmap: dict[str, int]) -> dict[str, np.ndarray]:
    eeg_idx = [chmap[ch] for ch in EEG_CHANNELS]
    eeg_500 = resample_to_500(raw[:, eeg_idx])
    variants = {"raw_no_mastoid": eeg_500}
    variants["raw_average_ref"] = (eeg_500 - np.nanmean(eeg_500, axis=1, keepdims=True)).astype(np.float32, copy=False)

    tp_idx = [chmap[ch] for ch in ["TP9", "TP10"] if ch in chmap]
    if len(tp_idx) == 2:
        tp_500 = resample_to_500(raw[:, tp_idx]).mean(axis=1, keepdims=True)
        mastoid = eeg_500 - tp_500
        variants["raw_mastoid"] = mastoid.astype(np.float32, copy=False)
    else:
        mastoid = eeg_500
        variants["raw_mastoid"] = eeg_500

    nuisance_names = [name for name in ["IO", "EMG1", "EMG2", "EMG3", "EMG4"] if name in chmap]
    if nuisance_names:
        x = resample_to_500(raw[:, [chmap[name] for name in nuisance_names]]).astype(np.float64)
        x = x - np.nanmean(x, axis=0, keepdims=True)
        scale = np.nanstd(x, axis=0, ddof=1, keepdims=True)
        scale[~np.isfinite(scale) | (scale < 1e-9)] = 1.0
        x = x / scale
        x = np.column_stack([np.ones(len(x)), x])
        y = mastoid.astype(np.float64)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ beta
        variants["raw_io_emg_regressed"] = resid.astype(np.float32, copy=False)
    return variants


def roi_timeseries(eeg: np.ndarray) -> dict[str, np.ndarray]:
    return {roi: np.nanmean(eeg[:, idx], axis=1).astype(np.float32) for roi, idx in ROI_IDX.items()}


def band_roi_analytic(roi_ts: dict[str, np.ndarray], band: str) -> dict[str, np.ndarray]:
    lo, hi = BANDS[band]
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    out = {}
    for roi, ts in roi_ts.items():
        try:
            filtered = sosfiltfilt(sos, ts)
            out[roi] = hilbert(filtered)
        except ValueError:
            out[roi] = np.full(len(ts), np.nan + 1j * np.nan)
    return out


def wpli(zx: np.ndarray, zy: np.ndarray, start: int, end: int) -> float:
    start = max(0, int(start))
    end = min(len(zx), int(end))
    if end <= start + FS:
        return np.nan
    im = np.imag(zx[start:end] * np.conj(zy[start:end]))
    den = np.nanmean(np.abs(im))
    if not np.isfinite(den) or den <= 1e-12:
        return np.nan
    return float(np.abs(np.nanmean(im)) / den)


def compute_components(analytic: dict[str, dict[str, np.ndarray]], start: int, end: int) -> dict[str, float]:
    global_rois = ["frontal", "fronto_central", "central_motor", "parietal", "occipital"]
    low = analytic["low_beta"]
    alpha = analytic["alpha"]
    vals = [
        wpli(low[global_rois[i]], low[global_rois[j]], start, end)
        for i in range(len(global_rois))
        for j in range(i + 1, len(global_rois))
    ]
    return {
        "low_beta_global": float(np.nanmean(vals)),
        "low_beta_frontal_frontocentral": wpli(low["frontal"], low["fronto_central"], start, end),
        "low_beta_frontocentral_motor": wpli(low["fronto_central"], low["central_motor"], start, end),
        "alpha_frontal_frontocentral": wpli(alpha["frontal"], alpha["fronto_central"], start, end),
        "alpha_parieto_occipital": wpli(alpha["parietal"], alpha["occipital"], start, end),
    }
