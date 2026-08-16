"""EEG connectivity, power, and artifact feature extraction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, welch, resample_poly

from config import BANDS, CONNECTIVITY_BANDS, DECODING_BANDS, DS, EEG_CHANNELS, FS_FEAT, POWER_MARKERS, ROI_IDX
from data_io import load_peripheral


def band_analytic(eeg: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Band-pass EEG and return Hilbert analytic signals by channel and ROI."""
    eeg_ds = resample_poly(eeg, up=1, down=DS, axis=0)
    channel_analytic: dict[str, np.ndarray] = {}
    roi_analytic: dict[str, dict[str, np.ndarray]] = {}
    for band in CONNECTIVITY_BANDS:
        lo, hi = BANDS[band]
        sos = butter(4, [lo, hi], btype="bandpass", fs=FS_FEAT, output="sos")
        try:
            filtered = sosfiltfilt(sos, eeg_ds, axis=0)
        except ValueError:
            filtered = np.zeros_like(eeg_ds)
        channel_analytic[band] = hilbert(filtered, axis=0) # analytic signal for each channel
        roi_analytic[band] = {}
        for roi, idx in ROI_IDX.items():
            roi_ts = np.nanmean(filtered[:, idx], axis=1) # average across channels in the ROI
            roi_analytic[band][roi] = hilbert(roi_ts) # analytic signal for each ROI (averaged channels)
    return channel_analytic, roi_analytic

def wpli_z(zx: np.ndarray, zy: np.ndarray, start: int, end: int) -> float:
    """Compute weighted phase-lag index for one analytic-signal pair."""
    im = np.imag(zx[start:end] * np.conj(zy[start:end]))
    den = np.mean(np.abs(im))
    if not np.isfinite(den) or den <= 1e-12:
        return np.nan
    return float(np.abs(np.mean(im)) / den)

def comps_from_analytic(
    ch_an: dict[str, np.ndarray],
    roi_an: dict[str, dict[str, np.ndarray]],
    start: int,
    end: int,
    mode: str = "channel_average",
) -> dict[str, float]:
    """Compute the five PFCI connectivity components from analytic signals."""
    comps: dict[str, float] = {}
    global_rois = ["frontal", "fronto_central", "central_motor", "parietal", "occipital"]

    if mode == "channel_average":
        # Primary analysis: compute PFCI between ROIs using average channel values.
        global_vals = [
            wpli_z(roi_an["low_beta"][global_rois[i]], roi_an["low_beta"][global_rois[j]], start, end)
            for i in range(len(global_rois))
            for j in range(i + 1, len(global_rois))
        ]
        comps["low_beta_global"] = float(np.nanmean(global_vals))
        comps["low_beta_frontal_frontocentral"] = wpli_z(
            roi_an["low_beta"]["frontal"], roi_an["low_beta"]["fronto_central"], start, end
        )
        comps["low_beta_frontocentral_motor"] = wpli_z(
            roi_an["low_beta"]["fronto_central"], roi_an["low_beta"]["central_motor"], start, end
        )
        comps["alpha_frontal_frontocentral"] = wpli_z(
            roi_an["alpha"]["frontal"], roi_an["alpha"]["fronto_central"], start, end
        )
        comps["alpha_parieto_occipital"] = wpli_z(
            roi_an["alpha"]["parietal"], roi_an["alpha"]["occipital"], start, end
        )

    # Alternative analysis: Compute wPLI for every channel pair of two ROIs and then average.
    else:
        def mean_pair(band: str, roi_a: str, roi_b: str) -> float:
            """Average channel-pair wPLI across two ROIs for validation analyses."""
            vals = []
            for ia in ROI_IDX[roi_a]:
                for ib in ROI_IDX[roi_b]:
                    if ia != ib: # some channels may appear in both ROIs
                        vals.append(wpli_z(ch_an[band][:, ia], ch_an[band][:, ib], start, end))
            return float(np.nanmean(vals))

        vals = []
        for ia in range(len(EEG_CHANNELS)):
            for ib in range(ia + 1, len(EEG_CHANNELS)):
                vals.append(wpli_z(ch_an["low_beta"][:, ia], ch_an["low_beta"][:, ib], start, end))
        comps["low_beta_global"] = float(np.nanmean(vals))
        comps["low_beta_frontal_frontocentral"] = mean_pair("low_beta", "frontal", "fronto_central")
        comps["low_beta_frontocentral_motor"] = mean_pair("low_beta", "fronto_central", "central_motor")
        comps["alpha_frontal_frontocentral"] = mean_pair("alpha", "frontal", "fronto_central")
        comps["alpha_parieto_occipital"] = mean_pair("alpha", "parietal", "occipital")

    return comps

def power_features(eeg: np.ndarray) -> dict[str, float]:
    """Compute relative spectral power markers and channel power features."""
    eeg_ds = resample_poly(eeg, up=1, down=DS, axis=0)
    nperseg = min(len(eeg_ds), FS_FEAT) # Sets the window length (up to 1s of data) for Welch power spectral density estimation.
    freqs, psd = welch(eeg_ds, fs=FS_FEAT, nperseg=nperseg, noverlap=nperseg // 2, axis=0)
    total_mask = (freqs >= 1) & (freqs <= 30) # Selects the total frequency range used for normalization
    total = np.trapz(psd[total_mask, :], freqs[total_mask], axis=0) + 1e-12 # Computes total power from 1-30 Hz for each channel
    out: dict[str, float] = {}

    band_power: dict[str, np.ndarray] = {}
    for band, (lo, hi) in BANDS.items(): # Compute power spectrum for each band (all channels) and normalize by total power.
        mask = (freqs >= lo) & (freqs <= hi)
        band_power[band] = np.trapz(psd[mask, :], freqs[mask], axis=0) / total

    for marker in POWER_MARKERS: # Computes ROI-level power markers by averaging the power across the related channels.
        vals = band_power[marker["band"]][ROI_IDX[marker["roi"]]]
        out[marker["marker"]] = float(np.nanmean(vals))

    for band in DECODING_BANDS: # Adds channel-level power features for decoding.
        for ch, val in zip(EEG_CHANNELS, band_power[band]):
            out[f"bandpower_{ch}_{band}"] = float(val)
    return out

def fill_artifact_metrics(features: pd.DataFrame) -> pd.DataFrame:
    """Add epoch-level EMG and ACC/Gyro RMS summaries for artifact checks.
    These columns are later used for artifact-control analyses.
    For example checking whether the PFCI effect remains after excluding high-EMG or high-motion epochs."""
    """
    Simple summary:
    For each epoch:
    1. Load EMG and motion channels from the same task file.
    2. Cut the same sample range as the EEG epoch.
    3. Compute RMS magnitude of all EMG channels.
    4. Compute RMS magnitude of all ACC/Gyro channels.
    5. Store those values in the feature table.
    """
    features = features.copy()
    features["emg_rms"] = np.nan # emg_rms = EMG root-mean-square amplitude
    features["acc_rms"] = np.nan # acc_rms = ACC/Gyro root-mean-square amplitude
    if features.empty:
        return features
    for i, (path, idx) in enumerate(features.groupby("path").groups.items(), 1): # Groups the feature rows by task file path.
        print(f"  artifact metrics {i}/{features['path'].nunique()} {Path(path).name}", flush=True)
        recording_id = str(features.loc[list(idx), "recording_id"].iloc[0])
        per = load_peripheral(Path(path), recording_id) # Loads peripheral channels from the same task file.
        if per is None:
            continue
        emg_cols = [c for c in per.columns if c.startswith("emg")]
        acc_cols = [c for c in per.columns if c.startswith("accgyro")]
        for row_idx in idx: # idx = row indices in features that came from the same task file.
            start = int(features.at[row_idx, "start"])
            end = int(features.at[row_idx, "end"])
            if emg_cols: # The rms computation uses all EMG channels and all time samples inside that epoch.
                x = per.iloc[start:end][emg_cols].to_numpy(float)
                features.at[row_idx, "emg_rms"] = float(np.sqrt(np.nanmean(x * x)))
            if acc_cols: # The rms computation uses all acc channels and all time samples inside that epoch.
                x = per.iloc[start:end][acc_cols].to_numpy(float)
                features.at[row_idx, "acc_rms"] = float(np.sqrt(np.nanmean(x * x)))
    return features
