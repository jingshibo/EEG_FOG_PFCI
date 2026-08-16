"""PFCI v2 scoring and artifact-residualization helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PFCI_COMPONENTS


def add_pfci_v2(df: pd.DataFrame, clip: float = 5.0) -> pd.DataFrame:
    """Add robust NW-normalized component z-scores and the final PFCI v2 score.

    It asks: How different is this epoch from that recording's normal walking
    baseline?

    Each recording is normalized against its own NW epochs. For each component,
    the NW median is used as the baseline center and scaled MAD is used as the
    preferred baseline spread estimate. SD is used only as a fallback when MAD
    is missing or nearly zero. If both MAD and SD are unusable, the function
    raises an error because the NW baseline cannot support meaningful z-scoring.

    Difference from the original pipeline add_pfci implementation: the original
    score used the NW mean and SD, did not clip component z-scores, did not save
    baseline parameters.
    Compute order: choose analysis epochs -> compute baseline from only chosen
    NW epochs (e.g., 10) -> compute PFCI.

    This v2 score uses median/MAD robust normalization, clips extreme z-scores,
    stores baseline parameters for audit.
    Compute order: compute baseline from all available NW epochs -> choose
    analysis epochs -> test PFCI_v2.
    """
    df = df.copy()

    # Pre-create one z-score column for each PFCI component.
    for component in PFCI_COMPONENTS:
        df[f"z_{component}"] = np.nan

    # Keep the per-recording/component baseline parameters for audit output.
    baseline_rows = []
    for rec, idx in df.groupby("recording_id").groups.items():
        rec_df = df.loc[idx]
        nw = rec_df[rec_df["state"] == "NW"] # Gets all rows for this recording, then selects only the NW rows.
        for component in PFCI_COMPONENTS:
            # Robust baseline: median center and scaled MAD spread from NW epochs.
            median = float(nw[component].median())
            mad = float((nw[component] - median).abs().median() * 1.4826)
            sd = float(nw[component].std(ddof=1))

            # Prefer MAD, but avoid divide-by-zero or non-finite scaling.
            scale_source = "MAD"
            scale = mad
            # If MAD is unusable, for example NaN, infinite, or almost zero, use SD instead.
            if not np.isfinite(scale) or scale < 1e-6:
                scale = sd
                scale_source = "SD_fallback"
            # If SD is also unusable, stop instead of inventing an arbitrary scale.
            if not np.isfinite(scale) or scale < 1e-6:
                raise ValueError(
                    "Cannot compute PFCI_v2 baseline scale: "
                    f"recording_id={rec}, component={component}, "
                    f"n_NW={len(nw)}, MAD_NW_scaled={mad}, SD_NW={sd}"
                )

            # Normalize all states in this recording to the same NW baseline.
            z = (df.loc[idx, component] - median) / scale
            df.loc[idx, f"z_{component}"] = z.clip(-clip, clip)
            baseline_rows.append(
                {
                    "recording_id": rec,
                    "component": component,
                    "median_NW": median,
                    "MAD_NW_scaled": mad,
                    "SD_NW": sd,
                    "scale_used": scale,
                    "scale_source": scale_source,
                    "clip": clip,
                    "n_NW": int(len(nw)),
                }
            )

    # The final PFCI v2 score is the mean of the clipped component z-scores.
    df["PFCI_v2"] = df[[f"z_{c}" for c in PFCI_COMPONENTS]].mean(axis=1)

    # Attach baseline parameters as DataFrame metadata for runner.py to save.
    df.attrs["baseline"] = pd.DataFrame(baseline_rows)
    return df


def residualize_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, rec_df in df.groupby("recording_id"):
        rec_df = rec_df.dropna(subset=["PFCI_v2", "emg_rms", "acc_rms"]).copy()
        if len(rec_df) < 4:
            continue
        x = np.column_stack(
            [
                np.ones(len(rec_df)),
                np.log1p(rec_df["emg_rms"].to_numpy(float)),
                np.log1p(rec_df["acc_rms"].to_numpy(float)),
            ]
        )
        y = rec_df["PFCI_v2"].to_numpy(float)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        rec_df["PFCI_v2_artifact_resid"] = y - x[:, 1:] @ beta[1:]
        rows.append(rec_df)
    return pd.concat(rows, ignore_index=True) if rows else df.iloc[0:0].copy()
