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
    score used the NW mean and SD, did not clip component z-scores, and did not
    save baseline parameters. This v2 score uses median/MAD robust
    normalization, clips extreme z-scores, and stores baseline parameters for
    audit.

    This function normalizes the rows it is given. The runner controls the
    workflow: for the primary and cap-sensitivity analyses, epochs are capped
    first and then passed here so the NW baseline comes from the same selected
    epochs used in the statistical comparison.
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


def pfci_score_v2(df: pd.DataFrame, clip: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute PFCI v2 and return a clean scored table plus its baseline audit table."""
    scored = add_pfci_v2(df, clip)
    baseline = scored.attrs["baseline"]
    scored.attrs = {}
    return scored, baseline


def residualize_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Conceptually, this function asks: If PFCI_v2 partly increases because EMG or movement artifacts increase,
    what does PFCI_v2 look like after removing that artifact-related part?
    The residual value is approximately:
    PFCI_v2_artifact_resid = PFCI_v2 - predicted artifact effect = PFCI_v2 - beta_emg * log(1 + emg_rms) - beta_acc * log(1 + acc_rms)
    '''
    rows = []
    for _, rec_df in df.groupby("recording_id"): # Group the DataFrame by recording_id, processes each recording independently.
        rec_df = rec_df.dropna(subset=["PFCI_v2", "emg_rms", "acc_rms"]).copy() # Drop rows with any of these three values missing
        if len(rec_df) < 4: # If a recording has fewer than 4 usable epochs, it skips that recording.
            continue
        # To build a linear regression design matrix: PFCI_v2 ~ intercept + log(1 + emg_rms) + log(1 + acc_rms)
        x = np.column_stack(
            [
                np.ones(len(rec_df)),
                np.log1p(rec_df["emg_rms"].to_numpy(float)),
                np.log1p(rec_df["acc_rms"].to_numpy(float)),
            ]
        )
        y = rec_df["PFCI_v2"].to_numpy(float)
        # This fits a simple linear regression predicting PFCI_v2 from EMG and ACC.
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        # It subtracts the estimated EMG/ACC contribution from PFCI_v2, but does not subtract the intercept.
        rec_df["PFCI_v2_artifact_resid"] = y - x[:, 1:] @ beta[1:]
        # Because the intercept is kept, the corrected value remains on roughly the original PFCI scale instead of being centered around zero.
        rows.append(rec_df)
    return pd.concat(rows, ignore_index=True) if rows else df.iloc[0:0].copy()
