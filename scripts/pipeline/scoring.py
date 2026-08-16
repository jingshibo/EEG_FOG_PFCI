"""PFCI scoring and deterministic epoch balancing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import PFCI_COMPONENTS


def capdf(df: pd.DataFrame, states: list[str], cap: int | None, seed: int) -> pd.DataFrame:
    """
    Return a deterministic balanced subset by recording and state.

    The cap sensitivity analysis should not depend on interpreter hash seeds or
    one favorable random draw. For each recording/state, epochs are sorted by
    task and time; if more than ``cap`` are available, the centered contiguous
    block is retained. ``seed`` is kept in the signature for backward-compatible
    calls and logged run configs.
    """

    parts = []
    for rec, rec_df in df[df["state"].isin(states)].groupby("recording_id"): # group tasks by recording while keeping only rows in states
        for state, state_df in rec_df.groupby("state"): # for each recording, group by state
            sort_cols = [col for col in ["task_id", "start", "epoch_id"] if col in state_df.columns]
            state_df = state_df.sort_values(sort_cols) # for each state, sort in the order of task_id -> start sample -> epoch_id
            if cap is not None and len(state_df) > cap:
                offset = (len(state_df) - cap) // 2
                state_df = state_df.iloc[offset : offset + cap]
            parts.append(state_df)
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)

def add_pfci(df: pd.DataFrame) -> pd.DataFrame:
    """Add z-scored component columns and the mean PFCI score.
    Each component is standardized within recording using NW epochs as the
    baseline. PFCI is the mean of the five standardized components.
    """
    df = df.copy()
    components = [c["component"] for c in PFCI_COMPONENTS]
    for component in components:
        df[f"z_{component}"] = np.nan
    # Normalize PFCI within recording
    for rec, idx in df.groupby("recording_id").groups.items():
        # Gets all rows for that recording, and then the NW baseline rows.
        rec_df = df.loc[idx]
        nw = rec_df[rec_df["state"] == "NW"]
        for component in components:
            # Computes the NW baseline mean and standard deviation.
            mu = nw[component].mean()
            sd = nw[component].std(ddof=1)
            if not np.isfinite(sd) or sd < 1e-9:
                sd = 1.0
            # Computes z-scores.
            df.loc[idx, f"z_{component}"] = (df.loc[idx, component] - mu) / sd
    # Computes the final PFCI score as the mean of the five z-scored components.
    df["PFCI"] = df[[f"z_{c}" for c in components]].mean(axis=1)
    return df
