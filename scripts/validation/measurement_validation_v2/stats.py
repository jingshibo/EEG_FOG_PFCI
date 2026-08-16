"""Statistical helpers for PFCI v2 validation."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

from .config import SEED


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"

def bootstrap_ci(x: np.ndarray, func=np.mean, n_boot: int = 5000, seed: int = SEED) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [func(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def signflip_p(diffs: np.ndarray) -> float:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return np.nan
    observed = float(np.mean(diffs))
    if len(diffs) <= 20:
        vals = []
        for signs in product([-1, 1], repeat=len(diffs)):
            vals.append(float(np.mean(diffs * np.asarray(signs))))
        vals = np.asarray(vals)
        return float(np.mean(vals >= observed - 1e-15))
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(20000):
        signs = rng.choice([-1, 1], size=len(diffs), replace=True)
        vals.append(float(np.mean(diffs * signs)))
    vals = np.asarray(vals)
    return float((np.sum(vals >= observed) + 1) / (len(vals) + 1))

def capdf(df: pd.DataFrame, states: list[str], cap: int | None = 10) -> pd.DataFrame:
    parts = []
    for _, rec_df in df[df["state"].isin(states)].groupby("recording_id"):
        for _, state_df in rec_df.groupby("state"):
            sort_cols = [c for c in ["task_id", "start", "epoch_id"] if c in state_df.columns]
            state_df = state_df.sort_values(sort_cols)
            if cap is not None and len(state_df) > cap:
                offset = (len(state_df) - cap) // 2
                state_df = state_df.iloc[offset : offset + cap]
            state_df = state_df.copy()
            state_df.attrs = {}
            parts.append(state_df)
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)

def recording_diffs(df: pd.DataFrame, state: str, value: str = "PFCI_v2") -> pd.DataFrame:
    wide = df.groupby(["recording_id", "state"])[value].mean().unstack()
    if "NW" not in wide.columns or state not in wide.columns:
        return pd.DataFrame(columns=["recording_id", "NW", state, "diff"])
    wide = wide.dropna(subset=["NW", state]).copy()
    wide["diff"] = wide[state] - wide["NW"]
    return wide[["NW", state, "diff"]].reset_index()

def paired_stats(df: pd.DataFrame, state: str, label: str, value: str = "PFCI_v2", family: str = "") -> dict:
    rec = recording_diffs(df, state, value)
    diffs = rec["diff"].to_numpy(float) if not rec.empty else np.asarray([])
    if len(diffs) == 0:
        return {
            "label": label,
            "state": state,
            "family": family,
            "n": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "median_ci_low": np.nan,
            "median_ci_high": np.nan,
            "cohens_dz": np.nan,
            "wilcoxon_p": np.nan,
            "sign_p": np.nan,
            "signflip_p": np.nan,
            "direction_positive": 0,
            "direction_total": 0,
            "direction_consistency": "0/0",
        }
    ci_low, ci_high = bootstrap_ci(diffs, np.mean)
    med_ci_low, med_ci_high = bootstrap_ci(diffs, np.median)
    pos = int(np.sum(diffs > 0))
    total = int(len(diffs))
    try:
        wilcox = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
    except Exception:
        wilcox = np.nan
    return {
        "label": label,
        "state": state,
        "family": family,
        "n": total,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "median_ci_low": med_ci_low,
        "median_ci_high": med_ci_high,
        "cohens_dz": float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12)) if total > 1 else np.nan,
        "wilcoxon_p": wilcox,
        "sign_p": float(binomtest(pos, total, 0.5, alternative="greater").pvalue),
        "signflip_p": signflip_p(diffs),
        "direction_positive": pos,
        "direction_total": total,
        "direction_consistency": f"{pos}/{total}",
    }

def adjust_family(df: pd.DataFrame, p_col: str = "wilcoxon_p") -> pd.DataFrame:
    df = df.copy()
    df["fdr_p"] = np.nan
    df["holm_p"] = np.nan
    for family, idx in df.groupby("family").groups.items():
        p = df.loc[idx, p_col].to_numpy(float)
        mask = np.isfinite(p)
        if mask.any():
            idx_arr = np.asarray(list(idx))
            df.loc[idx_arr[mask], "fdr_p"] = multipletests(p[mask], method="fdr_bh")[1]
            df.loc[idx_arr[mask], "holm_p"] = multipletests(p[mask], method="holm")[1]
    return df

def support_score(p: float) -> float:
    if not np.isfinite(p):
        return np.nan
    return float(-np.log10(max(p, np.nextafter(0, 1))))
