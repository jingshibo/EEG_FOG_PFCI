"""Statistical helpers for additional PFCI validations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

from .config import PFCI_COMPONENTS, SEED, v2

def adjust(df: pd.DataFrame, p_col: str = "wilcoxon_p") -> pd.DataFrame:
    df = df.copy()
    p = df[p_col].to_numpy(float)
    mask = np.isfinite(p)
    df["fdr_p"] = np.nan
    df["holm_p"] = np.nan
    if mask.any():
        df.loc[mask, "fdr_p"] = multipletests(p[mask], method="fdr_bh")[1]
        df.loc[mask, "holm_p"] = multipletests(p[mask], method="holm")[1]
    return df


def bootstrap_ci(x: np.ndarray, func=np.mean, n_boot: int = 5000, seed: int = SEED) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [func(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_stats_from_diffs(diffs: np.ndarray, label: str, family: str = "") -> dict:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return {
            "label": label,
            "family": family,
            "n": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "cohens_dz": np.nan,
            "wilcoxon_p": np.nan,
            "sign_p": np.nan,
            "direction_positive": 0,
            "direction_total": 0,
            "direction_consistency": "0/0",
        }
    ci = bootstrap_ci(diffs)
    pos = int(np.sum(diffs > 0))
    total = int(len(diffs))
    try:
        wilcox = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
    except Exception:
        wilcox = np.nan
    return {
        "label": label,
        "family": family,
        "n": total,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci_low": ci[0],
        "ci_high": ci[1],
        "cohens_dz": float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12)) if total > 1 else np.nan,
        "wilcoxon_p": wilcox,
        "sign_p": float(binomtest(pos, total, 0.5, alternative="greater").pvalue),
        "direction_positive": pos,
        "direction_total": total,
        "direction_consistency": f"{pos}/{total}",
    }


def recording_diffs(df: pd.DataFrame, state: str, value: str = "PFCI_v2") -> pd.DataFrame:
    wide = df.groupby(["recording_id", "state"])[value].mean().unstack()
    if "NW" not in wide.columns or state not in wide.columns:
        return pd.DataFrame(columns=["recording_id", "NW", state, "diff"])
    wide = wide.dropna(subset=["NW", state]).copy()
    wide["diff"] = wide[state] - wide["NW"]
    return wide[["NW", state, "diff"]].reset_index()


def capdf(df: pd.DataFrame, states: list[str], cap: int | None = 10) -> pd.DataFrame:
    return v2.capdf(df, states, cap)


def pfci_from_baseline(df: pd.DataFrame, baseline: pd.DataFrame, score_name: str = "PFCI_v2", prefix: str = "z") -> pd.DataFrame:
    df = df.copy()
    for component in PFCI_COMPONENTS:
        df[f"{prefix}_{component}"] = np.nan
    for _, b in baseline.iterrows():
        idx = (df["recording_id"].astype(str) == str(b["recording_id"]))
        component = b["component"]
        if component not in df.columns:
            continue
        scale = float(b["scale_used"])
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = 1.0
        df.loc[idx, f"{prefix}_{component}"] = ((df.loc[idx, component] - float(b["median_NW"])) / scale).clip(
            -float(b["clip"]), float(b["clip"])
        )
    zcols = [f"{prefix}_{c}" for c in PFCI_COMPONENTS]
    df[score_name] = df[zcols].mean(axis=1)
    return df
