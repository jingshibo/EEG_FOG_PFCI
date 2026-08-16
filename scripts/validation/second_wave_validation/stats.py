"""Statistical and table-loading helpers for second-wave validations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

from .config import PFCI_COMPONENTS, SEED, add, v2

def adjust(df: pd.DataFrame, p_col: str = "wilcoxon_p") -> pd.DataFrame:
    df = df.copy()
    df["fdr_p"] = np.nan
    df["holm_p"] = np.nan
    if p_col not in df.columns:
        return df
    p = df[p_col].to_numpy(float)
    mask = np.isfinite(p)
    if mask.any():
        df.loc[mask, "fdr_p"] = multipletests(p[mask], method="fdr_bh")[1]
        df.loc[mask, "holm_p"] = multipletests(p[mask], method="holm")[1]
    return df


def bootstrap_ci(x: np.ndarray, n_boot: int = 5000, seed: int = SEED) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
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
        p = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
    except Exception:
        p = np.nan
    return {
        "label": label,
        "family": family,
        "n": total,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci_low": ci[0],
        "ci_high": ci[1],
        "cohens_dz": float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12)) if total > 1 else np.nan,
        "wilcoxon_p": p,
        "sign_p": float(binomtest(pos, total, 0.5, alternative="greater").pvalue),
        "direction_positive": pos,
        "direction_total": total,
        "direction_consistency": f"{pos}/{total}",
    }


def subject_from_recording(recording_id: object) -> str:
    return str(recording_id).split("-")[0].zfill(3)


def recording_diffs(df: pd.DataFrame, state: str, value: str = "PFCI_v2") -> pd.DataFrame:
    return add.recording_diffs(df, state, value)


def capdf(df: pd.DataFrame, states: list[str], cap: int | None = 10) -> pd.DataFrame:
    return v2.capdf(df, states, cap)


def done(resume: bool, *paths: Path) -> bool:
    return resume and all(path.exists() for path in paths)


def load_v2_all(out: Path) -> pd.DataFrame:
    df = pd.read_csv(out / "features" / "pfci_v2_epoch_roi_all_available.csv", dtype={"recording_id": str, "task_id": str})
    df["subject_id_clean"] = df["recording_id"].apply(subject_from_recording)
    return df


def load_v2_cap(out: Path) -> pd.DataFrame:
    df = pd.read_csv(out / "features" / "pfci_v2_epoch_roi_cap10.csv", dtype={"recording_id": str, "task_id": str})
    df["subject_id_clean"] = df["recording_id"].apply(subject_from_recording)
    return df


def score_with_baseline(
    data: pd.DataFrame,
    nw_baseline: pd.DataFrame,
    scope: str,
    scaler: str,
    clip: float,
) -> pd.DataFrame:
    scored_parts = []
    if scope == "recording":
        key_cols = ["recording_id"]
    elif scope == "task":
        key_cols = ["recording_id", "task_id"]
    else:
        raise ValueError(scope)
    for key, df_group in data.groupby(key_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        mask = np.ones(len(nw_baseline), dtype=bool)
        for col, val in zip(key_cols, key):
            mask &= nw_baseline[col].astype(str).to_numpy() == str(val)
        base = nw_baseline.loc[mask]
        if len(base) < 2:
            continue
        tmp = df_group.copy()
        for comp in PFCI_COMPONENTS:
            if scaler == "robust":
                center = float(base[comp].median())
                scale = float((base[comp] - center).abs().median() * 1.4826)
                scale_source = "MAD"
                if not np.isfinite(scale) or scale < 1e-6:
                    scale = float(base[comp].std(ddof=1))
                    scale_source = "SD_fallback"
            elif scaler == "mean_sd":
                center = float(base[comp].mean())
                scale = float(base[comp].std(ddof=1))
                scale_source = "SD"
            else:
                raise ValueError(scaler)
            if not np.isfinite(scale) or scale < 1e-6:
                scale = 1.0
                scale_source = "unit_fallback"
            tmp[f"z_{comp}"] = ((tmp[comp] - center) / scale).clip(-clip, clip)
            tmp[f"baseline_source_{comp}"] = scale_source
        tmp["PFCI_baseline_sensitivity"] = tmp[[f"z_{c}" for c in PFCI_COMPONENTS]].mean(axis=1)
        scored_parts.append(tmp)
    if not scored_parts:
        return data.iloc[0:0].copy()
    return pd.concat(scored_parts, ignore_index=True)
