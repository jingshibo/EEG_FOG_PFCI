"""PFCI scaling and paired statistics for raw EEG validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

from .config import PFCI_COMPONENTS


def add_raw_samples(epochs: pd.DataFrame, align: pd.DataFrame) -> pd.DataFrame:
    epochs = epochs.copy()
    key = ["recording_id", "task_id"]
    align_cols = align[key + ["raw_start_sample_est", "file_path"]].copy()
    align_cols["recording_id"] = align_cols["recording_id"].astype(str)
    epochs["recording_id"] = epochs["recording_id"].astype(str)
    merged = epochs.merge(align_cols.drop(columns=["file_path"]), on=key, how="left")
    merged["raw_500_start"] = np.rint((merged["raw_start_sample_est"] + merged["start_sample"] * 2) / 2).astype(int)
    merged["raw_500_end"] = np.rint((merged["raw_start_sample_est"] + merged["end_sample"] * 2) / 2).astype(int)
    return merged


def add_pfci(features: pd.DataFrame, clip: float = 5.0) -> pd.DataFrame:
    features = features.copy()
    for component in PFCI_COMPONENTS:
        features[f"z_{component}"] = np.nan
    baseline_rows = []
    for (variant, rec), idx in features.groupby(["variant", "recording_id"]).groups.items():
        rec_df = features.loc[idx]
        nw = rec_df[rec_df["state"] == "NW"]
        for component in PFCI_COMPONENTS:
            med = float(nw[component].median())
            mad = float((nw[component] - med).abs().median() * 1.4826)
            sd = float(nw[component].std(ddof=1))
            scale = mad if np.isfinite(mad) and mad > 1e-8 else sd
            source = "MAD" if np.isfinite(mad) and mad > 1e-8 else "SD_fallback"
            if not np.isfinite(scale) or scale <= 1e-8:
                scale = 1.0
                source = "unit_fallback"
            z = ((features.loc[idx, component] - med) / scale).clip(-clip, clip)
            features.loc[idx, f"z_{component}"] = z
            baseline_rows.append(
                {
                    "variant": variant,
                    "recording_id": rec,
                    "component": component,
                    "median_NW": med,
                    "MAD_NW_scaled": mad,
                    "SD_NW": sd,
                    "scale_used": scale,
                    "scale_source": source,
                    "n_NW": int(len(nw)),
                }
            )
    features["PFCI_raw"] = features[[f"z_{c}" for c in PFCI_COMPONENTS]].mean(axis=1)
    features.attrs["baseline"] = pd.DataFrame(baseline_rows)
    return features


def capdf(df: pd.DataFrame, cap: int | None) -> pd.DataFrame:
    parts = []
    for _, group in df.groupby(["variant", "recording_id", "state"]):
        group = group.sort_values(["task_id", "raw_500_start", "epoch_id"]).copy()
        group.attrs = {}
        if cap is not None and len(group) > cap:
            offset = (len(group) - cap) // 2
            group = group.iloc[offset : offset + cap]
        parts.append(group)
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()


def bootstrap_ci(x: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_stats(features: pd.DataFrame, cap: int, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = capdf(features[features["state"].isin(["NW", "PreLate", "PreControl", "PreEarly"])], cap)
    rows = []
    diff_rows = []
    for variant, vdf in base.groupby("variant"):
        wide = vdf.groupby(["recording_id", "state"])["PFCI_raw"].mean().unstack()
        for state in ["PreEarly", "PreLate", "PreControl"]:
            if state not in wide.columns or "NW" not in wide.columns:
                continue
            tmp = wide.dropna(subset=["NW", state]).copy()
            tmp["diff"] = tmp[state] - tmp["NW"]
            for rec, row in tmp.iterrows():
                diff_rows.append({"variant": variant, "state": state, "recording_id": rec, "NW": row["NW"], state: row[state], "diff": row["diff"]})
            diffs = tmp["diff"].to_numpy(float)
            ci_low, ci_high = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
            try:
                p = float(wilcoxon(diffs, alternative="greater").pvalue)
            except ValueError:
                p = np.nan
            try:
                sign_p = float(binomtest(int(np.sum(diffs > 0)), len(diffs), 0.5, alternative="greater").pvalue)
            except ValueError:
                sign_p = np.nan
            rows.append(
                {
                    "variant": variant,
                    "state": state,
                    "comparison": f"{state} vs NW",
                    "n_recordings": int(len(diffs)),
                    "mean_diff": float(np.nanmean(diffs)),
                    "median_diff": float(np.nanmedian(diffs)),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "wilcoxon_p": p,
                    "sign_p": sign_p,
                    "direction_positive": int(np.sum(diffs > 0)),
                    "direction_total": int(len(diffs)),
                    "direction_consistency": f"{int(np.sum(diffs > 0))}/{len(diffs)}",
                    "cap_per_recording_state": cap,
                }
            )
    stats = pd.DataFrame(rows)
    if not stats.empty:
        stats["fdr_p"] = multipletests(stats["wilcoxon_p"].fillna(1.0), method="fdr_bh")[1]
        stats["holm_p"] = multipletests(stats["wilcoxon_p"].fillna(1.0), method="holm")[1]
    return stats, pd.DataFrame(diff_rows)
