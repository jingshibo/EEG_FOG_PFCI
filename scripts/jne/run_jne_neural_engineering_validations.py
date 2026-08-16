#!/usr/bin/env python3
"""JNE-oriented validation summaries for PFCI.

This script reads existing PFCI result CSV files and creates additional
neural-engineering validation tables/figures:

- artifact dose-response exclusion curves;
- low- versus high-artifact stratified effects;
- artifact/PFCI relationship diagnostics;
- raw-to-filtered recording-level concordance;
- sliding-window latency summaries;
- reduced-component PFCI variants for engineering feasibility discussion.

No EEG features are recomputed here; the script summarizes traceable CSV outputs
from the filtered and raw validation pipelines.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec


SEED = 20260528
PFCI_Z = [
    "z_low_beta_global",
    "z_low_beta_frontal_frontocentral",
    "z_low_beta_frontocentral_motor",
    "z_alpha_frontal_frontocentral",
    "z_alpha_parieto_occipital",
]
COL = {
    "ink": "#14213D",
    "blue": "#0057B8",
    "cyan": "#00A896",
    "coral": "#E76F51",
    "amber": "#F4A261",
    "gray": "#7A7F8A",
    "light": "#E9EEF5",
    "white": "#FFFFFF",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--raw-eeg-results", default="results_pfci_raw")
    parser.add_argument("--output", default="results_pfci_jne")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def ensure(out: Path) -> None:
    for rel in ["statistics", "figures", "source_data", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


def fmt_rec(x: object) -> str:
    text = str(x)
    if "-" in text:
        left, right = text.split("-", 1)
        try:
            return f"{int(float(left)):03d}-{right}"
        except Exception:
            return text
    try:
        return f"{int(float(text)):03d}"
    except Exception:
        return text


def read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "recording_id" in df.columns:
        df["recording_id"] = df["recording_id"].map(fmt_rec)
    if "subject_id" in df.columns:
        df["subject_id"] = df["subject_id"].map(fmt_rec)
    return df


def bootstrap_ci(x: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def capdf(df: pd.DataFrame, cap: int | None, states: list[str] | None = None) -> pd.DataFrame:
    if states is not None:
        df = df[df["state"].isin(states)].copy()
    parts = []
    for _, group in df.groupby(["recording_id", "state"]):
        group = group.sort_values([c for c in ["task_id", "start_sample", "epoch_id"] if c in group.columns]).copy()
        group.attrs = {}
        if cap is not None and len(group) > cap:
            offset = (len(group) - cap) // 2
            group = group.iloc[offset : offset + cap]
        parts.append(group)
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()


def paired_stats(
    df: pd.DataFrame,
    value: str,
    state: str = "PreLate",
    label: str = "",
    family: str = "",
    n_boot: int = 5000,
    seed: int = SEED,
) -> tuple[dict, pd.DataFrame]:
    wide = df.groupby(["recording_id", "state"])[value].mean().unstack()
    if "NW" not in wide.columns or state not in wide.columns:
        row = {
            "label": label,
            "family": family,
            "state": state,
            "n": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "wilcoxon_p": np.nan,
            "sign_p": np.nan,
            "direction_positive": 0,
            "direction_total": 0,
            "direction_consistency": "0/0",
        }
        return row, pd.DataFrame()
    wide = wide.dropna(subset=["NW", state]).copy()
    wide["diff"] = wide[state] - wide["NW"]
    diffs = wide["diff"].to_numpy(float)
    ci_low, ci_high = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    try:
        p = float(wilcoxon(diffs, alternative="greater").pvalue)
    except ValueError:
        p = np.nan
    try:
        sign_p = float(binomtest(int(np.sum(diffs > 0)), len(diffs), 0.5, alternative="greater").pvalue)
    except ValueError:
        sign_p = np.nan
    row = {
        "label": label,
        "family": family,
        "state": state,
        "n": int(len(diffs)),
        "mean_diff": float(np.nanmean(diffs)),
        "median_diff": float(np.nanmedian(diffs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "wilcoxon_p": p,
        "sign_p": sign_p,
        "direction_positive": int(np.sum(diffs > 0)),
        "direction_total": int(len(diffs)),
        "direction_consistency": f"{int(np.sum(diffs > 0))}/{len(diffs)}",
    }
    rec = wide[["NW", state, "diff"]].reset_index()
    rec.insert(0, "label", label)
    rec.insert(1, "family", family)
    return row, rec


def artifact_dose_response(df: pd.DataFrame, cap: int, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    rec_rows = []
    metrics = [
        ("emg_rms", "EMG RMS"),
        ("acc_rms", "ACC/Gyro RMS"),
        ("ecg_rms", "ECG RMS"),
    ]
    for metric, metric_label in metrics:
        if metric not in df.columns:
            continue
        base = df[df["state"].isin(["NW", "PreLate"])].copy()
        base = base[np.isfinite(base[metric])]
        for pct in [0, 10, 20, 30, 40]:
            parts = []
            for _, rec_df in base.groupby("recording_id"):
                if pct == 0:
                    keep = rec_df
                else:
                    threshold = rec_df[metric].quantile(1.0 - pct / 100.0)
                    keep = rec_df[rec_df[metric] <= threshold]
                parts.append(keep)
            keep_df = pd.concat(parts, ignore_index=True) if parts else base.iloc[0:0].copy()
            keep_df = capdf(keep_df, cap, states=["NW", "PreLate"])
            row, rec = paired_stats(
                keep_df,
                "PFCI_v2",
                "PreLate",
                label=f"{metric_label}: exclude top {pct}%",
                family="artifact_dose_response",
                n_boot=n_boot,
                seed=seed,
            )
            row["artifact_metric"] = metric
            row["artifact_label"] = metric_label
            row["exclude_top_percent"] = pct
            row["n_epochs_kept"] = int(len(keep_df))
            rows.append(row)
            if not rec.empty:
                rec["artifact_metric"] = metric
                rec["artifact_label"] = metric_label
                rec["exclude_top_percent"] = pct
                rec_rows.append(rec)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = multipletests(out["wilcoxon_p"].fillna(1.0), method="fdr_bh")[1]
        out["holm_p"] = multipletests(out["wilcoxon_p"].fillna(1.0), method="holm")[1]
    return out, pd.concat(rec_rows, ignore_index=True, sort=False) if rec_rows else pd.DataFrame()


def artifact_stratified(df: pd.DataFrame, cap: int, n_boot: int, seed: int) -> pd.DataFrame:
    base = df[df["state"].isin(["NW", "PreLate"])].copy()
    parts = []
    for _, rec_df in base.groupby("recording_id"):
        rec_df = rec_df.copy()
        rec_df["emg_pct"] = rec_df["emg_rms"].rank(pct=True)
        rec_df["acc_pct"] = rec_df["acc_rms"].rank(pct=True)
        rec_df["artifact_score"] = rec_df[["emg_pct", "acc_pct"]].mean(axis=1)
        parts.append(rec_df)
    base = pd.concat(parts, ignore_index=True)
    rows = []
    for stratum, query in [("low artifact half", "artifact_score <= 0.5"), ("high artifact half", "artifact_score > 0.5")]:
        sub = capdf(base.query(query), cap, states=["NW", "PreLate"])
        row, _ = paired_stats(
            sub,
            "PFCI_v2",
            "PreLate",
            label=stratum,
            family="artifact_stratified",
            n_boot=n_boot,
            seed=seed,
        )
        row["artifact_stratum"] = stratum
        row["n_epochs"] = int(len(sub))
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = multipletests(out["wilcoxon_p"].fillna(1.0), method="fdr_bh")[1]
        out["holm_p"] = multipletests(out["wilcoxon_p"].fillna(1.0), method="holm")[1]
    return out


def artifact_relationship(df: pd.DataFrame, cap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = capdf(df[df["state"].isin(["NW", "PreLate"])].copy(), cap, states=["NW", "PreLate"])
    metrics = [m for m in ["emg_rms", "acc_rms", "ecg_rms"] if m in base.columns]
    rec = base.groupby(["recording_id", "state"])[["PFCI_v2", *metrics]].mean().reset_index()
    rows = []
    diff_rows = []
    for rec_id, rec_df in rec.groupby("recording_id"):
        wide = rec_df.set_index("state")
        if "NW" not in wide.index or "PreLate" not in wide.index:
            continue
        row = {"recording_id": rec_id, "pfci_diff": wide.loc["PreLate", "PFCI_v2"] - wide.loc["NW", "PFCI_v2"]}
        for metric in metrics:
            row[f"{metric}_log_diff"] = np.log1p(wide.loc["PreLate", metric]) - np.log1p(wide.loc["NW", metric])
        diff_rows.append(row)
    diffs = pd.DataFrame(diff_rows)
    for metric in metrics:
        x = diffs[f"{metric}_log_diff"].to_numpy(float)
        y = diffs["pfci_diff"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 4:
            continue
        pr, pp = pearsonr(x[ok], y[ok])
        sr, sp = spearmanr(x[ok], y[ok])
        rows.append(
            {
                "artifact_metric": metric,
                "n_recordings": int(ok.sum()),
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_r": float(sr),
                "spearman_p": float(sp),
                "interpretation": "Correlation between recording-level artifact change and PFCI change.",
            }
        )
    return pd.DataFrame(rows), diffs


def raw_filtered_concordance(v2: pd.DataFrame, raw: pd.DataFrame, cap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pairs = []
    filtered = capdf(v2[v2["state"].isin(["NW", "PreLate", "PreControl"])], cap)
    for state in ["PreLate", "PreControl"]:
        _, filt_rec = paired_stats(filtered, "PFCI_v2", state, label=f"filtered {state}", family="raw_filtered")
        if filt_rec.empty:
            continue
        filt_rec = filt_rec.rename(columns={"diff": "filtered_diff"})[["recording_id", "filtered_diff"]]
        for variant, rsub in raw[raw["state"] == state].groupby("variant"):
            tmp = rsub[["recording_id", "diff"]].rename(columns={"diff": "raw_diff"}).merge(filt_rec, on="recording_id", how="inner")
            x = tmp["filtered_diff"].to_numpy(float)
            y = tmp["raw_diff"].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 4:
                continue
            pr, pp = pearsonr(x[ok], y[ok])
            sr, sp = spearmanr(x[ok], y[ok])
            sign_agree = int(np.sum(np.sign(x[ok]) == np.sign(y[ok])))
            rows.append(
                {
                    "variant": variant,
                    "state": state,
                    "n_recordings": int(ok.sum()),
                    "pearson_r": float(pr),
                    "pearson_p": float(pp),
                    "spearman_r": float(sr),
                    "spearman_p": float(sp),
                    "sign_agreement": f"{sign_agree}/{int(ok.sum())}",
                    "filtered_mean_diff": float(np.nanmean(x[ok])),
                    "raw_mean_diff": float(np.nanmean(y[ok])),
                }
            )
            tmp["variant"] = variant
            tmp["state"] = state
            pairs.append(tmp)
    return pd.DataFrame(rows), pd.concat(pairs, ignore_index=True, sort=False) if pairs else pd.DataFrame()


def latency_summary(v2_results: Path) -> pd.DataFrame:
    slide = read(v2_results / "statistics" / "pfci_v2_sliding_window_stats.csv")
    pre = slide[slide["window_end_sec"] <= 0].copy()
    sig = pre[(pre["fdr_p"] < 0.05) & (pre["ci_low"] > 0)]
    rows = []
    if not sig.empty:
        first = sig.sort_values("window_start_sec").iloc[0]
        rows.append(
            {
                "analysis": "earliest significant pre-onset sliding window",
                "window": first["label"],
                "window_mid_sec": first["window_mid_sec"],
                "mean_diff": first["mean_diff"],
                "ci_low": first["ci_low"],
                "ci_high": first["ci_high"],
                "fdr_p": first["fdr_p"],
                "direction": first["direction_consistency"],
                "interpretation": "Broad pre-event elevation is present; do not claim a precise onset latency.",
            }
        )
    if not pre.empty:
        peak = pre.sort_values("mean_diff", ascending=False).iloc[0]
        rows.append(
            {
                "analysis": "largest pre-onset sliding effect",
                "window": peak["label"],
                "window_mid_sec": peak["window_mid_sec"],
                "mean_diff": peak["mean_diff"],
                "ci_low": peak["ci_low"],
                "ci_high": peak["ci_high"],
                "fdr_p": peak["fdr_p"],
                "direction": peak["direction_consistency"],
                "interpretation": "Peak sliding-window support; exploratory timing summary.",
            }
        )
    planned = slide[slide["label"] == "-2 to 0 s"]
    if not planned.empty:
        row = planned.iloc[0]
        rows.append(
            {
                "analysis": "planned causal pre-onset window",
                "window": row["label"],
                "window_mid_sec": row["window_mid_sec"],
                "mean_diff": row["mean_diff"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "fdr_p": row["fdr_p"],
                "direction": row["direction_consistency"],
                "interpretation": "Uses only samples ending at FoG onset; compatible with pre-onset monitoring framing.",
            }
        )
    return pd.DataFrame(rows)


def reduced_component_stats(df: pd.DataFrame, cap: int, n_boot: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    score_defs = {
        "full_PFCI_v2": PFCI_Z,
        "fronto_central_pair_only": ["z_low_beta_frontal_frontocentral", "z_alpha_frontal_frontocentral"],
        "low_beta_three_components": [
            "z_low_beta_global",
            "z_low_beta_frontal_frontocentral",
            "z_low_beta_frontocentral_motor",
        ],
        "no_global_component": [c for c in PFCI_Z if c != "z_low_beta_global"],
        "no_parieto_occipital_component": [c for c in PFCI_Z if c != "z_alpha_parieto_occipital"],
        "frontal_frontocentral_low_beta_only": ["z_low_beta_frontal_frontocentral"],
    }
    rows = []
    base = capdf(df[df["state"].isin(["NW", "PreLate"])], cap)
    for label, cols in score_defs.items():
        base[label] = base[cols].mean(axis=1)
        row, _ = paired_stats(base, label, "PreLate", label=label, family="reduced_component", n_boot=n_boot, seed=seed)
        row["n_components"] = len(cols)
        row["components"] = ";".join(cols)
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = multipletests(out["wilcoxon_p"].fillna(1.0), method="fdr_bh")[1]
        out["holm_p"] = multipletests(out["wilcoxon_p"].fillna(1.0), method="holm")[1]
    return out


def source_write(out: Path, **frames: pd.DataFrame) -> None:
    rows = []
    for panel, df in frames.items():
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp.insert(0, "panel", panel)
        rows.append(tmp)
    if rows:
        pd.concat(rows, ignore_index=True, sort=False).to_csv(out / "source_data" / "FigureS16_jne_validation_source_data.csv", index=False)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.3,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.06, label, transform=ax.transAxes, fontsize=10, fontweight="bold", color=COL["ink"])


def fp(x: float) -> str:
    try:
        x = float(x)
    except Exception:
        return "NA"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def make_figure(out: Path, dose: pd.DataFrame, strat: pd.DataFrame, concord: pd.DataFrame, pairs: pd.DataFrame, reduced: pd.DataFrame) -> None:
    style()
    fig = plt.figure(figsize=(7.15, 6.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.58, wspace=0.48)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    panel(axA, "a")
    metric_colors = {"emg_rms": COL["coral"], "acc_rms": COL["blue"], "ecg_rms": COL["cyan"]}
    for metric, sub in dose.groupby("artifact_metric"):
        sub = sub.sort_values("exclude_top_percent")
        color = metric_colors.get(metric, COL["gray"])
        axA.plot(sub["exclude_top_percent"], sub["mean_diff"], "-o", color=color, lw=1.4, ms=3.4, label=sub["artifact_label"].iloc[0])
        axA.fill_between(sub["exclude_top_percent"], sub["ci_low"], sub["ci_high"], color=color, alpha=0.10, lw=0)
    axA.axhline(0, color=COL["ink"], lw=0.8)
    axA.set_xlabel("Excluded highest-artifact epochs (%)")
    axA.set_ylabel("PreLate - NW PFCI")
    axA.set_title("Artifact dose-response", loc="left")
    axA.grid(color=COL["light"], lw=0.45)
    axA.legend(frameon=False)

    panel(axB, "b")
    plot = strat.sort_values("mean_diff")
    y = np.arange(len(plot))[::-1]
    for yi, (_, row) in zip(y, plot.iterrows()):
        color = COL["blue"] if "low" in row["artifact_stratum"] else COL["coral"]
        axB.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=2.0, solid_capstyle="round")
        axB.scatter(row["mean_diff"], yi, color=color, s=34, edgecolor="white", lw=0.4, zorder=3)
        axB.text(row["ci_high"] + 0.03, yi, f"p={fp(row['fdr_p'])}\n{row['direction_consistency']}", va="center", fontsize=6.2, color=COL["ink"])
    axB.axvline(0, color=COL["ink"], lw=0.8)
    axB.set_yticks(y)
    axB.set_yticklabels(plot["artifact_stratum"])
    axB.set_xlabel("PreLate - NW PFCI")
    axB.set_title("Artifact-stratified effect", loc="left")
    axB.grid(axis="x", color=COL["light"], lw=0.45)

    panel(axC, "c")
    target = "raw_mastoid"
    sub = pairs[(pairs["variant"] == target) & (pairs["state"] == "PreLate")].copy()
    if not sub.empty:
        axC.scatter(sub["filtered_diff"], sub["raw_diff"], color=COL["blue"], s=30, edgecolor="white", lw=0.4)
        lo = min(sub["filtered_diff"].min(), sub["raw_diff"].min()) - 0.05
        hi = max(sub["filtered_diff"].max(), sub["raw_diff"].max()) + 0.05
        axC.plot([lo, hi], [lo, hi], color=COL["gray"], lw=0.8, ls="--")
        cstat = concord[(concord["variant"] == target) & (concord["state"] == "PreLate")]
        if not cstat.empty:
            row = cstat.iloc[0]
            axC.text(0.04, 0.95, f"r={row['pearson_r']:.2f}, p={fp(row['pearson_p'])}\nsign {row['sign_agreement']}", transform=axC.transAxes, ha="left", va="top", color=COL["ink"], fontsize=6.5)
    axC.axhline(0, color=COL["ink"], lw=0.6)
    axC.axvline(0, color=COL["ink"], lw=0.6)
    axC.set_xlabel("Filtered-file PFCI difference")
    axC.set_ylabel("Raw mastoid PFCI difference")
    axC.set_title("Raw-filtered concordance", loc="left")
    axC.grid(color=COL["light"], lw=0.45)

    panel(axD, "d")
    red = reduced.sort_values("mean_diff")
    y2 = np.arange(len(red))[::-1]
    label_map = {
        "full_PFCI_v2": "Full PFCI",
        "fronto_central_pair_only": "F-FC two-component",
        "low_beta_three_components": "Low-beta components",
        "no_global_component": "No global",
        "no_parieto_occipital_component": "No P-O",
        "frontal_frontocentral_low_beta_only": "F-FC low-beta only",
    }
    for yi, (_, row) in zip(y2, red.iterrows()):
        color = COL["cyan"] if row["label"] == "full_PFCI_v2" else COL["gray"]
        axD.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=1.8, solid_capstyle="round")
        axD.scatter(row["mean_diff"], yi, color=color, s=28, edgecolor="white", lw=0.35, zorder=3)
    axD.axvline(0, color=COL["ink"], lw=0.8)
    axD.set_yticks(y2)
    axD.set_yticklabels([label_map.get(x, x) for x in red["label"]], fontsize=6.2)
    axD.set_xlabel("PreLate - NW score")
    axD.set_title("Reduced component scores", loc="left")
    axD.grid(axis="x", color=COL["light"], lw=0.45)

    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(out / "figures" / f"FigureS16_jne_engineering_validations{suffix}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def write_plan(manuscript_dir: Path, out: Path) -> None:
    manuscript_dir.mkdir(parents=True, exist_ok=True)
    text = f"""# JNE-Oriented Revision Plan for the PFCI Manuscript

## Revised Positioning

For Journal of Neural Engineering, frame PFCI as a raw-EEG-traceable, artifact-aware neural signal processing index for quantifying the late pre-freezing brain state in Parkinson's disease. The manuscript should not be framed as a high-accuracy FoG predictor.

## Current Strengths

- Public dataset and full reproducibility from filtered task files.
- Raw BrainVision alignment audit: all filtered tasks map to matching raw EEG recordings.
- PFCI main effect, pre-onset control, channel-pair validation, artifact controls, and raw preprocessing sensitivity are positive.
- EEG-only power classification is modest, supporting a measurement-index framing rather than a classifier framing.

## JNE Experiments Now Added

1. Artifact dose-response: repeats the PreLate vs NW comparison after excluding the highest 0/10/20/30/40 percent of EMG, ACC/Gyro, or ECG epochs.
2. Artifact stratification: tests whether PFCI remains positive in the low-artifact half of epochs.
3. Artifact-PFCI relationship: reports recording-level correlations between changes in artifact proxies and changes in PFCI.
4. Raw-filtered concordance: compares recording-level filtered PFCI effects with raw EEG recomputation variants.
5. Sliding latency summary: reports the earliest and largest pre-onset sliding-window effects with caution against overclaiming precise latency.
6. Reduced-component scores: evaluates simpler component subsets for engineering feasibility discussion.

## New Output Locations

- `{out / 'statistics'}`
- `{out / 'figures'}`
- `{out / 'source_data'}`

## Recommended JNE Main Figures

1. Raw-to-PFCI pipeline, event alignment, and index definition.
2. Primary PFCI effect and temporal specificity.
3. Raw EEG preprocessing validation.
4. Artifact robustness and artifact dose-response.
5. Connectivity architecture, channel-pair validation, and component reduction.
6. Engineering relevance: sliding trajectory, reduced score feasibility, and modest EEG-only power decoding.

## Remaining High-Value Additions

- Raw channel-pair PFCI validation if runtime permits.
- Average-reference and surface Laplacian/CSD sensitivity if channel montage assumptions are defensible.
- Task-type sensitivity if task identities can be recovered confidently from README/video protocol.
- Runtime benchmarking for online/near-online PFCI estimation.

## Wording Constraint

Use: "not fully explained by measured artifact proxies" and "supports an artifact-aware candidate neural-state measurement." Avoid: "artifact-free", "clinically deployable biomarker", or "accurate prediction".
"""
    (manuscript_dir / "JNE_revision_plan.md").write_text(text, encoding="utf-8")


def fnum(x: object, ndigits: int = 3) -> str:
    try:
        x = float(x)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    return f"{x:.{ndigits}f}"


def ptext(x: object) -> str:
    try:
        x = float(x)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def ci_text(row: pd.Series) -> str:
    return f"[{fnum(row['ci_low'])}, {fnum(row['ci_high'])}]"


def md_escape(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = ["| " + " | ".join(md_escape(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(md_escape(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def write_jne_summary_table(
    manuscript_dir: Path,
    dose: pd.DataFrame,
    strat: pd.DataFrame,
    art_corr: pd.DataFrame,
    concord: pd.DataFrame,
    latency: pd.DataFrame,
    reduced: pd.DataFrame,
) -> None:
    table_dir = manuscript_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for metric, pct in [("emg_rms", 40), ("acc_rms", 40), ("ecg_rms", 40)]:
        hit = dose[(dose["artifact_metric"] == metric) & (dose["exclude_top_percent"] == pct)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        rows.append(
            {
                "experiment": f"Artifact dose-response: {r['artifact_label']} top {pct}% excluded",
                "question_answered": "Does the effect survive increasingly strict artifact exclusion?",
                "result": f"mean diff {fnum(r['mean_diff'])}, 95% CI {ci_text(r)}, FDR p {ptext(r['fdr_p'])}, direction {r['direction_consistency']}",
                "recommended_interpretation": "Supports robustness, with reduced effect at the most aggressive exclusion level.",
                "source_csv": "results_pfci_jne/statistics/jne_artifact_dose_response_stats.csv",
            }
        )

    low = strat[strat["artifact_stratum"] == "low artifact half"]
    if not low.empty:
        r = low.iloc[0]
        rows.append(
            {
                "experiment": "Low-artifact half",
                "question_answered": "Is PFCI present when analysis is restricted to lower-artifact epochs?",
                "result": f"mean diff {fnum(r['mean_diff'])}, 95% CI {ci_text(r)}, FDR p {ptext(r['fdr_p'])}, direction {r['direction_consistency']}",
                "recommended_interpretation": "Important JNE artifact-control result; include in robustness section.",
                "source_csv": "results_pfci_jne/statistics/jne_artifact_stratified_stats.csv",
            }
        )

    for metric in ["emg_rms", "acc_rms", "ecg_rms"]:
        hit = art_corr[art_corr["artifact_metric"] == metric]
        if hit.empty:
            continue
        r = hit.iloc[0]
        rows.append(
            {
                "experiment": f"Artifact-PFCI relationship: {metric}",
                "question_answered": "Are recording-level PFCI changes simply correlated with artifact changes?",
                "result": f"Pearson r={fnum(r['pearson_r'])}, p={ptext(r['pearson_p'])}; Spearman r={fnum(r['spearman_r'])}, p={ptext(r['spearman_p'])}",
                "recommended_interpretation": "No positive artifact-PFCI relationship; use cautiously because n=12.",
                "source_csv": "results_pfci_jne/statistics/jne_artifact_pfci_relationship_stats.csv",
            }
        )

    hit = concord[(concord["variant"] == "raw_mastoid") & (concord["state"] == "PreLate")]
    if not hit.empty:
        r = hit.iloc[0]
        rows.append(
            {
                "experiment": "Raw-filtered concordance: mastoid raw PreLate",
                "question_answered": "Do recording-level effects agree between filtered-file and raw-EEG pipelines?",
                "result": f"Pearson r={fnum(r['pearson_r'])}, p={ptext(r['pearson_p'])}; sign agreement {r['sign_agreement']}",
                "recommended_interpretation": "Moderate concordance; do not overstate one-to-one equivalence.",
                "source_csv": "results_pfci_jne/statistics/jne_raw_filtered_concordance_stats.csv",
            }
        )

    planned = latency[latency["analysis"] == "planned causal pre-onset window"]
    if not planned.empty:
        r = planned.iloc[0]
        rows.append(
            {
                "experiment": "Sliding-window planned pre-onset window",
                "question_answered": "Can the effect be estimated using only pre-onset samples?",
                "result": f"{r['window']}: mean diff {fnum(r['mean_diff'])}, 95% CI [{fnum(r['ci_low'])}, {fnum(r['ci_high'])}], FDR p {ptext(r['fdr_p'])}, direction {r['direction']}",
                "recommended_interpretation": "Supports pre-onset monitoring framing; avoid precise latency claim.",
                "source_csv": "results_pfci_jne/statistics/jne_latency_sliding_summary.csv",
            }
        )

    for label in ["fronto_central_pair_only", "low_beta_three_components", "frontal_frontocentral_low_beta_only"]:
        hit = reduced[reduced["label"] == label]
        if hit.empty:
            continue
        r = hit.iloc[0]
        rows.append(
            {
                "experiment": f"Reduced component score: {label}",
                "question_answered": "Could a simpler engineering score retain part of the effect?",
                "result": f"mean diff {fnum(r['mean_diff'])}, 95% CI {ci_text(r)}, FDR p {ptext(r['fdr_p'])}, direction {r['direction_consistency']}",
                "recommended_interpretation": "Useful for engineering feasibility discussion; full PFCI remains the primary score.",
                "source_csv": "results_pfci_jne/statistics/jne_reduced_component_score_stats.csv",
            }
        )

    df = pd.DataFrame(rows)
    csv_path = table_dir / "Table_10_jne_engineering_validation.csv"
    md_path = table_dir / "Table_10_jne_engineering_validation.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text("# Table 10. JNE engineering validation summary\n\n" + to_markdown(df) + "\n", encoding="utf-8")


def run(v2_results: Path, raw_eeg_results: Path, out: Path, cap: int, bootstrap: int, seed: int) -> None:
    ensure(out)
    v2 = read(v2_results / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv")
    raw = read(raw_eeg_results / "statistics" / "pfci_raw_recording_differences.csv")

    dose, dose_rec = artifact_dose_response(v2, cap=cap, n_boot=bootstrap, seed=seed)
    strat = artifact_stratified(v2, cap=cap, n_boot=bootstrap, seed=seed)
    art_corr, art_diffs = artifact_relationship(v2, cap=cap)
    concord, pairs = raw_filtered_concordance(v2, raw, cap=cap)
    latency = latency_summary(v2_results)
    reduced = reduced_component_stats(v2, cap=cap, n_boot=bootstrap, seed=seed)

    dose.to_csv(out / "statistics" / "jne_artifact_dose_response_stats.csv", index=False)
    dose_rec.to_csv(out / "statistics" / "jne_artifact_dose_response_recording_diffs.csv", index=False)
    strat.to_csv(out / "statistics" / "jne_artifact_stratified_stats.csv", index=False)
    art_corr.to_csv(out / "statistics" / "jne_artifact_pfci_relationship_stats.csv", index=False)
    art_diffs.to_csv(out / "statistics" / "jne_artifact_pfci_recording_diffs.csv", index=False)
    concord.to_csv(out / "statistics" / "jne_raw_filtered_concordance_stats.csv", index=False)
    pairs.to_csv(out / "statistics" / "jne_raw_filtered_recording_pairs.csv", index=False)
    latency.to_csv(out / "statistics" / "jne_latency_sliding_summary.csv", index=False)
    reduced.to_csv(out / "statistics" / "jne_reduced_component_score_stats.csv", index=False)

    source_write(out, artifact_dose_response=dose, artifact_stratified=strat, raw_filtered_pairs=pairs, reduced_scores=reduced)
    make_figure(out, dose, strat, concord, pairs, reduced)
    write_plan(Path("manuscript"), out)
    write_jne_summary_table(Path("manuscript"), dose, strat, art_corr, concord, latency, reduced)


def main() -> None:
    args = parse_args()
    run(Path(args.v2_results), Path(args.raw_eeg_results), Path(args.output), args.cap, args.bootstrap, args.seed)
    print(f"JNE validation outputs written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
