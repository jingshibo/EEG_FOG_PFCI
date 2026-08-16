"""Supplementary figures for second-wave PFCI validations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import COL, PLOT_ROIS

def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def savefig(fig: plt.Figure, path: Path) -> None:
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(path.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def make_figures(out: Path) -> None:
    style()
    figdir = out / "figures" / "supplementary"
    source = out / "source_data"

    pseudo = pd.read_csv(out / "statistics" / "pfci_v2_matched_pseudo_permutation.csv")
    null = pd.read_csv(out / "statistics" / "pfci_v2_matched_pseudo_permutation_null.csv")
    strict = pd.read_csv(out / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    pseudo.to_csv(source / "FigureV2_S8_matched_pseudo_source_data.csv", index=False)
    null.to_csv(source / "FigureV2_S8_matched_pseudo_null_source_data.csv", index=False)
    strict.to_csv(source / "FigureV2_S8_strict_event_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.1]})
    ax.text(-0.16, 1.05, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Matched pseudo-onset null")
    ax.hist(null["pseudo_mean_diff"], bins=28, color=COL["gray"], alpha=0.75, edgecolor="white")
    obs = float(pseudo.iloc[0]["observed_mean_diff"])
    ax.axvline(obs, color=COL["navy"], lw=1.8)
    ax.axvline(float(pseudo.iloc[0]["pseudo_null_mean"]), color=COL["teal"], lw=1.3, ls="--")
    ax.text(0.98, 0.94, f"perm p={fmt_p(float(pseudo.iloc[0]['permutation_p']))}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel("Mean difference under pseudo null")
    ax.set_ylabel("Permutation count")
    ax2.text(-0.16, 1.05, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Strict event eligibility")
    plot = strict.sort_values("mean_diff")
    y = np.arange(len(plot))
    ax2.hlines(y, plot["ci_low"], plot["ci_high"], color=COL["light"], lw=1.1)
    ax2.scatter(plot["mean_diff"], y, color=COL["navy"], s=24)
    ax2.axvline(0, color=COL["black"], lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(plot["label"], fontsize=7)
    ax2.set_xlabel("PFCI v2 difference vs NW")
    ax2.grid(axis="x", color=COL["light"], lw=0.5)
    savefig(fig, figdir / "FigureV2_S8_matched_pseudo_and_strict_events")

    baseline = pd.read_csv(out / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv")
    subj = pd.read_csv(out / "statistics" / "pfci_v2_subject_level_stats.csv")
    subj_loo = pd.read_csv(out / "statistics" / "pfci_v2_leave_one_subject_out.csv")
    baseline.to_csv(source / "FigureV2_S9_baseline_sensitivity_source_data.csv", index=False)
    subj.to_csv(source / "FigureV2_S9_subject_level_source_data.csv", index=False)
    subj_loo.to_csv(source / "FigureV2_S9_leave_one_subject_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.2), gridspec_kw={"width_ratios": [1.35, 0.85]})
    ax.text(-0.16, 1.05, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("NW baseline sensitivity")
    plot = baseline.copy()
    plot["short"] = plot.apply(lambda r: f"{int(r.nw_margin_sec)}s {r.baseline_scope} {r.scaler.replace('_', '/')}", axis=1)
    plot = plot.sort_values(["nw_margin_sec", "baseline_scope", "scaler"])
    y = np.arange(len(plot))[::-1]
    colors = [COL["navy"] if row["fdr_p"] < 0.05 else COL["gray"] for _, row in plot.iterrows()]
    ax.hlines(y, plot["ci_low"], plot["ci_high"], color=COL["light"], lw=1.0)
    ax.scatter(plot["mean_diff"], y, color=colors, s=22)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(plot["short"], fontsize=6)
    ax.set_xlabel("PFCI difference vs NW")
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax2.text(-0.16, 1.05, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Leave-one-subject-out")
    loo = subj_loo.sort_values("mean_diff")
    y = np.arange(len(loo))
    ax2.hlines(y, loo["ci_low"], loo["ci_high"], color=COL["light"], lw=1.0)
    ax2.scatter(loo["mean_diff"], y, color=COL["teal"], s=22)
    ax2.axvline(0, color=COL["black"], lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(loo["excluded_subject"], fontsize=7)
    ax2.set_xlabel("Mean difference")
    ax2.grid(axis="x", color=COL["light"], lw=0.5)
    savefig(fig, figdir / "FigureV2_S9_baseline_and_subject_sensitivity")

    mixed = pd.read_csv(out / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    metrics = pd.read_csv(out / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv")
    reliab = pd.read_csv(out / "statistics" / "pfci_v2_reliability_extended_stats.csv")
    mixed.to_csv(source / "FigureV2_S10_mixed_model_source_data.csv", index=False)
    metrics.to_csv(source / "FigureV2_S10_connectivity_metric_source_data.csv", index=False)
    reliab.to_csv(source / "FigureV2_S10_reliability_source_data.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.0, 0.9, 0.9]})
    ax, ax2, ax3 = axes
    ax.text(-0.22, 1.05, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Artifact-adjusted models")
    y = np.arange(len(mixed))[::-1]
    ax.errorbar(mixed["state_estimate"], y, xerr=1.96 * mixed["state_se"], fmt="o", color=COL["navy"], capsize=3)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["MixedLM", "Cluster OLS"][: len(mixed)], fontsize=7)
    ax.set_xlabel("State estimate")
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax2.text(-0.22, 1.05, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Connectivity metric")
    y = np.arange(len(metrics))[::-1]
    ax2.hlines(y, metrics["ci_low"], metrics["ci_high"], color=COL["light"], lw=1.0)
    ax2.scatter(metrics["mean_diff"], y, color=COL["teal"], s=24)
    ax2.axvline(0, color=COL["black"], lw=0.8)
    metric_labels = ["ImCoh" if x == "imaginary_coherence" else x for x in metrics["label"]]
    ax2.set_yticks(y)
    ax2.set_yticklabels(metric_labels, fontsize=7)
    ax2.set_xlabel("Mean difference")
    ax2.grid(axis="x", color=COL["light"], lw=0.5)
    ax3.text(-0.22, 1.05, "C", transform=ax3.transAxes, fontsize=12, fontweight="bold")
    ax3.set_title("Split-half reliability")
    vals = [
        float(reliab.iloc[0]["pearson_r"]),
        float(reliab.iloc[0]["spearman_brown_pearson"]),
        float(reliab.iloc[0]["icc_consistency_2_half"]),
    ]
    labels = ["r", "SB", "ICC"]
    ax3.bar(labels, vals, color=[COL["gray"], COL["navy"], COL["teal"]])
    ax3.axhline(0, color=COL["black"], lw=0.8)
    ax3.set_ylim(min(-0.2, np.nanmin(vals) - 0.1), 1.05)
    ax3.set_ylabel("Reliability")
    fig.subplots_adjust(wspace=0.7)
    savefig(fig, figdir / "FigureV2_S10_models_metrics_reliability")

    roi = pd.read_csv(out / "statistics" / "pfci_v2_roi_pair_wpli_map_stats.csv")
    roi.to_csv(source / "FigureV2_S11_roi_pair_wpli_map_source_data.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("pfci_diverging", [COL["teal"], "white", COL["navy"]])
    for ax, band in zip(axes, ["alpha", "low_beta"]):
        mat = pd.DataFrame(np.nan, index=PLOT_ROIS, columns=PLOT_ROIS)
        sub = roi[roi["band"] == band]
        for _, row in sub.iterrows():
            mat.loc[row["roi_a"], row["roi_b"]] = row["mean_diff"]
            mat.loc[row["roi_b"], row["roi_a"]] = row["mean_diff"]
        vmax = np.nanmax(np.abs(mat.to_numpy(float)))
        im = ax.imshow(mat.to_numpy(float), cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_title(f"{band.replace('_', '-') } ROI-pair wPLI")
        ax.set_xticks(np.arange(len(PLOT_ROIS)))
        ax.set_yticks(np.arange(len(PLOT_ROIS)))
        ax.set_xticklabels([r.replace("_", "\n") for r in PLOT_ROIS], rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels([r.replace("_", "\n") for r in PLOT_ROIS], fontsize=6)
        for i in range(len(PLOT_ROIS)):
            for j in range(len(PLOT_ROIS)):
                val = mat.iloc[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="PreLate - NW wPLI")
    savefig(fig, figdir / "FigureV2_S11_roi_pair_wpli_maps")
