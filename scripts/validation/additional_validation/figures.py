"""Supplementary figures for additional PFCI validations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import COL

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


def pretty_label(label: str) -> str:
    mapping = {
        "Full PFCI v2": "Full PFCI v2",
        "leave out low_beta_global": "Drop low-beta global",
        "leave out low_beta_frontal_frontocentral": "Drop low-beta frontal-FC",
        "leave out low_beta_frontocentral_motor": "Drop low-beta FC-motor",
        "leave out alpha_frontal_frontocentral": "Drop alpha frontal-FC",
        "leave out alpha_parieto_occipital": "Drop alpha parieto-occipital",
        "alpha-only": "Alpha-only",
        "low-beta-only": "Low-beta-only",
        "low-beta-global-only": "Low-beta global only",
        "theta_global": "Theta global",
        "theta_frontal_frontocentral": "Theta frontal-FC",
        "theta_frontocentral_motor": "Theta FC-motor",
        "alpha_frontocentral_motor_control": "Alpha FC-motor control",
        "low_beta_parieto_occipital_control": "Low-beta parieto-occipital control",
    }
    return mapping.get(label, label.replace("_", " "))


def make_figures(out: Path) -> None:
    style()
    supp = out / "figures" / "supplementary"
    source = out / "source_data"

    pseudo = pd.read_csv(out / "statistics" / "pfci_v2_pseudo_onset_negative_control.csv")
    slide = pd.read_csv(out / "statistics" / "pfci_v2_sliding_window_stats.csv").sort_values("window_mid_sec")
    pseudo.to_csv(source / "FigureV2_S5_pseudo_source_data.csv", index=False)
    slide.to_csv(source / "FigureV2_S5_sliding_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [0.9, 1.25]})
    ax.text(-0.18, 1.05, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Pseudo-onset control")
    y = np.arange(len(pseudo))[::-1]
    for yi, (_, row) in zip(y, pseudo.iterrows()):
        color = COL["teal"] if "Real" in row.label else COL["gray"]
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, capsize=3)
        ax.text(
            0.98,
            yi,
            f"FDR p={fmt_p(row.fdr_p)}; {row.direction_consistency}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
            fontsize=7,
            color=color,
        )
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["Pseudo\nvs NW" if "Pseudo" in label else "Real -\npseudo" for label in pseudo["label"]])
    ax.set_xlabel("Mean difference / contrast")
    ax.set_xlim(-0.35, 1.25)
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax2.text(-0.13, 1.05, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Sliding event-aligned trajectory")
    color = [COL["navy"] if p < 0.05 else COL["gray"] for p in slide["fdr_p"]]
    ax2.plot(slide["window_mid_sec"], slide["mean_diff"], color=COL["navy"], lw=1.7)
    ax2.fill_between(slide["window_mid_sec"], slide["ci_low"], slide["ci_high"], color=COL["navy"], alpha=0.16, lw=0)
    ax2.scatter(slide["window_mid_sec"], slide["mean_diff"], color=color, s=22, zorder=3)
    ax2.axhline(0, color=COL["gray"], lw=0.8, ls=":")
    ax2.axvline(0, color=COL["gray"], lw=0.9, ls="--")
    ax2.set_xlabel("Window midpoint relative to onset (s)")
    ax2.set_ylabel("PFCI v2 difference vs NW")
    ax2.grid(axis="y", color=COL["light"], lw=0.5)
    savefig(fig, supp / "FigureV2_S5_pseudo_onset_and_sliding_trajectory")

    ab = pd.read_csv(out / "statistics" / "pfci_v2_component_ablation_stats.csv")
    spec = pd.read_csv(out / "statistics" / "pfci_v2_band_network_specificity_stats.csv")
    ab.to_csv(source / "FigureV2_S6_ablation_source_data.csv", index=False)
    spec.to_csv(source / "FigureV2_S6_specificity_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"width_ratios": [1.1, 1.0]})
    ax.text(-0.18, 1.05, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Component ablation")
    plot = ab.sort_values("mean_diff")
    y = np.arange(len(plot))
    ax.hlines(y, plot["ci_low"], plot["ci_high"], color=COL["light"], lw=1.2)
    ax.scatter(plot["mean_diff"], y, color=[COL["navy"] if "Full" in x else COL["gray"] for x in plot["label"]], s=24)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty_label(x) for x in plot["label"]], fontsize=6)
    ax.set_xlabel("Mean difference")
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax2.text(-0.18, 1.05, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Band/network controls")
    plot = spec.sort_values("mean_diff")
    y = np.arange(len(plot))
    ax2.hlines(y, plot["ci_low"], plot["ci_high"], color=COL["light"], lw=1.2)
    ax2.scatter(plot["mean_diff"], y, color=COL["gray"], s=24)
    ax2.axvline(0, color=COL["black"], lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([pretty_label(x) for x in plot["label"]], fontsize=6)
    ax2.set_xlabel("Mean difference")
    ax2.grid(axis="x", color=COL["light"], lw=0.5)
    savefig(fig, supp / "FigureV2_S6_component_ablation_and_specificity")

    match = pd.read_csv(out / "statistics" / "pfci_v2_artifact_matching_stats.csv")
    ecg = pd.read_csv(out / "statistics" / "pfci_v2_ecg_io_control_stats.csv")
    jack = pd.read_csv(out / "statistics" / "pfci_v2_channel_jackknife_stats.csv")
    pd.concat([match, ecg[ecg["label"].isin(["Remove high ECG", "Residualized ECG"])]], ignore_index=True).to_csv(
        source / "FigureV2_S7_artifact_controls_source_data.csv", index=False
    )
    jack.to_csv(source / "FigureV2_S7_channel_jackknife_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"width_ratios": [0.9, 1.1]})
    ax.text(-0.18, 1.05, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Artifact-matched controls")
    ctrl = pd.concat([match, ecg[ecg["label"].isin(["Remove high ECG", "Residualized ECG"])]], ignore_index=True)
    y = np.arange(len(ctrl))[::-1]
    for yi, (_, row) in zip(y, ctrl.iterrows()):
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=COL["teal"], capsize=3)
        ax.text(1.05, yi, f"p={fmt_p(row.fdr_p)}; {row.direction_consistency}", va="center", fontsize=7, color=COL["teal"])
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(ctrl["label"], fontsize=7)
    ax.set_xlabel("Mean difference")
    ax.set_xlim(-0.2, 1.8)
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax2.text(-0.18, 1.05, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Channel jackknife")
    ax2.hist(jack["mean_diff"], bins=12, color=COL["navy"], alpha=0.85, edgecolor="white")
    ax2.axvline(jack["mean_diff"].min(), color=COL["teal"], lw=1.5)
    ax2.set_xlabel("Mean difference after dropping one channel")
    ax2.set_ylabel("Count")
    ax2.text(0.98, 0.94, f"min d={jack.mean_diff.min():.2f}\nmax FDR p={jack.fdr_p.max():.3f}", transform=ax2.transAxes, ha="right", va="top")
    savefig(fig, supp / "FigureV2_S7_artifact_controls_and_channel_jackknife")
