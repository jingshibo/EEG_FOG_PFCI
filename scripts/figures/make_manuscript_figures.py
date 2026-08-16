#!/usr/bin/env python3
"""Publication-oriented PFCI figures from generated CSV outputs.

This layer does not recompute statistics or change experimental values. It
redraws the main result figures with visual encodings that better match the
paper's central claim: late pre-FoG connectivity elevation and robustness across
validation analyses.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COL = {
    "navy": "#0B3C78",
    "teal": "#0D9488",
    "gray": "#6B7280",
    "light": "#D7DCE2",
    "pale": "#F4F6F8",
    "black": "#111827",
}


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


def panel(ax: plt.Axes, letter: str, x: float = -0.12, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")


def recmeans(df: pd.DataFrame, value: str = "PFCI", state: str = "PreLate") -> pd.DataFrame:
    wide = df.groupby(["recording_id", "state"])[value].mean().unstack()
    wide = wide.dropna(subset=["NW", state]).copy()
    wide["diff"] = wide[state] - wide["NW"]
    return wide.reset_index()


def figure2(out: Path) -> None:
    figdir = out / "figures" / "main"
    source = out / "source_data"
    roi = pd.read_csv(out / "features" / "pfci_epoch_main_roi_average_cap10.csv")
    cp = pd.read_csv(out / "features" / "pfci_epoch_channel_pair_cap10.csv")
    stats = pd.read_csv(out / "statistics" / "pfci_main_and_channel_pair_stats.csv")
    roi_rec = recmeans(roi)
    cp_rec = recmeans(cp)
    roi_rec["analysis"] = "ROI-average"
    cp_rec["analysis"] = "Channel-pair"
    pd.concat([roi_rec, cp_rec], ignore_index=True).to_csv(source / "Figure2_recording_level_source_data.csv", index=False)
    stats.to_csv(source / "Figure2_statistics_source_data.csv", index=False)

    roi_stat = stats.loc[stats["label"] == "Main ROI-average"].iloc[0]
    cp_stat = stats.loc[stats["label"] == "Channel-pair"].iloc[0]

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.05, 1.0], hspace=0.45, wspace=0.36)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panel(ax_a, "A")
    ax_a.set_title("ROI-average PFCI: late pre-FoG elevation")
    for _, row in roi_rec.iterrows():
        ax_a.plot([0, 1], [row["NW"], row["PreLate"]], color=COL["light"], lw=0.9, zorder=1)
        ax_a.scatter([0, 1], [row["NW"], row["PreLate"]], s=18, facecolor="white", edgecolor=COL["black"], lw=0.6, zorder=2)
    mean_vals = [roi_rec["NW"].mean(), roi_rec["PreLate"].mean()]
    sem_vals = [1.96 * roi_rec["NW"].std(ddof=1) / np.sqrt(len(roi_rec)), 1.96 * roi_rec["PreLate"].std(ddof=1) / np.sqrt(len(roi_rec))]
    ax_a.errorbar([0, 1], mean_vals, yerr=sem_vals, color=COL["navy"], fmt="o-", lw=2, ms=5, capsize=3, zorder=3)
    ax_a.axhline(0, color=COL["gray"], lw=0.8, ls=":")
    ax_a.set_xticks([0, 1])
    ax_a.set_xticklabels(["NW", "Pre-FoG\n-2 to 0 s"])
    ax_a.set_ylabel("PFCI (NW-standardized z)")
    ax_a.set_ylim(-0.45, max(6.1, roi_rec["PreLate"].max() + 0.4))
    ax_a.grid(axis="y", color=COL["light"], lw=0.5)
    ax_a.text(
        0.04,
        0.96,
        f"mean d={roi_stat.mean_diff:.2f}\n95% CI [{roi_stat.ci_low:.2f}, {roi_stat.ci_high:.2f}]\nFDR p={fmt_p(roi_stat.fdr_p)}; {roi_stat.direction_consistency}",
        transform=ax_a.transAxes,
        va="top",
        bbox=dict(boxstyle="round,pad=.25", fc="white", ec=COL["light"]),
    )

    panel(ax_b, "B")
    ax_b.set_title("Recording-level ROI effect")
    roi_sorted = roi_rec.sort_values("diff")
    y = np.arange(len(roi_sorted))
    ax_b.hlines(y, 0, roi_sorted["diff"], color=COL["light"], lw=1.2)
    ax_b.scatter(roi_sorted["diff"], y, s=22, color=COL["navy"], zorder=3)
    ax_b.axvline(0, color=COL["black"], lw=0.8)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(roi_sorted["recording_id"])
    ax_b.set_xlabel("Pre-FoG - NW PFCI")
    ax_b.set_ylabel("Recording")
    ax_b.grid(axis="x", color=COL["light"], lw=0.5)
    ax_b.set_xlim(-0.05, max(6.0, roi_sorted["diff"].max() + 0.4))

    panel(ax_c, "C", x=-0.055)
    ax_c.set_title("Channel-pair validation: direction is preserved without ROI averaging")
    cp_sorted = cp_rec.sort_values("diff").reset_index(drop=True)
    y = np.arange(len(cp_sorted))
    clipped = cp_sorted["diff"].clip(upper=6.0)
    ax_c.hlines(y, 0, clipped, color=COL["light"], lw=1.2)
    ax_c.scatter(clipped, y, s=26, color=COL["teal"], zorder=3)
    outliers = cp_sorted["diff"] > 6.0
    if outliers.any():
        for yi, row in cp_sorted[outliers].iterrows():
            ax_c.annotate(
                f"{row.recording_id}: {row['diff']:.1f}",
                xy=(6.0, yi),
                xytext=(5.4, yi + 0.55),
                ha="right",
                fontsize=7,
                color=COL["teal"],
                arrowprops=dict(arrowstyle="-|>", color=COL["teal"], lw=0.8),
            )
    ax_c.axvline(0, color=COL["black"], lw=0.8)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(cp_sorted["recording_id"])
    ax_c.set_xlabel("Pre-FoG - NW PFCI, clipped at 6 for display")
    ax_c.set_ylabel("Recording")
    ax_c.set_xlim(-0.05, 6.25)
    ax_c.grid(axis="x", color=COL["light"], lw=0.5)
    median_cp = cp_rec["diff"].median()
    ax_c.text(
        0.02,
        0.96,
        f"median d={median_cp:.2f}; mean d={cp_stat.mean_diff:.2f}\n95% CI [{cp_stat.ci_low:.2f}, {cp_stat.ci_high:.2f}]\nFDR p={fmt_p(cp_stat.fdr_p)}; {cp_stat.direction_consistency}",
        transform=ax_c.transAxes,
        va="top",
        bbox=dict(boxstyle="round,pad=.25", fc="white", ec=COL["light"]),
    )
    savefig(fig, figdir / "Figure2_PFCI_main_effect_and_channel_pair_validation_code_generated")


def figure3(out: Path) -> None:
    figdir = out / "figures" / "main"
    source = out / "source_data"
    win = pd.read_csv(out / "statistics" / "pfci_window_sensitivity_stats.csv")
    profile = pd.read_csv(out / "statistics" / "pfci_window_profile_summary.csv")
    order = ["-5 to -2 s", "-3 to 0 s", "-2 to 0 s", "-2 to -0.5 s"]
    win["order"] = win["label"].map({name: i for i, name in enumerate(order)})
    win = win.sort_values("order")
    pd.concat([win.assign(source_type="statistics"), profile.assign(source_type="profile")], ignore_index=True).to_csv(
        source / "Figure3_source_data.csv", index=False
    )

    fig = plt.figure(figsize=(7.2, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    panel(ax, "A")
    ax.set_title("Temporal specificity of PFCI")
    y = np.arange(len(win))[::-1]
    for yi, (_, row) in zip(y, win.iterrows()):
        color = COL["navy"] if row.fdr_p < 0.05 else COL["gray"]
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, capsize=3, ms=5)
        ax.text(2.95, yi, f"FDR p={fmt_p(row.fdr_p)}; {row.direction_consistency}", va="center", fontsize=7, color=color)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(win["label"])
    ax.set_xlabel("PFCI difference vs NW")
    ax.set_xlim(-0.45, 4.0)
    ax.grid(axis="x", color=COL["light"], lw=0.5)

    panel(ax2, "B")
    ax2.set_title("Event-aligned profile")
    profile = profile.sort_values("time_mid_sec")
    ax2.plot(profile["time_mid_sec"], profile["mean_diff"], color=COL["navy"], lw=2, marker="o", ms=4)
    ax2.fill_between(profile["time_mid_sec"], profile["ci_low"], profile["ci_high"], color=COL["navy"], alpha=0.18, lw=0)
    ax2.axhline(0, color=COL["gray"], lw=0.8, ls=":")
    ax2.axvline(0, color=COL["gray"], lw=1.0, ls="--")
    ax2.set_xlabel("Time relative to onset (s)")
    ax2.set_ylabel("PFCI difference vs NW")
    ax2.grid(axis="y", color=COL["light"], lw=0.5)
    ax2.text(0.02, 0.96, "late pre-FoG windows\nremain elevated", transform=ax2.transAxes, va="top", color=COL["navy"])
    savefig(fig, figdir / "Figure3_temporal_specificity_of_PFCI_code_generated")


def figure4(out: Path) -> None:
    figdir = out / "figures" / "main"
    source = out / "source_data"
    samp = pd.read_csv(out / "statistics" / "pfci_sampling_sensitivity_stats.csv")
    art = pd.read_csv(out / "statistics" / "pfci_artifact_exclusion_stats.csv")
    samp["group"] = "Epoch sampling"
    art["group"] = "Artifact exclusion"
    data = pd.concat([samp, art], ignore_index=True)
    data.to_csv(source / "Figure4_source_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    panel(ax, "A", x=-0.06)
    ax.set_title("PFCI robustness across analysis choices")
    data["order"] = np.arange(len(data))[::-1]
    y = data["order"].to_numpy()
    for _, row in data.iterrows():
        color = COL["navy"] if row["group"] == "Epoch sampling" else COL["teal"]
        ax.errorbar(row.mean_diff, row.order, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, capsize=3, ms=5)
        ax.text(2.35, row.order, f"{row.direction_consistency}; FDR p={fmt_p(row.fdr_p)}", va="center", fontsize=7, color=color)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(data["label"])
    ax.set_xlabel("PFCI difference vs NW")
    ax.set_xlim(-0.2, 3.25)
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax.text(0.01, 0.96, "Epoch sampling", transform=ax.transAxes, color=COL["navy"], va="top", fontweight="bold")
    ax.text(0.01, 0.11, "Artifact exclusion", transform=ax.transAxes, color=COL["teal"], va="bottom", fontweight="bold")
    savefig(fig, figdir / "Figure4_PFCI_robustness_validation_code_generated")


def figure5(out: Path) -> None:
    figdir = out / "figures" / "main"
    source = out / "source_data"
    main = pd.read_csv(out / "statistics" / "pfci_main_and_channel_pair_stats.csv")
    power = pd.read_csv(out / "statistics" / "spectral_power_primary_stats.csv")
    dec = pd.read_csv(out / "statistics" / "classification_fixed_score_permutation.csv")
    pfci = main.loc[main["label"] == "Main ROI-average"].iloc[0]
    power["source_type"] = "spectral_power"
    dec["source_type"] = "classification"
    pd.concat([power, dec], ignore_index=True).to_csv(source / "Figure5_source_data.csv", index=False)

    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    panel(ax, "A")
    ax.set_title("Corrected support: PFCI vs single power markers")
    rows = [{"label": "PFCI", "cohens_dz": pfci.cohens_dz, "fdr_p": pfci.fdr_p, "direction": pfci.direction_consistency, "kind": "PFCI"}]
    rows.extend(
        {
            "label": row.label,
            "cohens_dz": row.cohens_dz,
            "fdr_p": row.fdr_p,
            "direction": row.direction_consistency,
            "kind": "Power",
        }
        for _, row in power.iterrows()
    )
    df = pd.DataFrame(rows)
    df["support"] = -np.log10(df["fdr_p"].clip(lower=np.nextafter(0, 1)))
    df = df.sort_values("support")
    y = np.arange(len(df))
    colors = [COL["navy"] if kind == "PFCI" else COL["gray"] for kind in df["kind"]]
    sizes = 70 + 140 * (df["cohens_dz"].clip(lower=0) / max(0.1, df["cohens_dz"].clip(lower=0).max()))
    ax.hlines(y, 0, df["support"], color=COL["light"], lw=1.1)
    ax.scatter(df["support"], y, color=colors, s=sizes, zorder=3, alpha=0.95)
    ax.axvline(-np.log10(0.05), color=COL["gray"], lw=0.9, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("-log10(FDR p)")
    ax.set_xlim(-0.05, max(4.0, float(df["support"].max()) + 0.35))
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    for yi, (_, row) in zip(y, df.iterrows()):
        label_x = row.support + 0.16
        if abs(row.support - (-np.log10(0.05))) < 0.25:
            label_x += 0.22
        ax.text(label_x, yi, f"dz={row.cohens_dz:.2f}; {row.direction}", va="center", fontsize=7, color=COL["navy"] if row.kind == "PFCI" else COL["gray"])
    ax.text(-np.log10(0.05) + 0.05, -0.48, "FDR=0.05", va="bottom", ha="left", color=COL["gray"], fontsize=7)

    panel(ax2, "B")
    ax2.set_title("EEG-only power decoding is modest")
    x = np.arange(len(dec))
    width = 0.34
    ax2.bar(x - width / 2, dec["balanced_accuracy"], width, color=COL["navy"], label="Balanced accuracy")
    ax2.bar(x + width / 2, dec["auroc"], width, color=COL["teal"], label="AUROC")
    ax2.axhline(0.5, color=COL["gray"], lw=0.9, ls="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["PreLate\nvs NW", "FoG\nvs NW"])
    ax2.set_ylabel("Performance")
    ax2.set_ylim(0.45, 0.68)
    ax2.legend(frameon=False, loc="upper left")
    for i, row in dec.iterrows():
        ax2.text(i - width / 2, row.balanced_accuracy + 0.012, f"p={fmt_p(row.p_balanced_accuracy)}", ha="center", va="bottom", fontsize=6, color=COL["navy"], rotation=90)
        ax2.text(i + width / 2, row.auroc + 0.012, f"p={fmt_p(row.p_auroc)}", ha="center", va="bottom", fontsize=6, color=COL["teal"], rotation=90)
    savefig(fig, figdir / "Figure5_PFCI_vs_spectral_power_and_decoding_code_generated")


def generate(results: str | Path) -> None:
    out = Path(results)
    style()
    figure2(out)
    figure3(out)
    figure4(out)
    figure5(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    generate(args.results)
    print(f"manuscript figures regenerated from CSVs: {args.results}", flush=True)


if __name__ == "__main__":
    main()
