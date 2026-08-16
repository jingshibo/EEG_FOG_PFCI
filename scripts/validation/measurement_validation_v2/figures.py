"""Code-generated figures for PFCI v2 measurement validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import COL, STATE_LABELS
from .stats import fmt_p, support_score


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

def figure1(out: Path, source_results: Path) -> None:
    audit = pd.read_csv(source_results / "audit" / "recording_audit.csv")
    primary = pd.read_csv(out / "statistics" / "pfci_v2_primary_stats.csv")
    rec = pd.read_csv(out / "source_data" / "FigureV2_1_recording_diffs.csv")
    source = out / "source_data"
    figdir = out / "figures" / "main"
    summary = {
        "participants": audit["subject_id"].nunique(),
        "recordings": audit["recording_id"].nunique(),
        "tasks": int(audit["n_tasks"].sum()),
        "fog_events": int(audit["n_fog_events"].sum()),
        "fog_duration_min": float(audit["fog_duration_sec"].sum() / 60),
    }
    pd.DataFrame([summary]).to_csv(source / "FigureV2_1_dataset_summary.csv", index=False)
    stat = primary.iloc[0]

    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.2], width_ratios=[0.9, 1.1], hspace=0.38, wspace=0.35)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])
    for ax in [ax0, ax1]:
        ax.axis("off")
    ax0.text(-0.08, 1.04, "A", transform=ax0.transAxes, fontsize=12, fontweight="bold")
    ax0.text(0.02, 0.94, "Public filtered FoG EEG dataset", transform=ax0.transAxes, fontweight="bold", fontsize=10)
    for i, (label, value) in enumerate(
        [
            ("Participants", summary["participants"]),
            ("Recordings", summary["recordings"]),
            ("Walking tasks", summary["tasks"]),
            ("FoG events", summary["fog_events"]),
            ("FoG duration, min", summary["fog_duration_min"]),
        ]
    ):
        y = 0.75 - i * 0.15
        text = f"{value:.1f}" if isinstance(value, float) else f"{value}"
        ax0.text(0.03, y, text, transform=ax0.transAxes, color=COL["navy"], fontsize=14, fontweight="bold", va="center")
        ax0.text(0.32, y, label, transform=ax0.transAxes, va="center")

    ax1.text(-0.08, 1.04, "B", transform=ax1.transAxes, fontsize=12, fontweight="bold")
    ax1.text(0.02, 0.94, "PFCI v2 scoring rule", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    text = (
        "Five predefined wPLI components\n"
        "alpha: F-FC, P-O\n"
        "low-beta: global, F-FC, FC-M\n\n"
        "Within-recording robust NW baseline:\n"
        "z = clip((epoch - medianNW) / MADNW, -5, 5)\n"
        "PFCI v2 = mean(z1...z5)"
    )
    ax1.text(0.02, 0.76, text, transform=ax1.transAxes, va="top", linespacing=1.35)

    ax2.text(-0.04, 1.04, "C", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Late pre-FoG PFCI elevation is consistent across recordings")
    ordered = rec.sort_values("diff")
    y = np.arange(len(ordered))
    ax2.hlines(y, 0, ordered["diff"], color=COL["light"], lw=1.1)
    ax2.scatter(ordered["diff"], y, color=COL["navy"], s=26, zorder=3)
    ax2.axvline(0, color=COL["black"], lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(ordered["recording_id"])
    ax2.set_xlabel("PFCI v2 difference: Pre-FoG - NW")
    ax2.set_ylabel("Recording")
    ax2.grid(axis="x", color=COL["light"], lw=0.5)
    ax2.text(
        0.02,
        0.96,
        f"mean d={stat.mean_diff:.2f}; median d={stat.median_diff:.2f}\n"
        f"95% CI [{stat.ci_low:.2f}, {stat.ci_high:.2f}]\n"
        f"Wilcoxon p={fmt_p(stat.wilcoxon_p)}; sign p={fmt_p(stat.sign_p)}; {stat.direction_consistency}",
        transform=ax2.transAxes,
        va="top",
        bbox=dict(boxstyle="round,pad=.25", fc="white", ec=COL["light"]),
    )
    savefig(fig, figdir / "FigureV2_1_PFCI_measurement_definition_and_primary_effect")

def figure2(out: Path) -> None:
    source = out / "source_data"
    figdir = out / "figures" / "main"
    window = pd.read_csv(out / "statistics" / "pfci_v2_state_specificity_stats.csv")
    rec = pd.read_csv(out / "source_data" / "FigureV2_2_state_recording_diffs.csv")
    order = ["PreEarly", "PreWide", "PreLate", "PreControl", "FoG", "Post"]
    window["order"] = window["state"].map({s: i for i, s in enumerate(order)})
    window = window.sort_values("order")
    window.to_csv(source / "FigureV2_2_state_stats_source_data.csv", index=False)

    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax.text(-0.12, 1.06, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Temporal specificity and negative controls")
    y = np.arange(len(window))[::-1]
    for yi, (_, row) in zip(y, window.iterrows()):
        color = COL["navy"] if row["fdr_p"] < 0.05 else COL["gray"]
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, ms=5, capsize=3)
        ax.text(2.35, yi, f"FDR p={fmt_p(row.fdr_p)}; {row.direction_consistency}", va="center", fontsize=7, color=color)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([STATE_LABELS[s] for s in window["state"]])
    ax.set_xlabel("PFCI v2 difference vs NW")
    ax.set_xlim(-0.55, 3.1)
    ax.grid(axis="x", color=COL["light"], lw=0.5)

    ax2.text(-0.12, 1.06, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Recording-level distributions")
    states = ["PreEarly", "PreLate", "PreControl", "FoG", "Post"]
    data = [rec.loc[rec["state"] == s, "diff"].dropna().to_numpy() for s in states]
    parts = ax2.violinplot(data, positions=np.arange(len(states)), showmeans=False, showmedians=True, widths=0.65)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(COL["navy"] if states[i] in ["PreLate", "PreControl"] else COL["gray"])
        body.set_edgecolor("none")
        body.set_alpha(0.25)
    parts["cmedians"].set_color(COL["black"])
    for i, vals in enumerate(data):
        ax2.scatter(np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)), vals, s=14, facecolor="white", edgecolor=COL["black"], lw=0.4, zorder=3)
    ax2.axhline(0, color=COL["gray"], lw=0.8, ls=":")
    ax2.set_xticks(np.arange(len(states)))
    ax2.set_xticklabels(["Early", "Late", "Control", "FoG", "Post"], rotation=30, ha="right")
    ax2.set_ylabel("Recording difference vs NW")
    ax2.grid(axis="y", color=COL["light"], lw=0.5)
    savefig(fig, figdir / "FigureV2_2_temporal_specificity_and_controls")

def figure3(out: Path) -> None:
    source = out / "source_data"
    figdir = out / "figures" / "main"
    validation = pd.read_csv(out / "statistics" / "pfci_v2_validation_matrix.csv")
    loo = pd.read_csv(out / "statistics" / "pfci_v2_leave_one_recording_out.csv")
    channel = pd.read_csv(out / "source_data" / "FigureV2_3_channel_pair_recording_diffs.csv")
    validation.to_csv(source / "FigureV2_3_validation_matrix_source_data.csv", index=False)
    loo.to_csv(source / "FigureV2_3_leave_one_out_source_data.csv", index=False)

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.1, 0.9], hspace=0.48, wspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])
    ax.text(-0.16, 1.04, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Validation matrix")
    plot_rows = validation[
        validation["validation_label"].isin(
            [
                "Primary late pre-FoG",
                "Onset-contamination control",
                "Early pre-FoG negative control",
                "Channel-pair validation",
                "Sampling: Cap 5",
                "Sampling: Cap 10",
                "Sampling: Cap 20",
                "Sampling: All epochs",
                "Remove high EMG",
                "Remove high ACC/Gyro",
                "Residualized EMG + ACC/Gyro",
            ]
        )
    ].copy()
    plot_rows["order"] = np.arange(len(plot_rows))[::-1]
    for _, row in plot_rows.iterrows():
        color = COL["gray"]
        if row["category"] in ["Primary", "Temporal specificity", "Connectivity validation"]:
            color = COL["navy"]
        if row["category"] == "Artifact control":
            color = COL["teal"]
        ax.errorbar(row.mean_diff, row.order, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, ms=5, capsize=3)
        ax.text(1.85, row.order, f"{row.direction_consistency}; FDR p={fmt_p(row.fdr_p)}", va="center", fontsize=7, color=color)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(plot_rows["order"])
    ax.set_yticklabels(plot_rows["validation_label"])
    ax.set_xlabel("PFCI v2 difference vs NW")
    ax.set_xlim(-0.45, 2.7)
    ax.grid(axis="x", color=COL["light"], lw=0.5)

    ax2.text(-0.16, 1.06, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("Leave-one-recording-out")
    y = np.arange(len(loo))
    ax2.scatter(loo["mean_diff"], y, color=COL["navy"], s=18)
    ax2.hlines(y, loo["ci_low"], loo["ci_high"], color=COL["navy"], lw=1.0)
    ax2.axvline(0, color=COL["black"], lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(loo["excluded_recording"], fontsize=6)
    ax2.set_xlabel("Mean difference")
    ax2.grid(axis="x", color=COL["light"], lw=0.5)

    ax3.text(-0.16, 1.06, "C", transform=ax3.transAxes, fontsize=12, fontweight="bold")
    ax3.set_title("Channel-pair validation")
    ordered = channel.sort_values("diff")
    y = np.arange(len(ordered))
    ax3.hlines(y, 0, ordered["diff"], color=COL["light"], lw=1.0)
    ax3.scatter(ordered["diff"], y, color=COL["teal"], s=20)
    ax3.axvline(0, color=COL["black"], lw=0.8)
    ax3.set_yticks(y)
    ax3.set_yticklabels(ordered["recording_id"], fontsize=6)
    ax3.set_xlabel("Pre-FoG - NW")
    ax3.grid(axis="x", color=COL["light"], lw=0.5)
    savefig(fig, figdir / "FigureV2_3_robustness_validation")

def figure4(out: Path, source_results: Path) -> None:
    source = out / "source_data"
    figdir = out / "figures" / "main"
    primary = pd.read_csv(out / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    power = pd.read_csv(source_results / "statistics" / "spectral_power_primary_stats.csv")
    dec = pd.read_csv(source_results / "statistics" / "classification_fixed_score_permutation.csv")
    rows = [
        {
            "label": "PFCI v2",
            "fdr_p": primary.fdr_p,
            "cohens_dz": primary.cohens_dz,
            "direction_consistency": primary.direction_consistency,
            "kind": "Connectivity",
        }
    ]
    rows.extend(
        {
            "label": row.label,
            "fdr_p": row.fdr_p,
            "cohens_dz": row.cohens_dz,
            "direction_consistency": row.direction_consistency,
            "kind": "Power",
        }
        for _, row in power.iterrows()
    )
    disc = pd.DataFrame(rows)
    disc["support_score"] = disc["fdr_p"].apply(support_score)
    disc.to_csv(source / "FigureV2_4_discriminant_validity_source_data.csv", index=False)
    dec.to_csv(source / "FigureV2_4_decoding_source_data.csv", index=False)

    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax.text(-0.12, 1.06, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.set_title("Discriminant validity against power markers")
    disc = disc.sort_values("support_score")
    y = np.arange(len(disc))
    colors = [COL["navy"] if k == "Connectivity" else COL["gray"] for k in disc["kind"]]
    sizes = 55 + 150 * disc["cohens_dz"].clip(lower=0) / max(0.1, disc["cohens_dz"].clip(lower=0).max())
    ax.hlines(y, 0, disc["support_score"], color=COL["light"], lw=1.1)
    ax.scatter(disc["support_score"], y, color=colors, s=sizes, zorder=3, alpha=0.95)
    ax.axvline(-np.log10(0.05), color=COL["gray"], ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(disc["label"])
    ax.set_xlabel("-log10(FDR p)")
    ax.set_xlim(-0.05, max(4.0, float(disc["support_score"].max()) + 0.4))
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    for yi, (_, row) in zip(y, disc.iterrows()):
        ax.text(row.support_score + 0.08, yi, f"dz={row.cohens_dz:.2f}; {row.direction_consistency}", va="center", fontsize=7, color=COL["navy"] if row.kind == "Connectivity" else COL["gray"])
    ax.text(-np.log10(0.05) + 0.05, -0.5, "FDR=0.05", color=COL["gray"], fontsize=7)

    ax2.text(-0.12, 1.06, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold")
    ax2.set_title("EEG-only power decoding remains modest")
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
    savefig(fig, figdir / "FigureV2_4_PFCI_vs_power_and_decoding")
