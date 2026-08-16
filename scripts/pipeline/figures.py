"""Code-generated PFCI figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

from config import COL, PFCI_COMPONENTS



# Figures are intentionally built from CSV files already written by the
# pipeline. This keeps plotting separate from feature/statistical computation.
def style() -> None:
    """Apply common matplotlib settings for generated figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 10,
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
    """Save a figure in the three manuscript-friendly formats."""
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(path.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure1(out: Path) -> None:
    """Generate the study-design/PFCI-definition figure and its source data."""
    source = out / "source_data"
    figdir = out / "figures" / "main"

    # The source-data CSV stores the exact summary values used in the figure.
    audit = pd.read_csv(out / "audit" / "recording_audit.csv")
    overall = pd.read_csv(source / "Table0_overall_dataset_summary.csv").iloc[0].to_dict()
    rows = [
        {"panel": "A", "metric": key, "value": val}
        for key, val in overall.items()
        if key in ["participants", "recordings", "tasks", "fog_events", "fog_duration_min"]
    ]
    rows.extend(
        {
            "panel": "D",
            "metric": component["component"],
            "value": component["label"],
        }
        for component in PFCI_COMPONENTS
    )
    pd.DataFrame(rows).to_csv(source / "Figure1_source_data.csv", index=False)

    # Figure 1 is schematic: it summarizes the dataset, event windows, ROI
    # families, and the PFCI component definition.
    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.42, 0.58], width_ratios=[0.38, 0.62])
    axs = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax in axs:
        ax.axis("off")

    ax = axs[0]
    ax.text(-0.05, 1.02, "A", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax.text(0.08, 0.96, "Study dataset", fontweight="bold", fontsize=11, transform=ax.transAxes)
    items = [
        ("Participants", overall["participants"]),
        ("Recordings", overall["recordings"]),
        ("Walking tasks", overall["tasks"]),
        ("FoG events", overall["fog_events"]),
        ("FoG duration (min)", overall["fog_duration_min"]),
    ]
    for i, (label, val) in enumerate(items):
        y = 0.78 - i * 0.16
        ax.text(0.08, y, f"{val:.1f}" if "duration" in label else f"{int(val)}", color=COL["navy"], fontsize=16, fontweight="bold", va="center", transform=ax.transAxes)
        ax.text(0.42, y, label, fontsize=8, va="center", transform=ax.transAxes)
        ax.plot([0.05, 0.9], [y - 0.07, y - 0.07], color=COL["light_gray"], lw=0.8, transform=ax.transAxes)

    ax = axs[1]
    ax.text(-0.03, 1.02, "B", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax.text(0.06, 0.96, "Event-aligned windows", fontweight="bold", fontsize=11, transform=ax.transAxes)

    def tx(t: float) -> float:
        return 0.08 + (t + 5) / 5 * 0.84

    ax.plot([0.08, 0.92], [0.28, 0.28], color=COL["black"], lw=1, transform=ax.transAxes)
    for t, label in [(-5, "-5"), (-3, "-3"), (-2, "-2"), (-0.5, "-0.5"), (0, "0")]:
        ax.plot([tx(t), tx(t)], [0.25, 0.31], color=COL["black"], lw=1, transform=ax.transAxes)
        ax.text(tx(t), 0.18, label, ha="center", fontsize=7, transform=ax.transAxes)
    for start, end, label, color, y in [
        (-5, -2, "PreEarly\n-5 to -2 s", COL["gray"], 0.42),
        (-3, 0, "PreWide\n-3 to 0 s", COL["teal"], 0.76),
        (-2, 0, "PreLate\n-2 to 0 s", COL["navy"], 0.62),
        (-2, -0.5, "PreControl\n-2 to -0.5 s", COL["teal"], 0.50),
    ]:
        ax.plot([tx(start), tx(end)], [y, y], color=color, lw=2, marker="o", ms=3, transform=ax.transAxes)
        ax.text((tx(start) + tx(end)) / 2, y + 0.055, label, ha="center", fontsize=7, color=color, transform=ax.transAxes)
    ax.text(tx(0), 0.88, "FoG onset", color=COL["gray"], ha="center", fontsize=8, fontweight="bold", transform=ax.transAxes)

    ax = axs[2]
    ax.text(-0.05, 1.02, "C", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax.text(0.06, 0.96, "EEG ROIs and wPLI features", fontweight="bold", fontsize=10, transform=ax.transAxes)
    ax.add_patch(patches.Ellipse((0.27, 0.52), 0.35, 0.62, fill=False, lw=1, edgecolor=COL["gray"], transform=ax.transAxes))
    for roi, y, color in [
        ("frontal", 0.70, COL["navy"]),
        ("fronto_central", 0.58, COL["teal"]),
        ("central_motor", 0.46, COL["gray"]),
        ("parietal", 0.34, COL["navy"]),
        ("occipital", 0.24, COL["gray"]),
    ]:
        for x in np.linspace(0.18, 0.36, 4):
            ax.plot(x, y, "o", ms=3, color=color, transform=ax.transAxes)
    ax.plot([0.54, 0.70, 0.70], [0.55, 0.55, 0.43], color=COL["navy"], lw=1.8, transform=ax.transAxes)
    ax.scatter([0.54, 0.70, 0.70], [0.55, 0.55, 0.43], s=40, c=[COL["navy"], COL["teal"], COL["gray"]], transform=ax.transAxes, zorder=3)
    ax.text(0.52, 0.72, "low-beta wPLI\nF-FC, FC-M, global", color=COL["navy"], fontsize=8, transform=ax.transAxes)
    ax.text(0.52, 0.30, "alpha wPLI\nF-FC, P-O", color=COL["teal"], fontsize=8, transform=ax.transAxes)

    ax = axs[3]
    ax.text(-0.05, 1.02, "D", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax.text(0.04, 0.96, "Pre-FoG Connectivity Index (PFCI)", fontweight="bold", fontsize=10, transform=ax.transAxes)
    ax.text(0.04, 0.87, "Mean of five NW-standardized wPLI components", fontsize=8, transform=ax.transAxes)
    for i, component in enumerate(PFCI_COMPONENTS, 1):
        y = 0.75 - (i - 1) * 0.12
        color = COL["navy"] if component["band"] == "low_beta" else COL["teal"]
        ax.text(0.05, y, str(i), color="white", ha="center", va="center", fontsize=7, bbox=dict(boxstyle="circle,pad=.25", fc=color, ec="none"), transform=ax.transAxes)
        ax.text(0.11, y, component["label"], fontsize=7, va="center", transform=ax.transAxes)
    ax.text(0.08, 0.12, "PFCI = mean(z1, z2, z3, z4, z5)", fontsize=13, color=COL["navy"], fontweight="bold", transform=ax.transAxes)
    ax.text(0.08, 0.04, "z = (epoch value - NW mean) / NW SD", fontsize=8, transform=ax.transAxes)
    savefig(fig, figdir / "Figure1_study_design_and_PFCI_definition_code_generated")


def figures(out: Path) -> None:
    """Generate all code-produced main and supplementary figures."""
    style()
    figure1(out)
    source = out / "source_data"
    figdir = out / "figures" / "main"
    supp = out / "figures" / "supplementary"

    # Each figure block follows the same pattern:
    # 1. read generated CSVs;
    # 2. write per-figure source data;
    # 3. draw the figure;
    # 4. save PNG, PDF, and SVG.

    # Figure 2: primary PFCI effect and channel-pair validation.
    main = pd.read_csv(out / "statistics" / "pfci_main_and_channel_pair_stats.csv")
    roi = pd.read_csv(out / "features" / "pfci_epoch_main_roi_average_cap10.csv")
    cp_path = out / "features" / "pfci_epoch_channel_pair_cap10.csv"
    cp = pd.read_csv(cp_path) if cp_path.exists() else pd.DataFrame()
    fig2_src = []
    for name, df in [("ROI-average", roi), ("Channel-pair", cp)]:
        if not df.empty:
            rec = df.groupby(["recording_id", "state"])["PFCI"].mean().reset_index()
            rec["analysis"] = name
            fig2_src.append(rec)
    main.assign(source_type="statistics").to_csv(source / "Figure2_source_data.csv", index=False)
    if fig2_src:
        pd.concat(fig2_src, ignore_index=True).to_csv(source / "Figure2_recording_means_source_data.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, df, stat_label, color, title, panel in [
        (axes[0], roi, "Main ROI-average", COL["navy"], "ROI-average wPLI", "A"),
        (axes[1], cp, "Channel-pair", COL["teal"], "Channel-pair wPLI", "B"),
    ]:
        ax.text(-0.12, 1.05, panel, fontweight="bold", fontsize=14, transform=ax.transAxes)
        ax.set_title(title, pad=8)
        if not df.empty:
            for _, rec_df in df.groupby("recording_id"):
                if {"NW", "PreLate"}.issubset(set(rec_df["state"])):
                    vals = [
                        rec_df.loc[rec_df["state"] == "NW", "PFCI"].mean(),
                        rec_df.loc[rec_df["state"] == "PreLate", "PFCI"].mean(),
                    ]
                    ax.plot([0, 1], vals, color=COL["light_gray"], lw=0.8, zorder=1)
                    ax.scatter([0, 1], vals, s=18, facecolor="white", edgecolor=COL["black"], lw=0.6, zorder=2)
            recmeans = df.groupby(["recording_id", "state"])["PFCI"].mean().unstack()
            means = [recmeans["NW"].mean(), recmeans["PreLate"].mean()]
            cis = [
                1.96 * recmeans["NW"].std(ddof=1) / np.sqrt(recmeans["NW"].count()),
                1.96 * recmeans["PreLate"].std(ddof=1) / np.sqrt(recmeans["PreLate"].count()),
            ]
            ax.errorbar([0, 1], means, yerr=cis, fmt="o-", color=color, ms=6, lw=2, capsize=4, zorder=3)
            stat_rows = main.loc[main["label"] == stat_label]
            if not stat_rows.empty:
                st = stat_rows.iloc[0]
                ax.text(
                    0.03,
                    0.95,
                    f"d={st.mean_diff:.2f}\n95% CI [{st.ci_low:.2f}, {st.ci_high:.2f}]\nFDR p={st.fdr_p:.4f}\n{int(st.direction_positive)}/{int(st.direction_total)} recordings",
                    va="top",
                    ha="left",
                    fontsize=8,
                    bbox=dict(boxstyle="round,pad=.25", fc="white", ec=COL["light_gray"]),
                    transform=ax.transAxes,
                )
        ax.axhline(0, color=COL["gray"], lw=0.8, ls=":")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["NW", "Pre-FoG\n(-2 to 0 s)"])
        ax.set_ylabel("PFCI (z)")
        ax.grid(axis="y", color=COL["light_gray"], lw=0.5)
    savefig(fig, figdir / "Figure2_PFCI_main_effect_and_channel_pair_validation_code_generated")

    # Figure 3: temporal specificity across alternative pre-FoG windows.
    win = pd.read_csv(out / "statistics" / "pfci_window_sensitivity_stats.csv")
    prof = pd.read_csv(out / "statistics" / "pfci_window_profile_summary.csv")
    pd.concat([win.assign(source_type="window_stats"), prof.assign(source_type="window_profile")], ignore_index=True).to_csv(
        source / "Figure3_source_data.csv", index=False
    )
    order = ["-5 to -2 s", "-3 to 0 s", "-2 to 0 s", "-2 to -0.5 s"]
    win["order"] = win["label"].map({label: i for i, label in enumerate(order)})
    win = win.sort_values("order")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.text(-0.15, 1.05, "A", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax.set_title("Temporal specificity across pre-FoG windows")
    y = np.arange(len(win))[::-1]
    colors = [COL["gray"], COL["teal"], COL["navy"], COL["teal"]]
    for yi, (_, row), color in zip(y, win.iterrows(), colors):
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, capsize=3, ms=5)
        ax.text(2.10, yi, f"d={row.mean_diff:.3f}\n[{row.ci_low:.3f}, {row.ci_high:.3f}]", va="center", fontsize=7, color=color)
        ax.text(2.78, yi, f"p={row.wilcoxon_p:.3g}", va="center", fontsize=7)
        ax.text(3.25, yi, f"{int(row.direction_positive)}/{int(row.direction_total)}", va="center", fontsize=7)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(win["label"])
    ax.set_xlabel("PFCI difference vs NW")
    ax.set_xlim(-0.15, 3.55)
    ax.grid(axis="x", color=COL["light_gray"], lw=0.5)
    ax = axes[1]
    ax.text(-0.12, 1.05, "B", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax.set_title("Window-resolved profile")
    prof = prof.sort_values("time_mid_sec")
    ax.plot(prof["time_mid_sec"], prof["mean_diff"], "-o", color=COL["navy"], lw=2, ms=5)
    ax.fill_between(prof["time_mid_sec"], prof["ci_low"], prof["ci_high"], color=COL["navy"], alpha=0.18, lw=0)
    ax.axhline(0, color=COL["gray"], lw=0.8, ls=":")
    ax.axvline(0, color=COL["gray"], lw=1, ls="--")
    ax.set_xlabel("Time relative to FoG onset (s)")
    ax.set_ylabel("PFCI difference vs NW")
    ax.grid(axis="y", color=COL["light_gray"], lw=0.5)
    savefig(fig, figdir / "Figure3_temporal_specificity_of_PFCI_code_generated")

    # Figure 4: robustness to epoch sampling and artifact exclusion choices.
    samp = pd.read_csv(out / "statistics" / "pfci_sampling_sensitivity_stats.csv")
    art = pd.read_csv(out / "statistics" / "pfci_artifact_exclusion_stats.csv")
    robustness_rows = []
    for df, group in [(main, "Main analyses"), (samp, "Sampling sensitivity"), (art, "Artifact exclusion")]:
        for _, row in df.iterrows():
            data = row.to_dict()
            data["group"] = group
            robustness_rows.append(data)
    rob = pd.DataFrame(robustness_rows)
    rob.to_csv(source / "Figure4_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1.45, 0.85]})
    ax.text(-0.18, 1.05, "A", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax2.text(-0.15, 1.05, "B", fontweight="bold", fontsize=14, transform=ax2.transAxes)
    ax.set_title("PFCI robustness validation")
    ax2.set_title("Statistical support")
    y = np.arange(len(rob))[::-1]
    cmap = {"Main analyses": COL["navy"], "Sampling sensitivity": COL["teal"], "Artifact exclusion": COL["gray"]}
    for yi, (_, row) in zip(y, rob.iterrows()):
        color = cmap[row.group]
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, capsize=3, ms=5)
        ax.text(2.85, yi, f"{row.mean_diff:.2f}\n[{row.ci_low:.2f},{row.ci_high:.2f}]", va="center", ha="right", fontsize=7, color=color)
        ax2.scatter(0.05, yi, s=40, color=color)
        ax2.text(0.14, yi, f"{int(row.direction_positive)}/{int(row.direction_total)}", va="center", fontsize=8)
        ax2.text(0.55, yi, f"FDR p={row.fdr_p:.3g}", va="center", fontsize=8)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(rob["label"])
    ax.set_xlabel("PFCI difference vs NW")
    ax.set_xlim(-0.15, 3.05)
    ax.grid(axis="x", color=COL["light_gray"], lw=0.5)
    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-1, len(rob))
    savefig(fig, figdir / "Figure4_PFCI_robustness_validation_code_generated")

    # Figure 5: contrast PFCI with spectral power and optional power decoding.
    power = pd.read_csv(out / "statistics" / "spectral_power_primary_stats.csv")
    dec_path = out / "statistics" / "classification_fixed_score_permutation.csv"
    dec = pd.read_csv(dec_path) if dec_path.exists() else pd.DataFrame()
    pd.concat([power.assign(source_type="power_stats"), dec.assign(source_type="decoding")], ignore_index=True).to_csv(
        source / "Figure5_source_data.csv", index=False
    )
    pfci = main.query("label == 'Main ROI-average'").iloc[0]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax.text(-0.14, 1.05, "A", fontweight="bold", fontsize=14, transform=ax.transAxes)
    ax2.text(-0.14, 1.05, "B", fontweight="bold", fontsize=14, transform=ax2.transAxes)
    ax.set_title("Effect sizes: PFCI vs spectral power")
    eff = [{"label": "PFCI", "dz": pfci.cohens_dz, "dir": pfci.direction_consistency, "color": COL["navy"]}]
    eff.extend(
        {"label": row.label, "dz": row.cohens_dz, "dir": row.direction_consistency, "color": COL["gray"]}
        for _, row in power.iterrows()
    )
    edf = pd.DataFrame(eff).sort_values("dz")
    ax.barh(range(len(edf)), edf["dz"], color=edf["color"], height=0.5)
    ax.set_yticks(range(len(edf)))
    ax.set_yticklabels(edf["label"])
    ax.set_xlabel("Cohen's dz")
    ax.grid(axis="x", color=COL["light_gray"], lw=0.5)
    for i, (_, row) in enumerate(edf.iterrows()):
        ax.text(row.dz + 0.03, i, f"{row.dz:.2f}; {row.dir}", va="center", fontsize=7, color=row.color)
    ax2.set_title("EEG power decoding (LOSO)")
    if not dec.empty:
        x = np.arange(len(dec))
        width = 0.35
        ax2.bar(x - width / 2, dec["balanced_accuracy"], width, color=COL["navy"], label="Balanced acc.")
        ax2.bar(x + width / 2, dec["auroc"], width, color=COL["teal"], label="AUROC")
        ax2.axhline(0.5, color=COL["gray"], ls="--", lw=0.8)
        ax2.set_ylim(0.45, max(0.72, float(dec[["balanced_accuracy", "auroc"]].max().max()) + 0.04))
        ax2.set_xticks(x)
        ax2.set_xticklabels([task.replace("_", "\n") for task in dec["task"]])
        ax2.set_ylabel("Performance")
        ax2.legend(frameon=False)
    savefig(fig, figdir / "Figure5_PFCI_vs_spectral_power_and_decoding_code_generated")

    # Supplementary figures expose component, power, decoding, and dataset
    # distribution details behind the main analysis.
    comp = pd.read_csv(out / "statistics" / "pfci_component_stats.csv")
    comp.to_csv(source / "FigureS1_source_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.set_title("Component-level wPLI effects vs NW")
    y = np.arange(len(comp))[::-1]
    for yi, (_, row) in zip(y, comp.iterrows()):
        color = COL["navy"] if "low-beta" in row.label else COL["teal"]
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=color, capsize=3)
        ax.text(0.29, yi, f"d={row.mean_diff:.3f}; FDR p={row.fdr_p:.3g}; {row.direction_consistency}", va="center", fontsize=7, color=color)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(comp["label"])
    ax.set_xlabel("Mean difference (Pre-FoG - NW)")
    ax.set_xlim(-0.02, 0.48)
    ax.grid(axis="x", color=COL["light_gray"], lw=0.5)
    savefig(fig, supp / "FigureS1_component_level_wPLI_effects_code_generated")

    power.to_csv(source / "FigureS2_source_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.set_title("Primary spectral power effects relative to NW")
    y = np.arange(len(power))[::-1]
    for yi, (_, row) in zip(y, power.iterrows()):
        ax.errorbar(row.mean_diff, yi, xerr=[[row.mean_diff - row.ci_low], [row.ci_high - row.mean_diff]], fmt="o", color=COL["gray"], capsize=3)
        ax.text(0.18, yi, f"d={row.mean_diff:.3f}; dz={row.cohens_dz:.2f}; p={row.wilcoxon_p:.3g}; {row.direction_consistency}", va="center", fontsize=7)
    ax.axvline(0, color=COL["black"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(power["label"])
    ax.set_xlabel("Mean difference (relative power)")
    ax.set_xlim(-0.05, 0.35)
    ax.grid(axis="x", color=COL["light_gray"], lw=0.5)
    savefig(fig, supp / "FigureS2_primary_spectral_power_effects_code_generated")

    null_path = out / "statistics" / "classification_fixed_score_permutation_null.csv"
    if dec_path.exists() and null_path.exists():
        null = pd.read_csv(null_path)
        pd.concat([dec.assign(source_type="observed"), null.assign(source_type="null")], ignore_index=True).to_csv(
            source / "FigureS3_source_data.csv", index=False
        )
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.8))
        for i, task_name in enumerate(["PreLate_vs_NW", "FoG_vs_NW"]):
            for j, metric in enumerate(["balanced_accuracy", "auroc"]):
                ax = axes[i, j]
                nd = null[(null["task"] == task_name) & (null["metric"] == metric)]
                if nd.empty:
                    continue
                observed = float(nd["observed"].iloc[0])
                ax.hist(nd["value"].dropna(), bins=30, color=COL["light_gray"], edgecolor="white")
                ax.axvline(0.5, color=COL["gray"], ls="--", lw=0.8)
                ax.axvline(observed, color=COL["teal"], lw=1.8)
                pval = dec.loc[dec["task"] == task_name, f"p_{metric}"].iloc[0]
                ax.set_title(f"{task_name.replace('_', ' ')}\n{metric}; obs={observed:.3f}; p={pval:.3g}", fontsize=8)
        savefig(fig, supp / "FigureS3_power_decoding_permutation_code_generated")

    audit = pd.read_csv(out / "audit" / "recording_audit.csv")
    audit.to_csv(source / "FigureS4_source_data.csv", index=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))
    data = audit.sort_values("n_fog_events")
    ax.barh(data["recording_id"], data["n_fog_events"], color=COL["navy"])
    ax.set_xlabel("FoG events")
    ax.set_ylabel("Recording ID")
    ax.set_title("FoG event count")
    data2 = audit.sort_values("fog_ratio")
    ax2.barh(data2["recording_id"], data2["fog_ratio"] * 100, color=COL["teal"])
    ax2.set_xlabel("FoG proportion (%)")
    ax2.set_title("FoG proportion by recording")
    savefig(fig, supp / "FigureS4_recording_level_dataset_distribution_code_generated")
