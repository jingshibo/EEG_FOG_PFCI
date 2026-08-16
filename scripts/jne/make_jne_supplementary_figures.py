#!/usr/bin/env python3
"""Build a unified supplementary figure set for the JNE PFCI manuscript.

This script reorganizes the existing supplementary analyses into Figure S1-S12
with the same visual language as the main JNE figures. Every panel is generated
from reproducible CSV outputs; no experimental values are hand-entered.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from make_jne_nature_grade_figures import (  # noqa: E402
    COL,
    ROI_LABEL,
    ROI_ORDER,
    STATE_LABEL,
    STATE_ORDER,
    clean,
    fmt_p,
    forest,
    panel,
    read,
    save_table,
    savefig,
    source,
    style,
    title,
    write_source,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--raw-eeg-results", default="results_pfci_raw")
    parser.add_argument("--jne-results", default="results_pfci_jne")
    parser.add_argument("--manuscript-dir", default="manuscript")
    return parser.parse_args()


def paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    filtered = Path(args.filtered_results)
    v2 = Path(args.v2_results)
    raw_eeg = Path(args.raw_eeg_results)
    jne = Path(args.jne_results)
    manuscript = Path(args.manuscript_dir)
    figdir = jne / "figures" / "supplementary"
    srcdir = jne / "source_data" / "jne_supplementary"
    for path in [figdir, srcdir, manuscript / "tables"]:
        path.mkdir(parents=True, exist_ok=True)
    return filtered, v2, raw_eeg, jne, manuscript, figdir, srcdir


def as_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def bar_values(ax: plt.Axes, x, values, color, width: float = 0.68) -> None:
    ax.bar(x, values, color=color, width=width)
    for xi, val in zip(x, values):
        if np.isfinite(float(val)):
            ax.text(xi, float(val) + max(values) * 0.025, f"{float(val):.2g}", ha="center", va="bottom", fontsize=5.6, color=COL["ink"])


def roi_matrix(stats: pd.DataFrame, band: str, value: str) -> pd.DataFrame:
    mat = pd.DataFrame(np.nan, index=ROI_ORDER, columns=ROI_ORDER)
    sub = stats[stats["band"].eq(band)]
    for _, row in sub.iterrows():
        a, b = row["roi_a"], row["roi_b"]
        if a in mat.index and b in mat.columns:
            val = float(row[value])
            mat.loc[a, b] = val
            mat.loc[b, a] = val
    return mat


def draw_heat(ax: plt.Axes, mat: pd.DataFrame, cmap, vmin, vmax, label: str) -> None:
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(mat.columns)), [ROI_LABEL.get(c, c) for c in mat.columns], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(mat.index)), [ROI_LABEL.get(i, i) for i in mat.index])
    ax.tick_params(length=0)
    ax.set_title(label, loc="left", pad=3, fontsize=7.4, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def fig_s1(filtered: Path, figdir: Path, srcdir: Path) -> None:
    rec = read(filtered / "audit" / "recording_audit.csv")
    task = read(filtered / "audit" / "task_audit.csv")
    events = read(filtered / "events" / "fog_events_from_raw.csv")
    rec = rec.sort_values("recording_id")

    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.42, hspace=0.52)
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "FoG duration by recording")
    ax.bar(rec["recording_id"], rec["fog_duration_sec"].astype(float) / 60, color=COL["magenta"], width=0.72)
    ax.set_ylabel("FoG duration (min)")
    ax.tick_params(axis="x", rotation=45)
    clean(ax, "y")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "FoG event count by recording")
    ax.bar(rec["recording_id"], rec["n_fog_events"].astype(float), color=COL["cyan"], width=0.72)
    ax.set_ylabel("FoG events")
    ax.tick_params(axis="x", rotation=45)
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Task-file format audit")
    fmt = task["format_detected"].value_counts().sort_index()
    ax.bar(fmt.index.astype(str), fmt.values, color=[COL["blue"], COL["orange"]][: len(fmt)], width=0.62)
    ax.set_ylabel("Task files")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "FoG event duration distribution")
    ax.hist(events["duration_sec"].astype(float), bins=28, color=COL["gray"], edgecolor=COL["white"], lw=0.35)
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("Events")
    clean(ax, "y")

    write_source(srcdir, "JNE_FigureS1", recording_audit=rec, task_audit=task, fog_events=events)
    savefig(fig, figdir / "JNE_FigureS1_dataset_distribution")


def fig_s2(filtered: Path, figdir: Path, srcdir: Path) -> None:
    epochs = read(filtered / "epochs" / "epoch_index_from_raw.csv")
    events = read(filtered / "events" / "fog_events_from_raw.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.46, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Epoch count by state")
    counts = epochs["state"].value_counts().reindex(["NW"] + STATE_ORDER).dropna()
    colors = [COL["gray"]] + [COL["cyan"], COL["cyan"], COL["magenta"], COL["magenta"], COL["orange"], COL["gray"]]
    ax.bar(counts.index, counts.values, color=colors[: len(counts)], width=0.65)
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("Epochs")
    clean(ax, "y")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Valid epochs by state")
    valid = epochs.groupby("state")["valid"].agg(total="count", valid=lambda x: int((x.astype(str).str.lower() == "true").sum())).reindex(["NW"] + STATE_ORDER).dropna()
    ax.bar(valid.index, valid["total"], color=COL["light"], width=0.65)
    ax.bar(valid.index, valid["valid"], color=COL["blue"], width=0.65)
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("Epochs")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Recording x state epoch matrix")
    mat = epochs.pivot_table(index="recording_id", columns="state", values="epoch_id", aggfunc="count", fill_value=0).reindex(columns=["NW"] + STATE_ORDER).fillna(0)
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=LinearSegmentedColormap.from_list("count", [COL["pale"], COL["cyan"]]))
    ax.set_yticks(np.arange(len(mat.index)), mat.index)
    ax.set_xticks(np.arange(len(mat.columns)), mat.columns, rotation=35, ha="right")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Epoch count", fontsize=6.4)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "FoG event validity flags")
    vals = [int(events["valid_for_pre_fog"].astype(str).str.lower().eq("true").sum()), int(events["valid_for_post_fog"].astype(str).str.lower().eq("true").sum())]
    ax.bar(["pre-FoG valid", "post-FoG valid"], vals, color=[COL["magenta"], COL["orange"]], width=0.58)
    ax.set_ylabel("Events")
    clean(ax, "y")

    write_source(srcdir, "JNE_FigureS2", epoch_index=epochs, fog_events=events, recording_state_epoch_matrix=mat.reset_index())
    savefig(fig, figdir / "JNE_FigureS2_event_epoch_audit")


def fig_s3(v2: Path, figdir: Path, srcdir: Path) -> None:
    comp = read(v2 / "statistics" / "pfci_v2_component_stats.csv")
    ablation = read(v2 / "statistics" / "pfci_v2_component_ablation_stats.csv")
    band = read(v2 / "statistics" / "pfci_v2_band_network_specificity_stats.csv")
    low = read(v2 / "statistics" / "pfci_v2_low_beta_sensitivity_stats.csv")
    fig = plt.figure(figsize=(7.2, 5.3))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.58, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "PFCI component effects")
    comp["color"] = comp["component"].map(lambda x: COL["blue"] if str(x).startswith("low_beta") else COL["cyan"])
    forest(ax, comp, "label", color_col="color", xlab="Component z-score difference", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Component ablation")
    ablation_plot = ablation.copy()
    ablation_label = {
        "Full PFCI v2": "Full PFCI",
        "leave out low_beta_global": "without beta global",
        "leave out low_beta_frontal_frontocentral": "without beta F-FC",
        "leave out low_beta_frontocentral_motor": "without beta FC-M",
        "leave out alpha_frontal_frontocentral": "without alpha F-FC",
        "leave out alpha_parieto_occipital": "without alpha P-O",
        "alpha-only": "alpha only",
        "low-beta-only": "low-beta only",
        "low-beta-global-only": "beta global only",
    }
    ablation_plot["plot_label"] = ablation_plot["label"].map(ablation_label).fillna(ablation_plot["label"].astype(str).str.replace("_", " ", regex=False))
    ablation_plot["color"] = ablation_plot["label"].map(lambda x: COL["magenta"] if "Full" in str(x) else COL["gray"])
    forest(ax, ablation_plot, "plot_label", color_col="color", xlab="Delta score vs NW", annotate=False)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Band-network specificity controls")
    band_label = {
        "theta_global": "theta global",
        "theta_frontal_frontocentral": "theta F-FC",
        "theta_frontocentral_motor": "theta FC-M",
        "alpha_frontocentral_motor_control": "alpha FC-M control",
        "low_beta_parieto_occipital_control": "low-beta P-O control",
    }
    band["plot_label"] = band["label"].map(band_label).fillna(band["label"].astype(str).str.replace("_", " ", regex=False))
    band["color"] = band["fdr_p"].astype(float).map(lambda x: COL["cyan"] if x < 0.05 else COL["gray"])
    forest(ax, band, "plot_label", color_col="color", xlab="Delta score vs NW", annotate=False)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Low-beta band sensitivity")
    low["color"] = [COL["magenta"], COL["cyan"], COL["cyan"]][: len(low)]
    forest(ax, low, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    write_source(srcdir, "JNE_FigureS3", component_stats=comp, component_ablation=ablation, band_network_specificity=band, low_beta_sensitivity=low)
    savefig(fig, figdir / "JNE_FigureS3_component_and_band_sensitivity")


def fig_s4(v2: Path, figdir: Path, srcdir: Path) -> None:
    roi = read(v2 / "statistics" / "pfci_v2_roi_pair_wpli_map_stats.csv")
    cmap = LinearSegmentedColormap.from_list("conn_div", [COL["blue"], COL["white"], COL["magenta"]])
    pmap = LinearSegmentedColormap.from_list("pmap", [COL["pale"], COL["magenta"]])
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.36, hspace=0.52)
    vmax = float(np.nanpercentile(np.abs(roi["mean_diff"].astype(float)), 96))

    axes = []
    for i, band in enumerate(["alpha", "low_beta"]):
        ax = fig.add_subplot(gs[0, i])
        panel(ax, "AB"[i])
        mat = roi_matrix(roi, band, "mean_diff")
        im = draw_heat(ax, mat, cmap, -vmax, vmax, f"{band.replace('_', '-')} mean difference")
        axes.append(ax)
    fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.045, pad=0.12).set_label("PreLate - NW wPLI", fontsize=6.4)

    axes = []
    for i, band in enumerate(["alpha", "low_beta"]):
        ax = fig.add_subplot(gs[1, i])
        panel(ax, "CD"[i])
        tmp = roi.copy()
        tmp["neglog_fdr"] = -np.log10(np.clip(tmp["fdr_p"].astype(float), 1e-12, 1))
        mat = roi_matrix(tmp, band, "neglog_fdr")
        im2 = draw_heat(ax, mat, pmap, 0, max(2.0, float(np.nanmax(mat.to_numpy()))), f"{band.replace('_', '-')} statistical support")
        axes.append(ax)
    fig.colorbar(im2, ax=axes, orientation="horizontal", fraction=0.045, pad=0.12).set_label("-log10(FDR p)", fontsize=6.4)

    write_source(srcdir, "JNE_FigureS4", roi_pair_wpli_map=roi)
    savefig(fig, figdir / "JNE_FigureS4_roi_pair_connectivity_maps")


def fig_s5(v2: Path, raw_eeg: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv")
    cp = read(v2 / "statistics" / "pfci_v2_channel_pair_stats.csv")
    metric = read(v2 / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv")
    jack = read(v2 / "statistics" / "pfci_v2_channel_jackknife_stats.csv")
    raw_cp = read(jne / "statistics" / "jne_raw_channel_pair_stats.csv")

    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.52, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "ROI-average vs channel-pair")
    impl = pd.concat([primary.assign(label="ROI-average", color=COL["blue"]), cp.assign(label="Channel-pair", color=COL["cyan"])], ignore_index=True, sort=False)
    forest(ax, impl, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Connectivity metric controls")
    metric["color"] = COL["cyan"]
    forest(ax, metric, "label", color_col="color", xlab="Delta score vs NW", annotate=False)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Leave-one-channel jackknife")
    ax.hist(jack["mean_diff"].astype(float), bins=12, color=COL["blue"], edgecolor=COL["white"], lw=0.35)
    ax.axvline(jack["mean_diff"].astype(float).min(), color=COL["magenta"], lw=1.4)
    ax.set_xlabel("Mean difference after channel removal")
    ax.set_ylabel("Channels")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Raw channel-pair validation")
    raw_plot = raw_cp[raw_cp["state"].isin(["PreLate", "PreControl"])].copy()
    raw_plot["label"] = raw_plot["variant"].str.replace("raw_", "", regex=False).str.replace("_", " ", regex=False) + " / " + raw_plot["state"].map({"PreLate": "-2:0", "PreControl": "-2:-0.5"})
    raw_plot["color"] = raw_plot["state"].map({"PreLate": COL["cyan"], "PreControl": COL["magenta"]})
    forest(ax, raw_plot, "label", color_col="color", xlab="Raw channel-pair Delta", annotate=False)

    write_source(srcdir, "JNE_FigureS5", primary_stats=primary, channel_pair=cp, connectivity_metric=metric, channel_jackknife=jack, raw_channel_pair=raw_cp)
    savefig(fig, figdir / "JNE_FigureS5_channel_pair_and_metric_controls")


def fig_s6(raw_eeg: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    raw = read(raw_eeg / "statistics" / "pfci_raw_preprocessing_sensitivity_stats.csv")
    align = read(raw_eeg / "audit" / "raw_filtered_alignment_audit.csv")
    concord = read(jne / "statistics" / "jne_raw_filtered_concordance_stats.csv")
    pairs = read(jne / "statistics" / "jne_raw_filtered_recording_pairs.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.54, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Raw ROI preprocessing sensitivity")
    plot = raw[raw["state"].isin(["PreLate", "PreControl"])].copy()
    plot["label"] = plot["variant"].str.replace("raw_", "", regex=False).str.replace("_", " ", regex=False) + " / " + plot["state"].map({"PreLate": "-2:0", "PreControl": "-2:-0.5"})
    plot["color"] = plot["state"].map({"PreLate": COL["cyan"], "PreControl": COL["magenta"]})
    forest(ax, plot, "label", color_col="color", xlab="Raw ROI-average Delta", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Raw-filtered concordance")
    cplot = concord[concord["state"].eq("PreLate")].copy()
    cplot["label"] = cplot["variant"].str.replace("raw_", "", regex=False).str.replace("_", " ", regex=False)
    ax.barh(np.arange(len(cplot)), cplot["pearson_r"].astype(float), color=COL["blue"], height=0.55)
    ax.set_yticks(np.arange(len(cplot)), cplot["label"])
    ax.set_xlabel("Recording-level Pearson r")
    clean(ax, "x")

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Raw-filtered recording pairs")
    p = pairs[(pairs["variant"].eq("raw_io_emg_regressed")) & (pairs["state"].eq("PreLate"))]
    ax.scatter(p["filtered_diff"], p["raw_diff"], color=COL["cyan"], s=22, edgecolor=COL["white"], lw=0.40, alpha=0.88)
    lim = [min(p["filtered_diff"].min(), p["raw_diff"].min()) - 0.08, max(p["filtered_diff"].max(), p["raw_diff"].max()) + 0.08]
    ax.plot(lim, lim, color=COL["mid"], lw=0.8, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Filtered Delta")
    ax.set_ylabel("Raw Delta")
    clean(ax, "both")

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Raw-filtered alignment")
    ax.hist(align["span_error_samples"].astype(float), bins=20, color=COL["gray"], edgecolor=COL["white"], lw=0.35)
    ax.set_xlabel("Span error (samples)")
    ax.set_ylabel("Task files")
    clean(ax, "y")

    write_source(srcdir, "JNE_FigureS6", raw_preprocessing=raw, raw_filtered_alignment=align, raw_filtered_concordance=concord, raw_filtered_pairs=pairs)
    savefig(fig, figdir / "JNE_FigureS6_raw_eeg_preprocessing_validation")


def fig_s7(v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    sampling = read(v2 / "statistics" / "pfci_v2_sampling_stats.csv")
    nw = read(v2 / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv")
    loro = read(v2 / "statistics" / "pfci_v2_leave_one_recording_out.csv")
    loso = read(v2 / "statistics" / "pfci_v2_leave_one_subject_out.csv")
    cross = read(jne / "statistics" / "jne_cross_baseline_generalization_stats.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.52, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Epoch sampling")
    sampling["color"] = COL["cyan"]
    forest(ax, sampling, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "NW baseline sensitivity")
    keep = nw[nw["nw_margin_sec"].astype(float).isin([10, 15])].copy()
    keep["plot_label"] = keep["label"].str.replace("NW margin ", "", regex=False)
    keep["color"] = keep["nw_margin_sec"].astype(float).map(lambda x: COL["cyan"] if x == 10 else COL["orange"])
    forest(ax, keep, "plot_label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Influence diagnostics")
    ax.scatter(np.zeros(len(loro)) - 0.07, loro["mean_diff"], color=COL["blue"], s=15, alpha=0.72, edgecolor=COL["white"], lw=0.30)
    ax.scatter(np.ones(len(loso)) + 0.07, loso["mean_diff"], color=COL["cyan"], s=15, alpha=0.72, edgecolor=COL["white"], lw=0.30)
    ax.set_xticks([0, 1], ["leave-one-recording", "leave-one-subject"])
    ax.set_ylabel("Mean difference after exclusion")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "External baseline generalization")
    cross["label_plot"] = cross["label"].str.replace("_", " ", regex=False)
    cross["color"] = cross["label"].map(lambda x: COL["magenta"] if x == "within_recording_NW" else COL["cyan"])
    forest(ax, cross, "label_plot", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    write_source(srcdir, "JNE_FigureS7", sampling=sampling, nw_baseline=nw, leave_one_recording=loro, leave_one_subject=loso, cross_baseline=cross)
    savefig(fig, figdir / "JNE_FigureS7_sampling_baseline_influence")


def fig_s8(v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    art = read(v2 / "statistics" / "pfci_v2_artifact_stats.csv")
    dose = read(jne / "statistics" / "jne_artifact_dose_response_stats.csv")
    strat = read(jne / "statistics" / "jne_artifact_stratified_stats.csv")
    rel = read(jne / "statistics" / "jne_artifact_pfci_relationship_stats.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.52, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Artifact exclusion controls")
    art["color"] = COL["cyan"]
    forest(ax, art, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Artifact dose-response")
    colors = {"EMG RMS": COL["magenta"], "ACC/Gyro RMS": COL["orange"], "ECG RMS": COL["cyan"]}
    for metric, group in dose.groupby("artifact_label"):
        group = group.sort_values("exclude_top_percent")
        ax.plot(group["exclude_top_percent"], group["mean_diff"], color=colors.get(metric, COL["gray"]), marker="o", lw=1.6, ms=3.6, label=metric)
    ax.axhline(0, color=COL["mid"], lw=0.75)
    ax.set_xlabel("Top artifact epochs excluded (%)")
    ax.set_ylabel("Delta PFCI vs NW")
    ax.legend(frameon=False)
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Low/high artifact strata")
    strat["color"] = strat["artifact_stratum"].map({"low artifact half": COL["cyan"], "high artifact half": COL["orange"]})
    forest(ax, strat, "artifact_stratum", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Artifact-PFCI relationship")
    ax.bar(rel["artifact_metric"], rel["pearson_r"].astype(float), color=[COL["magenta"], COL["orange"], COL["cyan"]], width=0.58)
    ax.axhline(0, color=COL["mid"], lw=0.75)
    ax.set_ylabel("Pearson r")
    clean(ax, "y")

    write_source(srcdir, "JNE_FigureS8", artifact_stats=art, artifact_dose_response=dose, artifact_strata=strat, artifact_relationship=rel)
    savefig(fig, figdir / "JNE_FigureS8_artifact_controls")


def fig_s9(v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    match = read(v2 / "statistics" / "pfci_v2_artifact_matching_stats.csv")
    balance = read(v2 / "statistics" / "pfci_v2_artifact_matching_balance.csv")
    ecg = read(v2 / "statistics" / "pfci_v2_ecg_io_control_stats.csv")
    mixed = read(v2 / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    hier = read(jne / "statistics" / "jne_hierarchical_event_model_coefficients.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.55, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Artifact-matched contrast")
    match["color"] = COL["magenta"]
    forest(ax, match, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Matching balance")
    if "metric" in balance.columns and "standardized_mean_difference_after" in balance.columns:
        vals = balance["standardized_mean_difference_after"].astype(float)
        labels = balance["metric"]
    else:
        numeric_cols = [c for c in balance.columns if pd.api.types.is_numeric_dtype(balance[c])]
        vals = balance[numeric_cols[0]].astype(float) if numeric_cols else pd.Series([0])
        labels = balance.iloc[:, 0].astype(str) if len(balance.columns) else pd.Series(["balance"])
    ax.barh(np.arange(len(vals)), vals, color=COL["gray"], height=0.56)
    ax.set_yticks(np.arange(len(vals)), labels)
    ax.set_xlabel("Balance statistic")
    clean(ax, "x")

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "ECG controls")
    e = ecg[ecg["n"].astype(str).ne("1")].copy()
    e["color"] = COL["orange"]
    forest(ax, e, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Hierarchical event model")
    h = hier[hier["model"].eq("MixedLM recording intercept")].copy()
    lab = {"is_prelate": "PreLate", "log_emg_rms_z": "EMG", "log_acc_rms_z": "ACC/Gyro", "log_ecg_rms_z": "ECG", "prelate_event_duration_z": "FoG duration"}
    h["label"] = h["term"].map(lab)
    h["color"] = h["term"].map(lambda x: COL["magenta"] if x == "is_prelate" else COL["gray"])
    forest(ax, h, "label", value_col="estimate", lo_col="ci_low", hi_col="ci_high", color_col="color", xlab="Coefficient", annotate=False)

    write_source(srcdir, "JNE_FigureS9", artifact_matching=match, matching_balance=balance, ecg_controls=ecg, mixed_artifact_model=mixed, hierarchical_event_model=hier)
    savefig(fig, figdir / "JNE_FigureS9_covariate_models")


def fig_s10(filtered: Path, figdir: Path, srcdir: Path) -> None:
    power = read(filtered / "statistics" / "spectral_power_primary_stats.csv")
    dec = read(filtered / "statistics" / "classification_fixed_score_permutation.csv")
    null = read(filtered / "statistics" / "classification_fixed_score_permutation_null.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.45, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Spectral power markers")
    power["color"] = power["fdr_p"].astype(float).map(lambda x: COL["cyan"] if x < 0.05 else COL["gray"])
    forest(ax, power, "label", color_col="color", xlab="Power difference vs NW", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Observed decoding performance")
    x = np.arange(len(dec))
    width = 0.32
    ax.axhline(0.5, color=COL["mid"], lw=0.8, ls="--")
    ax.bar(x - width / 2, dec["balanced_accuracy"], width, color=COL["blue"], label="Balanced accuracy")
    ax.bar(x + width / 2, dec["auroc"], width, color=COL["cyan"], label="AUROC")
    ax.set_xticks(x, dec["task"].str.replace("_vs_", "\nvs\n", regex=False))
    ax.set_ylabel("LOSO performance")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.55), handlelength=1.4)
    clean(ax, "y")

    for idx, metric in enumerate(["balanced_accuracy", "auroc"]):
        ax = fig.add_subplot(gs[1, idx])
        panel(ax, "CD"[idx])
        title(ax, f"Permutation null: {metric.replace('_', ' ')}")
        sub = null[null["metric"].eq(metric)]
        for task, group in sub.groupby("task"):
            obs = float(group["observed"].iloc[0])
            vals = group[group["iteration"].astype(int).gt(0)]["value"].astype(float)
            ax.hist(vals, bins=28, alpha=0.55, label=task.replace("_vs_", " vs "), edgecolor=COL["white"], lw=0.25)
            ax.axvline(obs, color=COL["magenta"] if "FoG" in task else COL["cyan"], lw=1.4)
        ax.set_xlabel(metric.replace("_", " "))
        ax.set_ylabel("Permutations")
        ax.legend(frameon=False, fontsize=5.8)
        clean(ax, "y")

    write_source(srcdir, "JNE_FigureS10", spectral_power=power, decoding=dec, permutation_null=null)
    savefig(fig, figdir / "JNE_FigureS10_power_decoding")


def fig_s11(v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    pseudo = read(v2 / "statistics" / "pfci_v2_pseudo_onset_negative_control.csv")
    perm = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv")
    null = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation_null.csv")
    thresh = read(jne / "statistics" / "jne_pseudo_alert_threshold_stats.csv")
    lead = read(jne / "statistics" / "jne_event_level_sliding_lead_time_stats.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.46, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Pseudo-onset negative control")
    pseudo_label = {
        "Pseudo-onset -2 to 0 s vs NW": "Pseudo -2:0 vs NW",
        "Real PreLate effect minus pseudo-onset effect": "Real minus pseudo",
    }
    pseudo["plot_label"] = pseudo["label"].map(pseudo_label).fillna(pseudo["label"])
    pseudo["color"] = [COL["orange"], COL["gray"]][: len(pseudo)]
    forest(ax, pseudo, "plot_label", color_col="color", xlab="Delta PFCI", annotate=False)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Matched pseudo permutation")
    ax.hist(null["pseudo_mean_diff"], bins=35, color=COL["light"], edgecolor=COL["white"], lw=0.3)
    ax.axvline(float(perm.iloc[0]["observed_mean_diff"]), color=COL["magenta"], lw=1.7)
    ax.axvline(float(perm.iloc[0]["pseudo_null_mean"]), color=COL["gray"], lw=1.2, ls="--")
    ax.set_xlabel("Mean difference")
    ax.set_ylabel("Permutations")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Threshold alert rates")
    q95 = thresh[thresh["threshold_quantile"].astype(float).eq(0.95)].copy()
    ax.bar(q95["state"], q95["epoch_alert_rate"].astype(float), color=[COL["gray"], COL["magenta"], COL["cyan"], COL["orange"]][: len(q95)], width=0.62)
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("Epoch alert rate")
    clean(ax, "y")

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Sliding lead-time proxy")
    strict = lead[lead["threshold_quantile"].astype(float).eq(0.95)].copy()
    lead_label = {"boundary_pre_onset": "boundary", "strict_pre_onset_1s": "strict 1s"}
    strict["plot_label"] = strict["window_definition"].map(lead_label).fillna(strict["window_definition"])
    ax.bar(strict["plot_label"], strict["event_any_alert_rate"].astype(float), color=COL["cyan"], width=0.62)
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylabel("Event hit rate")
    clean(ax, "y")

    write_source(srcdir, "JNE_FigureS11", pseudo_control=pseudo, matched_pseudo=perm, matched_pseudo_null=null, threshold_stats=thresh, sliding_lead=lead)
    savefig(fig, figdir / "JNE_FigureS11_pseudo_event_engineering")


def fig_s12(jne: Path, figdir: Path, srcdir: Path) -> None:
    runtime = read(jne / "statistics" / "jne_runtime_benchmark.csv")
    audit = read(jne / "statistics" / "jne_final_reproducibility_audit.csv")
    fig_audit = read(jne / "statistics" / "jne_nature_grade_figure_audit.csv")
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.54)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Runtime benchmark")
    ax.bar(runtime["mode"].str.replace("raw_mastoid_", "", regex=False).str.replace("_", "\n", regex=False), runtime["component_eval_ms_per_window"].astype(float), color=[COL["blue"], COL["cyan"]], width=0.58)
    ax.set_ylabel("ms per window")
    clean(ax, "y")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Final reproducibility audit")
    g = audit.groupby("category")["status"].agg(total="count", passed=lambda x: int((x == "PASS").sum())).reset_index()
    ax.barh(np.arange(len(g)), g["total"], color=COL["light"])
    ax.barh(np.arange(len(g)), g["passed"], color=COL["blue"])
    ax.set_yticks(np.arange(len(g)), g["category"])
    ax.set_xlabel("Files checked")
    clean(ax, "x")

    ax = fig.add_subplot(gs[0, 2])
    panel(ax, "C")
    title(ax, "Figure-file audit")
    fg = fig_audit.groupby("kind")["status"].agg(total="count", passed=lambda x: int((x == "PASS").sum())).reset_index()
    ax.barh(np.arange(len(fg)), fg["total"], color=COL["light"])
    ax.barh(np.arange(len(fg)), fg["passed"], color=COL["magenta"])
    ax.set_yticks(np.arange(len(fg)), fg["kind"])
    ax.set_xlabel("Files checked")
    clean(ax, "x")

    write_source(srcdir, "JNE_FigureS12", runtime=runtime, final_reproducibility_audit=audit, figure_audit=fig_audit)
    savefig(fig, figdir / "JNE_FigureS12_runtime_traceability")


def manifest(jne: Path, srcdir: Path, figdir: Path, manuscript: Path) -> pd.DataFrame:
    specs = [
        ("S1", "JNE_FigureS1_dataset_distribution", "Dataset and recording distribution"),
        ("S2", "JNE_FigureS2_event_epoch_audit", "FoG event and epoch audit"),
        ("S3", "JNE_FigureS3_component_and_band_sensitivity", "Component and band sensitivity"),
        ("S4", "JNE_FigureS4_roi_pair_connectivity_maps", "ROI-pair connectivity maps"),
        ("S5", "JNE_FigureS5_channel_pair_and_metric_controls", "Channel-pair and metric controls"),
        ("S6", "JNE_FigureS6_raw_eeg_preprocessing_validation", "Raw EEG preprocessing validation"),
        ("S7", "JNE_FigureS7_sampling_baseline_influence", "Sampling, baseline, and influence"),
        ("S8", "JNE_FigureS8_artifact_controls", "Artifact controls"),
        ("S9", "JNE_FigureS9_covariate_models", "Covariate models"),
        ("S10", "JNE_FigureS10_power_decoding", "Power and decoding"),
        ("S11", "JNE_FigureS11_pseudo_event_engineering", "Pseudo-onset and event engineering"),
        ("S12", "JNE_FigureS12_runtime_traceability", "Runtime and traceability"),
    ]
    rows = []
    for label, stem, question in specs:
        rows.append(
            {
                "figure": f"Figure {label}",
                "file_stem": stem,
                "question_answered": question,
                "png": source(figdir / f"{stem}.png"),
                "pdf": source(figdir / f"{stem}.pdf"),
                "svg": source(figdir / f"{stem}.svg"),
                "source_data_csv": source(srcdir / f"JNE_Figure{label}_source_data.csv"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(jne / "source_data" / "jne_supplementary_figure_manifest.csv", index=False)
    save_table(df, manuscript, "Table_16_jne_supplementary_figure_map", "Table 16. JNE supplementary figure source-data map")
    refresh_table_index(manuscript)
    return df


def table_sort_key(path: Path) -> tuple[int, str]:
    match = re.match(r"Table_(\d+)", path.stem)
    if match:
        return (int(match.group(1)), path.stem)
    return (10_000, path.stem)


def table_title(markdown_path: Path, fallback: str) -> str:
    if markdown_path.exists():
        first = markdown_path.read_text(encoding="utf-8").splitlines()[0].strip()
        if first.startswith("# "):
            return first[2:]
    return fallback.replace("_", " ")


def refresh_table_index(manuscript: Path) -> None:
    tables_dir = manuscript / "tables"
    rows = []
    for csv_path in sorted(tables_dir.glob("Table_*.csv"), key=table_sort_key):
        if csv_path.name == "Table_index.csv":
            continue
        md_path = csv_path.with_suffix(".md")
        frame = pd.read_csv(csv_path)
        rows.append(
            {
                "table": table_title(md_path, csv_path.stem),
                "csv": source(csv_path),
                "markdown": source(md_path),
                "n_rows": len(frame),
            }
        )
    save_table(pd.DataFrame(rows), manuscript, "Table_index", "Table index")


def audit(jne: Path, manifest_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in manifest_df.iterrows():
        for kind in ["png", "pdf", "svg", "source_data_csv"]:
            path = Path(str(row[kind]).replace("/", "\\"))
            exists = path.exists()
            n_rows = ""
            n_cols = ""
            if exists and kind == "source_data_csv":
                try:
                    df = pd.read_csv(path)
                    n_rows = len(df)
                    n_cols = len(df.columns)
                except Exception:
                    n_rows = "read_error"
                    n_cols = "read_error"
            rows.append({"figure": row["figure"], "kind": kind, "path": source(path), "exists": int(exists), "n_rows": n_rows, "n_columns": n_cols, "status": "PASS" if exists else "MISSING"})
    out = pd.DataFrame(rows)
    out.to_csv(jne / "statistics" / "jne_supplementary_figure_audit.csv", index=False)
    return out


def unified_figure_audit(jne: Path) -> None:
    main_manifest_path = jne / "source_data" / "jne_main_figure_manifest.csv"
    supp_manifest_path = jne / "source_data" / "jne_supplementary_figure_manifest.csv"
    manifests = []
    if main_manifest_path.exists():
        manifests.append(pd.read_csv(main_manifest_path).assign(section="main"))
    if supp_manifest_path.exists():
        manifests.append(pd.read_csv(supp_manifest_path).assign(section="supplementary"))
    if manifests:
        pd.concat(manifests, ignore_index=True, sort=False).to_csv(jne / "source_data" / "jne_unified_figure_manifest.csv", index=False)

    main_audit_path = jne / "statistics" / "jne_nature_grade_figure_audit.csv"
    supp_audit_path = jne / "statistics" / "jne_supplementary_figure_audit.csv"
    audits = []
    if main_audit_path.exists():
        audits.append(pd.read_csv(main_audit_path).assign(section="main"))
    if supp_audit_path.exists():
        audits.append(pd.read_csv(supp_audit_path).assign(section="supplementary"))
    if audits:
        pd.concat(audits, ignore_index=True, sort=False).to_csv(jne / "statistics" / "jne_unified_figure_audit.csv", index=False)


def legends(manuscript: Path) -> None:
    text = """# JNE Supplementary Figure Legends

## Figure S1. Dataset and recording distribution
Dataset-level recording, task-format, FoG-event, and event-duration distributions from the reproducible audit CSVs.

## Figure S2. FoG event and epoch audit
Epoch counts, valid windows, recording-state coverage, and FoG event validity flags.

## Figure S3. Component and band sensitivity
PFCI component effects, component ablation, band-network controls, and low-beta frequency-definition sensitivity.

## Figure S4. ROI-pair connectivity maps
Full ROI-pair alpha and low-beta wPLI effect maps and FDR-support maps.

## Figure S5. Channel-pair and metric controls
Channel-pair validation, alternative connectivity metrics, leave-one-channel jackknife, and raw channel-pair validation.

## Figure S6. Raw EEG preprocessing validation
Raw EEG preprocessing sensitivity, raw-filtered concordance, recording-level raw-filtered pairs, and alignment audit.

## Figure S7. Sampling, baseline, and influence diagnostics
Epoch sampling, NW baseline sensitivity, leave-one-recording/subject influence diagnostics, and external baseline scoring.

## Figure S8. Artifact controls
Artifact exclusion, dose-response, low/high artifact strata, and artifact-PFCI relationship diagnostics.

## Figure S9. Covariate models
Artifact matching, matching balance, ECG controls, and hierarchical event-level covariate model.

## Figure S10. Spectral power and decoding
Spectral power markers, LOSO EEG-only power decoding, and permutation null distributions.

## Figure S11. Pseudo-onset and event-level engineering analyses
Pseudo-onset negative controls, matched pseudo-onset permutation, threshold alert rates, and sliding lead-time proxy.

## Figure S12. Runtime and traceability
Runtime benchmark, final reproducibility audit, and figure-file audit.
"""
    (manuscript / "jne_supplementary_figure_legends.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    filtered, v2, raw_eeg, jne, manuscript, figdir, srcdir = paths(args)
    style()
    fig_s1(filtered, figdir, srcdir)
    fig_s2(filtered, figdir, srcdir)
    fig_s3(v2, figdir, srcdir)
    fig_s4(v2, figdir, srcdir)
    fig_s5(v2, raw_eeg, jne, figdir, srcdir)
    fig_s6(raw_eeg, jne, figdir, srcdir)
    fig_s7(v2, jne, figdir, srcdir)
    fig_s8(v2, jne, figdir, srcdir)
    fig_s9(v2, jne, figdir, srcdir)
    fig_s10(filtered, figdir, srcdir)
    fig_s11(v2, jne, figdir, srcdir)
    fig_s12(jne, figdir, srcdir)
    manifest_df = manifest(jne, srcdir, figdir, manuscript)
    audit_df = audit(jne, manifest_df)
    unified_figure_audit(jne)
    legends(manuscript)
    missing = audit_df[audit_df["status"].ne("PASS")]
    if len(missing):
        raise SystemExit(f"Supplementary figure audit failed: {len(missing)} missing items")
    print(f"JNE supplementary figures written to {figdir}", flush=True)
    print(f"JNE supplementary source data written to {srcdir}", flush=True)


if __name__ == "__main__":
    main()
