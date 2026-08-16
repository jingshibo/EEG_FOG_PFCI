#!/usr/bin/env python3
"""Redraw PFCI result figures with a cleaner journal-style visual language.

The script reads generated result/source-data CSV files only. It does not
compute or alter experimental statistics. Outputs are written to
``results_pfci_v2/figures/nature_style`` with matching source-data CSV files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle


COL = {
    "ink": "#14213D",
    "navy": "#0057B8",
    "navy2": "#4EA8DE",
    "teal": "#00A896",
    "teal2": "#64D2C8",
    "coral": "#E76F51",
    "amber": "#F4A261",
    "gray": "#7A7F8A",
    "mid": "#C8CED8",
    "light": "#E9EEF5",
    "pale": "#FFFDF8",
    "white": "#FFFFFF",
}

STATE_LABELS = {
    "PreEarly": "-5 to -2 s",
    "PreWide": "-3 to 0 s",
    "PreLate": "-2 to 0 s",
    "PreControl": "-2 to -0.5 s",
    "FoG": "0 to +3 s FoG",
    "Post": "0 to +3 s post",
}

ROI_ORDER = ["frontal", "fronto_central", "central_motor", "parietal", "occipital", "parieto_occipital"]
ROI_SHORT = {
    "frontal": "F",
    "fronto_central": "FC",
    "central_motor": "CM",
    "parietal": "P",
    "occipital": "O",
    "parieto_occipital": "PO",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    return parser.parse_args()


def ensure(v2: Path) -> tuple[Path, Path]:
    figdir = v2 / "figures" / "nature_style"
    srcdir = v2 / "source_data" / "nature_style"
    for sub in ["main", "supplementary"]:
        (figdir / sub).mkdir(parents=True, exist_ok=True)
    srcdir.mkdir(parents=True, exist_ok=True)
    return figdir, srcdir


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def fmt_p(p: object) -> str:
    try:
        val = float(p)
    except Exception:
        return "NA"
    if not np.isfinite(val):
        return "NA"
    if val < 0.001:
        return "<0.001"
    return f"{val:.3f}"


def panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.07) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold", color=COL["ink"])


def soften(ax: plt.Axes) -> None:
    ax.spines["left"].set_color(COL["ink"])
    ax.spines["bottom"].set_color(COL["ink"])
    ax.tick_params(colors=COL["ink"], labelcolor=COL["ink"])


def savefig(fig: plt.Figure, out: Path) -> None:
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(out.with_suffix(suffix), dpi=450, bbox_inches="tight")
    plt.close(fig)


def source_write(srcdir: Path, name: str, **frames: pd.DataFrame) -> None:
    rows = []
    for panel, df in frames.items():
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp.insert(0, "panel", panel)
        rows.append(tmp)
    if rows:
        pd.concat(rows, ignore_index=True, sort=False).to_csv(srcdir / f"{name}_source_data.csv", index=False)


def capsule(ax: plt.Axes, x: float, y: float, value: str, label: str, color: str = COL["navy"]) -> None:
    ax.text(x, y, value, ha="center", va="center", fontsize=11.5, fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(x, y - 0.13, label, ha="center", va="top", fontsize=5.6, color=COL["gray"], transform=ax.transAxes)


def draw_components(ax: plt.Axes) -> None:
    ax.axis("off")
    components = [
        ("z1", "low-beta", "global wPLI"),
        ("z2", "low-beta", "frontal - fronto-central"),
        ("z3", "low-beta", "fronto-central - motor"),
        ("z4", "alpha", "frontal - fronto-central"),
        ("z5", "alpha", "parieto-occipital"),
    ]
    ax.text(0.0, 0.98, "Predefined PFCI components", ha="left", va="top", fontsize=8.5, fontweight="bold", color=COL["ink"], transform=ax.transAxes)
    y0 = 0.80
    for i, (z, band, conn) in enumerate(components):
        y = y0 - i * 0.13
        band_col = COL["navy"] if band == "low-beta" else COL["teal"]
        ax.text(0.02, y, z, ha="left", va="center", fontsize=7.2, fontweight="bold", color=COL["ink"], transform=ax.transAxes)
        ax.add_patch(Rectangle((0.13, y - 0.035), 0.16, 0.07, transform=ax.transAxes, color=band_col, alpha=0.12, lw=0))
        ax.text(0.21, y, band, ha="center", va="center", fontsize=6.2, color=band_col, transform=ax.transAxes)
        ax.text(0.36, y, conn, ha="left", va="center", fontsize=6.5, color=COL["ink"], transform=ax.transAxes)
    ax.text(
        0.02,
        0.08,
        "Within recording: z = clip((epoch - median(NW)) / MAD(NW), -5, 5)\nPFCI = mean(z1...z5)",
        ha="left",
        va="bottom",
        fontsize=6.3,
        color=COL["gray"],
        transform=ax.transAxes,
    )


def draw_event_windows(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.text(0.0, 0.98, "Event-aligned windows", ha="left", va="top", fontsize=8.5, fontweight="bold", color=COL["ink"], transform=ax.transAxes)
    y = 0.38
    ax.plot([0.08, 0.92], [y, y], color=COL["ink"], lw=0.8, transform=ax.transAxes, clip_on=False)
    for t, x in [("-5", 0.20), ("-2", 0.50), ("-0.5", 0.65), ("0", 0.72), ("+3", 0.90)]:
        ax.plot([x, x], [y - 0.04, y + 0.04], color=COL["ink"], lw=0.65, transform=ax.transAxes)
        ax.text(x, y - 0.13, t, ha="center", va="top", fontsize=6.2, color=COL["gray"], transform=ax.transAxes)
    spans = [
        (0.20, 0.50, COL["gray"], "early", 0.18),
        (0.50, 0.72, COL["navy"], "late", 0.25),
        (0.50, 0.65, COL["coral"], "", 0.17),
        (0.72, 0.90, COL["mid"], "FoG", 0.18),
    ]
    for x0, x1, c, lab, dy in spans:
        ax.add_patch(Rectangle((x0, y + 0.08), x1 - x0, 0.07, transform=ax.transAxes, color=c, alpha=0.22, lw=0))
        if lab:
            ax.text((x0 + x1) / 2, y + dy, lab, ha="center", va="bottom", fontsize=5.8, color=c, transform=ax.transAxes)
    ax.text(0.72, y + 0.32, "FoG onset", ha="center", va="bottom", fontsize=6.1, color=COL["ink"], transform=ax.transAxes)
    ax.plot([0.72, 0.72], [y + 0.02, y + 0.30], color=COL["ink"], lw=0.65, ls="--", transform=ax.transAxes)


def figure1(raw: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    audit = read(raw / "audit" / "recording_audit.csv")
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    feat = read(v2 / "features" / "pfci_v2_epoch_roi_cap10.csv")
    rec = feat[feat["state"].isin(["NW", "PreLate"])].groupby(["recording_id", "state"])["PFCI_v2"].mean().unstack().dropna()
    rec["diff"] = rec["PreLate"] - rec["NW"]
    rec = rec.reset_index().sort_values("diff")
    summary = pd.DataFrame(
        [
            {
                "participants": audit["subject_id"].nunique(),
                "recordings": audit["recording_id"].nunique(),
                "tasks": int(audit["n_tasks"].sum()),
                "fog_events": int(audit["n_fog_events"].sum()),
                "fog_duration_min": audit["fog_duration_sec"].sum() / 60,
            }
        ]
    )
    source_write(srcdir, "Nature_Figure1", dataset_summary=summary, primary_recording_means=rec, primary_stats=primary.to_frame().T)

    fig = plt.figure(figsize=(7.15, 4.9))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[0.86, 1.35], width_ratios=[1.0, 1.05, 1.28], hspace=0.55, wspace=0.42)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])
    axD = fig.add_subplot(gs[1, :2])
    axE = fig.add_subplot(gs[1, 2])

    axA.axis("off")
    panel_label(axA, "a", -0.05)
    axA.text(0.0, 0.98, "Public FoG EEG dataset", ha="left", va="top", fontsize=8.5, fontweight="bold", transform=axA.transAxes)
    vals = [
        (summary.at[0, "participants"], "participants", 0.18, 0.58),
        (summary.at[0, "recordings"], "recordings", 0.50, 0.58),
        (summary.at[0, "tasks"], "tasks", 0.82, 0.58),
        (summary.at[0, "fog_events"], "FoG events", 0.34, 0.24),
        (f"{summary.at[0, 'fog_duration_min']:.1f}", "FoG min", 0.68, 0.24),
    ]
    capsule_colors = [COL["navy"], COL["teal"], COL["navy2"], COL["coral"], COL["amber"]]
    for (val, lab, x, y), color in zip(vals, capsule_colors):
        capsule(axA, x, y, str(val), lab, color=color)

    panel_label(axB, "b", -0.05)
    draw_event_windows(axB)
    panel_label(axC, "c", -0.05)
    draw_components(axC)

    panel_label(axD, "d", -0.08)
    soften(axD)
    axD.set_title("Within-recording PFCI shift", loc="left", pad=3)
    x0, x1 = 0, 1
    ymax = max(rec["NW"].max(), rec["PreLate"].max()) + 0.2
    ymin = min(rec["NW"].min(), rec["PreLate"].min()) - 0.2
    for _, row in rec.iterrows():
        color = COL["navy2"] if row["diff"] > 0 else COL["gray"]
        axD.plot([x0, x1], [row["NW"], row["PreLate"]], color=color, alpha=0.38, lw=0.85)
        axD.scatter([x0, x1], [row["NW"], row["PreLate"]], s=18, color=color, edgecolor="white", lw=0.35, zorder=3)
    means = rec[["NW", "PreLate"]].mean()
    axD.scatter([x0, x1], [means["NW"], means["PreLate"]], s=58, color=[COL["gray"], COL["navy"]], edgecolor=COL["ink"], lw=0.35, zorder=4)
    axD.plot([x0, x1], [means["NW"], means["PreLate"]], color=COL["teal"], lw=1.2, zorder=4)
    axD.set_xlim(-0.35, 1.35)
    axD.set_ylim(ymin, ymax)
    axD.set_xticks([x0, x1])
    axD.set_xticklabels(["NW", "late\npre-FoG"])
    axD.set_ylabel("PFCI v2")
    axD.grid(axis="y", color=COL["light"], lw=0.45)
    axD.text(
        0.02,
        0.96,
        f"mean diff {primary['mean_diff']:.2f}  95% CI [{primary['ci_low']:.2f}, {primary['ci_high']:.2f}]\nFDR p{fmt_p(primary['fdr_p']) if fmt_p(primary['fdr_p']).startswith('<') else '=' + fmt_p(primary['fdr_p'])}; {primary['direction_consistency']}",
        transform=axD.transAxes,
        va="top",
        ha="left",
        fontsize=6.6,
        color=COL["ink"],
    )

    panel_label(axE, "e", -0.14)
    soften(axE)
    axE.set_title("Recording-level differences", loc="left", pad=3)
    y = np.arange(len(rec))
    axE.hlines(y, 0, rec["diff"], color=COL["light"], lw=0.8)
    axE.scatter(rec["diff"], y, color=COL["navy"], s=18, zorder=3)
    axE.axvline(0, color=COL["ink"], lw=0.7)
    axE.set_yticks(y)
    axE.set_yticklabels(rec["recording_id"], fontsize=6)
    axE.set_xlabel("Pre-FoG - NW")
    axE.grid(axis="x", color=COL["light"], lw=0.4)
    savefig(fig, figdir / "main" / "Nature_Figure1_measurement_and_primary_effect")


def forest(ax: plt.Axes, df: pd.DataFrame, label_col: str, x_col: str = "mean_diff", p_col: str = "fdr_p", direction_col: str = "direction_consistency", colors=None, xlim=None) -> None:
    soften(ax)
    y = np.arange(len(df))[::-1]
    if colors is None:
        colors = [COL["navy"] if float(p) < 0.05 else COL["gray"] for p in df[p_col]]
    for yi, (_, row), c in zip(y, df.iterrows(), colors):
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=1.8, solid_capstyle="round")
        ax.scatter(row[x_col], yi, color=c, s=28, zorder=3, edgecolor="white", lw=0.35)
        ax.text(
            0.98,
            yi,
            f"p {fmt_p(row[p_col])}; {row.get(direction_col, '')}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6.2,
            color=c,
        )
    ax.axvline(0, color=COL["ink"], lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(df[label_col], fontsize=6.8)
    ax.grid(axis="x", color=COL["light"], lw=0.42)
    if xlim is not None:
        ax.set_xlim(*xlim)


def figure2(raw: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    state = read(v2 / "statistics" / "pfci_v2_state_specificity_stats.csv")
    state["label_plot"] = state["state"].map(STATE_LABELS)
    order = ["PreEarly", "PreWide", "PreLate", "PreControl", "FoG", "Post"]
    state["order"] = state["state"].map({s: i for i, s in enumerate(order)})
    state = state.sort_values("order")
    pseudo = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv").iloc[0]
    null = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation_null.csv")
    strict = read(v2 / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    source_write(srcdir, "Nature_Figure2", temporal_stats=state, pseudo_summary=pseudo.to_frame().T, pseudo_null=null, strict_events=strict)

    fig = plt.figure(figsize=(7.15, 4.25))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.48, 1.0], width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.42)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    panel_label(axA, "a", -0.02)
    draw_event_windows(axA)

    panel_label(axB, "b", -0.10)
    axB.set_title("Temporal profile", loc="left", pad=3)
    state_colors = {"PreLate": COL["navy"], "PreControl": COL["coral"]}
    colors = [state_colors.get(s, COL["gray"]) for s in state["state"]]
    forest(axB, state, "label_plot", colors=colors, xlim=(-0.38, 1.35))
    axB.set_xlabel("PFCI v2 difference vs NW")

    panel_label(axC, "c", -0.10)
    soften(axC)
    axC.set_title("Matched pseudo-onset null", loc="left", pad=3)
    axC.hist(null["pseudo_mean_diff"], bins=34, color=COL["mid"], alpha=0.72, edgecolor="white", lw=0.35)
    axC.axvline(float(pseudo["pseudo_null_mean"]), color=COL["teal"], lw=1.3, ls="--", label="pseudo mean")
    axC.axvline(float(pseudo["observed_mean_diff"]), color=COL["navy"], lw=1.8, label="observed")
    axC.set_xlabel("Mean difference")
    axC.set_ylabel("Permutation count")
    axC.legend(frameon=False, loc="upper left", handlelength=1.6)
    axC.text(
        0.98,
        0.92,
        f"observed {pseudo['observed_mean_diff']:.2f}\nnull 95% [{pseudo['pseudo_null_ci_low']:.2f}, {pseudo['pseudo_null_ci_high']:.2f}]\nperm p {fmt_p(pseudo['permutation_p'])}",
        transform=axC.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        color=COL["ink"],
    )
    savefig(fig, figdir / "main" / "Nature_Figure2_temporal_specificity")


def validation_frame(v2: Path) -> pd.DataFrame:
    rows = []
    def add_rows(path: Path, labels: list[str] | None, family: str, rename: dict[str, str] | None = None):
        df = read(path)
        if labels is not None:
            df = df[df["label"].isin(labels)]
        for _, row in df.iterrows():
            item = row.to_dict()
            item["family_plot"] = family
            if rename and item["label"] in rename:
                item["label"] = rename[item["label"]]
            rows.append(item)

    add_rows(v2 / "statistics" / "pfci_v2_primary_stats.csv", None, "primary", {"PFCI v2 ROI-average": "ROI-average PFCI"})
    add_rows(v2 / "statistics" / "pfci_v2_channel_pair_stats.csv", None, "connectivity", {"PFCI v2 channel-pair": "Channel-pair PFCI"})
    add_rows(v2 / "statistics" / "pfci_v2_sampling_stats.csv", ["Cap 5", "Cap 20", "All epochs"], "sampling")
    add_rows(v2 / "statistics" / "pfci_v2_artifact_stats.csv", ["Remove high EMG", "Remove high ACC/Gyro", "Residualized EMG + ACC/Gyro"], "artifact")
    add_rows(v2 / "statistics" / "pfci_v2_artifact_matching_stats.csv", None, "artifact", {"Artifact-matched PreLate vs NW": "Artifact matched"})
    add_rows(v2 / "statistics" / "pfci_v2_subject_level_stats.csv", None, "independence", {"Subject-level PreLate vs NW": "Subject-level"})
    strict = read(v2 / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    strict = strict[strict["label"] == "pre>=15s, FoG>=2s"].copy()
    strict["label"] = "Strict events"
    rows.extend(strict.assign(family_plot="event").to_dict("records"))
    metrics = read(v2 / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv").copy()
    metrics["label"] = metrics["label"].replace({"imaginary_coherence": "Imag. coherence"})
    rows.extend(metrics.assign(family_plot="metric").to_dict("records"))
    out = pd.DataFrame(rows)
    order = [
        "ROI-average PFCI",
        "Channel-pair PFCI",
        "Cap 5",
        "Cap 20",
        "All epochs",
        "Remove high EMG",
        "Remove high ACC/Gyro",
        "Residualized EMG + ACC/Gyro",
        "Artifact matched",
        "Subject-level",
        "Strict events",
        "PLI",
        "Imag. coherence",
    ]
    out["order"] = out["label"].map({k: i for i, k in enumerate(order)})
    return out.sort_values("order")


def figure3(raw: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    val = validation_frame(v2)
    jack = read(v2 / "statistics" / "pfci_v2_channel_jackknife_stats.csv")
    baseline = read(v2 / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv")
    loo = read(v2 / "statistics" / "pfci_v2_leave_one_subject_out.csv")
    mixed = read(v2 / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    source_write(srcdir, "Nature_Figure3", validation=val, channel_jackknife=jack, baseline=baseline, subject_loo=loo, mixed_models=mixed)

    fig = plt.figure(figsize=(7.15, 5.3))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.28, 0.82], width_ratios=[1.32, 1.0], hspace=0.54, wspace=0.44)
    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])

    panel_label(axA, "a", -0.10)
    axA.set_title("Robustness across validation analyses", loc="left", pad=3)
    fam_colors = {
        "primary": COL["navy"],
        "connectivity": COL["teal"],
        "sampling": COL["amber"],
        "artifact": COL["coral"],
        "independence": COL["navy2"],
        "event": COL["navy"],
        "metric": COL["gray"],
    }
    colors = [fam_colors.get(f, COL["gray"]) for f in val["family_plot"]]
    forest(axA, val, "label", colors=colors, xlim=(-0.18, 1.28))
    axA.set_xlabel("PFCI effect estimate")

    panel_label(axB, "b", -0.12)
    soften(axB)
    axB.set_title("Leave-one-channel-out", loc="left", pad=3)
    axB.hist(jack["mean_diff"], bins=11, color=COL["navy"], alpha=0.88, edgecolor="white", lw=0.4)
    axB.axvline(jack["mean_diff"].min(), color=COL["teal"], lw=1.5)
    axB.set_xlabel("Mean difference")
    axB.set_ylabel("Channels")
    axB.text(0.98, 0.92, f"min {jack['mean_diff'].min():.2f}\nmax FDR p {jack['fdr_p'].max():.3f}", transform=axB.transAxes, ha="right", va="top", fontsize=6.4)

    panel_label(axC, "c", -0.12)
    soften(axC)
    axC.set_title("Artifact-adjusted state effect", loc="left", pad=3)
    mix = mixed.copy()
    mix["lo"] = mix["state_estimate"] - 1.96 * mix["state_se"]
    mix["hi"] = mix["state_estimate"] + 1.96 * mix["state_se"]
    y = np.arange(len(mix))[::-1]
    labs = ["MixedLM", "Subject-cluster OLS"][: len(mix)]
    axC.hlines(y, mix["lo"], mix["hi"], color=COL["light"], lw=1.8)
    axC.scatter(mix["state_estimate"], y, color=COL["navy"], s=28, zorder=3)
    axC.axvline(0, color=COL["ink"], lw=0.7)
    axC.set_yticks(y)
    axC.set_yticklabels(labs)
    axC.set_xlabel("State estimate")
    axC.grid(axis="x", color=COL["light"], lw=0.42)
    savefig(fig, figdir / "main" / "Nature_Figure3_robustness")


def figure4(raw: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    power = read(raw / "statistics" / "spectral_power_primary_stats.csv")
    dec = read(raw / "statistics" / "classification_fixed_score_permutation.csv")
    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    disc = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "label": "PFCI",
                        "fdr_p": primary["fdr_p"],
                        "cohens_dz": primary["cohens_dz"],
                        "direction_consistency": primary["direction_consistency"],
                        "kind": "connectivity",
                    }
                ]
            ),
            power.assign(kind="power").rename(columns={"label": "label"}),
        ],
        ignore_index=True,
        sort=False,
    )
    disc["support"] = -np.log10(disc["fdr_p"].clip(lower=np.nextafter(0, 1)))
    source_write(srcdir, "Nature_Figure4", discriminant=disc, decoding=dec, reliability=rel.to_frame().T)

    fig = plt.figure(figsize=(7.15, 4.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.30, 1.0, 0.82], wspace=0.48)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    panel_label(axA, "a", -0.12)
    soften(axA)
    axA.set_title("Connectivity marker vs power markers", loc="left", pad=3)
    plot = disc.sort_values("support")
    y = np.arange(len(plot))
    colors = [COL["navy"] if k == "connectivity" else COL["coral"] for k in plot["kind"]]
    axA.hlines(y, 0, plot["support"], color=COL["light"], lw=1.2)
    axA.scatter(plot["support"], y, color=colors, s=34, zorder=3, edgecolor="white", lw=0.35)
    axA.axvline(-np.log10(0.05), color=COL["teal"], lw=0.9, ls="--")
    axA.set_yticks(y)
    axA.set_yticklabels(plot["label"], fontsize=6.5)
    axA.set_xlabel("-log10(FDR p)")
    axA.grid(axis="x", color=COL["light"], lw=0.42)
    axA.text(-np.log10(0.05) + 0.05, -0.45, "0.05", color=COL["teal"], fontsize=6.2)

    panel_label(axB, "b", -0.12)
    soften(axB)
    axB.set_title("EEG-only power decoding", loc="left", pad=3)
    x = np.arange(len(dec))
    width = 0.32
    axB.bar(x - width / 2, dec["balanced_accuracy"], width, color=COL["navy"], label="bal. acc.")
    axB.bar(x + width / 2, dec["auroc"], width, color=COL["teal"], label="AUROC")
    axB.axhline(0.5, color=COL["ink"], lw=0.7, ls="--")
    axB.set_ylim(0.45, 0.68)
    axB.set_xticks(x)
    axB.set_xticklabels(["PreLate\nvs NW", "FoG\nvs NW"])
    axB.set_ylabel("Performance")
    axB.legend(frameon=False, loc="upper left")

    panel_label(axC, "c", -0.18)
    soften(axC)
    axC.set_title("Reliability", loc="left", pad=3)
    vals = [rel["pearson_r"], rel["spearman_brown_pearson"], rel["icc_consistency_2_half"]]
    labs = ["r", "SB", "ICC"]
    axC.bar(labs, vals, color=[COL["amber"], COL["navy"], COL["teal"]], width=0.62)
    axC.set_ylim(0, 1.0)
    axC.set_ylabel("Split-half")
    for i, v in enumerate(vals):
        axC.text(i, v + 0.035, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    savefig(fig, figdir / "main" / "Nature_Figure4_discriminant_validity")


def figure5(raw: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    roi = read(v2 / "statistics" / "pfci_v2_roi_pair_wpli_map_stats.csv")
    comp = read(v2 / "statistics" / "pfci_v2_component_ablation_stats.csv")
    source_write(srcdir, "Nature_Figure5", roi_pair_map=roi, component_ablation=comp)
    cmap = LinearSegmentedColormap.from_list("pfci_diverging", [COL["coral"], COL["white"], COL["navy"]])

    fig = plt.figure(figsize=(7.15, 3.65))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.0, 0.08], width_ratios=[1.0, 1.0, 1.16], hspace=0.32, wspace=0.58)
    ax_heat1 = fig.add_subplot(gs[0, 0])
    ax_heat2 = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[1, 0:2])
    ax_comp = fig.add_subplot(gs[:, 2])
    axes = [ax_heat1, ax_heat2]
    for ax, band, lab in zip(axes, ["alpha", "low_beta"], ["a", "b"]):
        panel_label(ax, lab, -0.16)
        mat = pd.DataFrame(np.nan, index=ROI_ORDER, columns=ROI_ORDER)
        sub = roi[roi["band"] == band]
        for _, row in sub.iterrows():
            mat.loc[row["roi_a"], row["roi_b"]] = row["mean_diff"]
            mat.loc[row["roi_b"], row["roi_a"]] = row["mean_diff"]
        vals = mat.to_numpy(float)
        vmax = np.nanmax(np.abs(vals))
        im = ax.imshow(vals, cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_title(f"{band.replace('_', '-')} ROI-pair wPLI", loc="left", pad=3)
        ax.set_xticks(np.arange(len(ROI_ORDER)))
        ax.set_yticks(np.arange(len(ROI_ORDER)))
        ax.set_xticklabels([ROI_SHORT[r] for r in ROI_ORDER], fontsize=6.5)
        ax.set_yticklabels([ROI_SHORT[r] for r in ROI_ORDER], fontsize=6.5)
        for i in range(len(ROI_ORDER)):
            for j in range(len(ROI_ORDER)):
                val = mat.iloc[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.2, color=COL["ink"])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    cbar = fig.colorbar(im, cax=ax_cbar, orientation="horizontal")
    cbar.set_label("PreLate - NW wPLI", fontsize=7)
    cbar.ax.tick_params(labelsize=6, length=2)

    ax = ax_comp
    panel_label(ax, "c", -0.16)
    soften(ax)
    ax.set_title("Component ablation", loc="left", pad=3)
    keep = comp[comp["label"].isin(["Full PFCI v2", "alpha-only", "low-beta-only", "low-beta-global-only"])].copy()
    label_map = {"Full PFCI v2": "Full PFCI", "alpha-only": "Alpha only", "low-beta-only": "Low-beta only", "low-beta-global-only": "Low-beta global"}
    keep["label_plot"] = keep["label"].map(label_map)
    keep = keep.sort_values("mean_diff")
    y = np.arange(len(keep))
    ax.hlines(y, keep["ci_low"], keep["ci_high"], color=COL["light"], lw=1.8)
    ax.scatter(keep["mean_diff"], y, color=[COL["navy"] if x == "Full PFCI" else COL["gray"] for x in keep["label_plot"]], s=30, edgecolor="white", lw=0.35)
    ax.axvline(0, color=COL["ink"], lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(keep["label_plot"], fontsize=6.8)
    ax.set_xlabel("Mean difference")
    ax.grid(axis="x", color=COL["light"], lw=0.42)
    savefig(fig, figdir / "main" / "Nature_Figure5_connectivity_architecture")


def main() -> None:
    args = parse_args()
    raw = Path(args.raw_results)
    v2 = Path(args.v2_results)
    style()
    figdir, srcdir = ensure(v2)
    figure1(raw, v2, figdir, srcdir)
    figure2(raw, v2, figdir, srcdir)
    figure3(raw, v2, figdir, srcdir)
    figure4(raw, v2, figdir, srcdir)
    figure5(raw, v2, figdir, srcdir)
    print(f"nature-style figures written to {figdir}", flush=True)


if __name__ == "__main__":
    main()
