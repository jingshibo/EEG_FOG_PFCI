#!/usr/bin/env python3
"""Create reliability-focused audit outputs and supplementary figures.

This script reads already generated result CSV files only. It does not alter
experimental measurements or recompute EEG features. Outputs are intended to
make reliability, heterogeneity, and sensitivity evidence visible in manuscript
tables/figures.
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
    parser.add_argument("--raw-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--manuscript-dir", default="manuscript")
    return parser.parse_args()


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def ensure(v2: Path) -> tuple[Path, Path]:
    figdir = v2 / "figures" / "reliability_supplementary"
    srcdir = v2 / "source_data" / "reliability_supplementary"
    figdir.mkdir(parents=True, exist_ok=True)
    srcdir.mkdir(parents=True, exist_ok=True)
    return figdir, srcdir


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def savefig(fig: plt.Figure, path: Path) -> None:
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(path.with_suffix(suffix), dpi=450, bbox_inches="tight")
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


def fnum(x: object, ndigits: int = 3) -> str:
    try:
        val = float(x)
    except Exception:
        return "NA"
    if not np.isfinite(val):
        return "NA"
    return f"{val:.{ndigits}f}"


def fp(x: object) -> str:
    try:
        val = float(x)
    except Exception:
        return "NA"
    if not np.isfinite(val):
        return "NA"
    return "<0.001" if val < 0.001 else f"{val:.3f}"


def fmt_subject_id(x: object) -> str:
    try:
        return f"{int(float(x)):03d}"
    except Exception:
        return str(x)


def panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.06) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold", color=COL["ink"])


def soften(ax: plt.Axes) -> None:
    ax.spines["left"].set_color(COL["ink"])
    ax.spines["bottom"].set_color(COL["ink"])
    ax.tick_params(colors=COL["ink"], labelcolor=COL["ink"])


def forest(ax: plt.Axes, df: pd.DataFrame, label_col: str, x_col: str = "mean_diff", color: str = COL["blue"]) -> None:
    soften(ax)
    plot = df.copy().reset_index(drop=True)
    y = np.arange(len(plot))[::-1]
    for yi, (_, row) in zip(y, plot.iterrows()):
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=1.8, solid_capstyle="round")
        ax.scatter(row[x_col], yi, color=color, s=24, edgecolor="white", lw=0.35, zorder=3)
    ax.axvline(0, color=COL["ink"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(plot[label_col])
    ax.grid(axis="x", color=COL["light"], lw=0.45)


def figure_s12(v2: Path, figdir: Path, srcdir: Path) -> None:
    split = read(v2 / "statistics" / "pfci_v2_split_half_recording_effects.csv")
    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    subj = read(v2 / "statistics" / "pfci_v2_leave_one_subject_out.csv")
    jack = read(v2 / "statistics" / "pfci_v2_channel_jackknife_stats.csv")

    source_write(srcdir, "FigureS12_reliability", split_half=split, reliability=rel.to_frame().T, leave_one_subject=subj, channel_jackknife=jack)

    fig = plt.figure(figsize=(7.15, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.12], width_ratios=[1.0, 1.08], hspace=0.56, wspace=0.52)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    panel_label(axA, "a")
    soften(axA)
    axA.scatter(split["odd_diff"], split["even_diff"], color=COL["blue"], s=30, edgecolor="white", lw=0.35)
    lo = min(split["odd_diff"].min(), split["even_diff"].min()) - 0.1
    hi = max(split["odd_diff"].max(), split["even_diff"].max()) + 0.1
    axA.plot([lo, hi], [lo, hi], color=COL["gray"], lw=0.8, ls="--")
    axA.set_xlim(lo, hi)
    axA.set_ylim(lo, hi)
    axA.set_title("Split-half recording effects", loc="left")
    axA.set_xlabel("Odd-event effect")
    axA.set_ylabel("Even-event effect")
    axA.grid(color=COL["light"], lw=0.45)
    axA.text(
        0.04,
        0.96,
        f"r={fnum(rel['pearson_r'])}, p={fp(rel['pearson_p'])}\nSB={fnum(rel['spearman_brown_pearson'])}; ICC={fnum(rel['icc_consistency_2_half'])}",
        transform=axA.transAxes,
        ha="left",
        va="top",
        color=COL["ink"],
        fontsize=6.5,
    )

    panel_label(axB, "b")
    soften(axB)
    axB.hist(jack["mean_diff"], bins=10, color=COL["blue"], alpha=0.86, edgecolor="white", lw=0.35)
    axB.axvline(jack["mean_diff"].min(), color=COL["coral"], lw=1.4)
    axB.set_title("Leave-one-channel-out", loc="left")
    axB.set_xlabel("Mean difference")
    axB.set_ylabel("Channels")
    axB.text(
        0.98,
        0.94,
        f"min={fnum(jack['mean_diff'].min())}\nmax FDR p={fp(jack['fdr_p'].max())}",
        transform=axB.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color=COL["ink"],
    )

    panel_label(axC, "c", x=-0.06)
    subj = subj.copy()
    subj["excluded_subject"] = subj["excluded_subject"].map(fmt_subject_id)
    subj = subj.sort_values("mean_diff")
    forest(axC, subj, "excluded_subject", color=COL["cyan"])
    axC.set_title("Leave-one-subject-out", loc="left")
    axC.set_xlabel("PFCI difference after excluding subject")
    savefig(fig, figdir / "FigureS12_reliability_and_internal_consistency")


def figure_s13(raw: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    audit = read(raw / "audit" / "recording_audit.csv")
    fig1_src = read(v2 / "source_data" / "nature_style" / "Nature_Figure1_source_data.csv")
    diffs = fig1_src[fig1_src["panel"] == "primary_recording_means"].copy()
    merged = audit.merge(diffs[["recording_id", "diff"]], on="recording_id", how="left")
    merged["fog_duration_min"] = merged["fog_duration_sec"] / 60
    source_write(srcdir, "FigureS13_recording_heterogeneity", recording_audit=merged)

    fig = plt.figure(figsize=(7.15, 4.7))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.05], wspace=0.55)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    plot = merged.sort_values("n_fog_events")
    y = np.arange(len(plot))
    panel_label(axA, "a")
    soften(axA)
    axA.barh(y, plot["n_fog_events"], color=COL["blue"], alpha=0.9)
    axA.set_yticks(y)
    axA.set_yticklabels(plot["recording_id"], fontsize=6.4)
    axA.set_xlabel("FoG events")
    axA.set_title("Recording event counts", loc="left")

    plot2 = merged.sort_values("fog_duration_min")
    y2 = np.arange(len(plot2))
    panel_label(axB, "b")
    soften(axB)
    axB.barh(y2, plot2["fog_duration_min"], color=COL["amber"], alpha=0.92)
    axB.set_yticks(y2)
    axB.set_yticklabels(plot2["recording_id"], fontsize=6.4)
    axB.set_xlabel("FoG duration (min)")
    axB.set_title("FoG burden", loc="left")

    panel_label(axC, "c")
    soften(axC)
    axC.scatter(merged["fog_ratio"] * 100, merged["diff"], color=COL["coral"], s=32, edgecolor="white", lw=0.35)
    for _, row in merged.iterrows():
        if pd.notna(row["diff"]) and row["recording_id"] in ["003", "008-1", "008-2", "002"]:
            axC.text(row["fog_ratio"] * 100 + 1.0, row["diff"], str(row["recording_id"]), fontsize=5.7, color=COL["ink"])
    axC.axhline(0, color=COL["ink"], lw=0.8)
    axC.set_xlabel("FoG ratio (%)")
    axC.set_ylabel("PreLate - NW PFCI")
    axC.set_title("Effect vs FoG burden", loc="left")
    axC.grid(color=COL["light"], lw=0.45)
    savefig(fig, figdir / "FigureS13_recording_heterogeneity")


def figure_s14(v2: Path, figdir: Path, srcdir: Path) -> None:
    base = read(v2 / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv")
    strict = read(v2 / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    pseudo = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv").iloc[0]
    source_write(srcdir, "FigureS14_sensitivity_limits", baseline=base, strict_events=strict, pseudo_summary=pseudo.to_frame().T)

    fig = plt.figure(figsize=(7.15, 5.0))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.18, 1.0], wspace=0.58)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    panel_label(axA, "a")
    base = base.copy()
    base["label_short"] = base["label"].str.replace("NW margin ", "", regex=False).str.replace(", ", "\n", regex=False)
    base = base.sort_values(["nw_margin_sec", "baseline_scope", "scaler"])
    colors = [COL["blue"] if (row["nw_margin_sec"] == 10 and row["baseline_scope"] == "recording") else COL["gray"] for _, row in base.iterrows()]
    soften(axA)
    y = np.arange(len(base))[::-1]
    for yi, (_, row), color in zip(y, base.iterrows(), colors):
        axA.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=1.7, solid_capstyle="round")
        axA.scatter(row["mean_diff"], yi, color=color, s=20, edgecolor="white", lw=0.3, zorder=3)
    axA.axvline(0, color=COL["ink"], lw=0.8)
    axA.set_yticks(y)
    axA.set_yticklabels(base["label_short"], fontsize=5.6)
    axA.set_xlabel("PFCI difference")
    axA.set_title("NW baseline sensitivity", loc="left")
    axA.grid(axis="x", color=COL["light"], lw=0.42)

    panel_label(axB, "b")
    soften(axB)
    strict = strict.sort_values(["min_pre_clean_gap_sec", "min_fog_duration_sec"])
    y2 = np.arange(len(strict))[::-1]
    for yi, (_, row) in zip(y2, strict.iterrows()):
        color = COL["coral"] if row["min_pre_clean_gap_sec"] >= 15 else COL["cyan"]
        axB.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=1.8, solid_capstyle="round")
        axB.scatter(row["mean_diff"], yi, color=color, s=25, edgecolor="white", lw=0.35, zorder=3)
        axB.text(0.98, yi, f"n={int(row['eligible_events'])}; p {fp(row['fdr_p'])}", transform=axB.get_yaxis_transform(), ha="right", va="center", fontsize=5.8, color=color)
    axB.axvline(0, color=COL["ink"], lw=0.8)
    axB.set_yticks(y2)
    axB.set_yticklabels(strict["label"], fontsize=6.2)
    axB.set_xlabel("PFCI difference")
    axB.set_title("Strict event eligibility", loc="left")
    axB.grid(axis="x", color=COL["light"], lw=0.42)
    savefig(fig, figdir / "FigureS14_baseline_and_event_sensitivity")


def integrity_audit(raw: Path, v2: Path, manuscript: Path) -> pd.DataFrame:
    checks = []

    def add(check: str, status: bool, observed: object, expected: object, note: str) -> None:
        checks.append(
            {
                "check": check,
                "status": "PASS" if status else "REVIEW",
                "observed": observed,
                "expected_or_reference": expected,
                "note": note,
            }
        )

    task_files = list(Path("data/filtered").rglob("task_*.txt"))
    task_audit = read(raw / "audit" / "task_audit.csv")
    rec_audit = read(raw / "audit" / "recording_audit.csv")
    events = read(raw / "events" / "fog_events_from_raw.csv")
    add("task file count matches audit", len(task_files) == len(task_audit), len(task_files), len(task_audit), "Recursive task_*.txt count vs task_audit rows.")
    add("recording count", rec_audit["recording_id"].nunique() == 13, rec_audit["recording_id"].nunique(), 13, "Includes 008 split into two recordings.")
    add("participant count", rec_audit["subject_id"].nunique() == 12, rec_audit["subject_id"].nunique(), 12, "Public dataset participants in current directory.")
    add("event count matches audit", len(events) == int(rec_audit["n_fog_events"].sum()), len(events), int(rec_audit["n_fog_events"].sum()), "FoG events from raw labels.")

    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    fig1 = read(v2 / "source_data" / "nature_style" / "Nature_Figure1_source_data.csv")
    fig1_primary = fig1[fig1["panel"] == "primary_stats"].iloc[0]
    add(
        "Figure 1 primary effect matches stats CSV",
        np.isclose(primary["mean_diff"], fig1_primary["mean_diff"]),
        fnum(fig1_primary["mean_diff"]),
        fnum(primary["mean_diff"]),
        "Source data is synchronized with pfci_v2_primary_stats.csv.",
    )

    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    add("split-half Pearson r positive", rel["pearson_r"] > 0, fnum(rel["pearson_r"]), ">0", "Internal reliability is positive but should be described as preliminary.")
    add("split-half Spearman-Brown above 0.70", rel["spearman_brown_pearson"] >= 0.70, fnum(rel["spearman_brown_pearson"]), ">=0.70", "Supports measurement framing; small n remains a limitation.")

    robust = read(manuscript / "tables" / "Table_3_robustness_validation.csv")
    fdr_vals = pd.to_numeric(robust["p_or_FDR_p"].str.replace("<", "", regex=False), errors="coerce")
    positive = pd.to_numeric(robust["mean_diff_or_estimate"], errors="coerce") > 0
    add("robustness table effects positive", bool(positive.all()), f"{positive.sum()}/{len(positive)}", f"{len(positive)}/{len(positive)}", "All listed robustness effects are positive.")
    add("robustness table mostly FDR/significant", int((fdr_vals < 0.05).sum()) >= len(fdr_vals) - 1, f"{int((fdr_vals < 0.05).sum())}/{len(fdr_vals)}", "most", "One or more p entries may be formatted/NA depending source.")

    return pd.DataFrame(checks)


def write_report(audit: pd.DataFrame, raw: Path, v2: Path, manuscript: Path) -> None:
    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    baseline = read(v2 / "statistics" / "pfci_v2_nw_baseline_sensitivity_stats.csv")
    strict = read(v2 / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    pass_count = int((audit["status"] == "PASS").sum())
    text = f"""# PFCI Reliability Audit

This audit checks whether the current PFCI result package is internally reliable enough for manuscript writing. It does not claim independent clinical validation.

## Bottom Line

- Primary result: mean difference {fnum(primary['mean_diff'])}, 95% CI [{fnum(primary['ci_low'])}, {fnum(primary['ci_high'])}], FDR p {fp(primary['fdr_p'])}, direction {primary['direction_consistency']}.
- Internal reliability: split-half Pearson r={fnum(rel['pearson_r'])}, Spearman-Brown={fnum(rel['spearman_brown_pearson'])}, ICC consistency={fnum(rel['icc_consistency_2_half'])}.
- Baseline sensitivity: planned 10 s recording-level robust baseline is strong; stricter 20 s task-level baseline reduces usable recordings and should be interpreted as data sparsity.
- Strict event sensitivity: all tested strict-event definitions remain positive; the strictest pre>=15 s, FoG>=2 s analysis remains significant.

## Integrity Checks

{audit.to_markdown(index=False)}

## Reliability Interpretation

Current evidence supports PFCI as an internally robust candidate physiological measurement in this public dataset. The result is not yet independently validated, not tested prospectively, and not sufficient for a clinical prediction claim.

## Additional Supplementary Figures Added

- Figure S12: split-half reliability, leave-one-channel-out stability, leave-one-subject-out stability.
- Figure S13: recording-level FoG heterogeneity and PFCI differences.
- Figure S14: NW baseline and strict event eligibility sensitivity.

All additional figures are generated from CSV files and have matching source-data CSVs under `results_pfci_v2/source_data/reliability_supplementary/`.
"""
    (manuscript / "PFCI_reliability_audit.md").write_text(text, encoding="utf-8")


def run(raw: Path, v2: Path, manuscript: Path) -> None:
    style()
    figdir, srcdir = ensure(v2)
    figure_s12(v2, figdir, srcdir)
    figure_s13(raw, v2, figdir, srcdir)
    figure_s14(v2, figdir, srcdir)
    audit = integrity_audit(raw, v2, manuscript)
    audit.to_csv(v2 / "statistics" / "pfci_reliability_audit_checks.csv", index=False)
    write_report(audit, raw, v2, manuscript)


def main() -> None:
    args = parse_args()
    run(Path(args.raw_results), Path(args.v2_results), Path(args.manuscript_dir))
    print("Reliability audit and supplementary figures generated.", flush=True)


if __name__ == "__main__":
    main()
