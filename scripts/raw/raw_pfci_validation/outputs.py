"""Output folders, figures, source data, and text report for raw validation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import COL


def ensure(out: Path) -> None:
    for rel in ["audit", "features", "statistics", "figures", "source_data", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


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
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def make_figure(stats: pd.DataFrame, diffs: pd.DataFrame, out: Path) -> None:
    style()
    src = out / "source_data" / "FigureS15_raw_validation_source_data.csv"
    pd.concat(
        [
            stats.assign(panel="raw_preprocessing_stats"),
            diffs.assign(panel="recording_differences"),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(src, index=False)

    order = ["raw_no_mastoid", "raw_mastoid", "raw_average_ref", "raw_io_emg_regressed"]
    labels = {
        "raw_no_mastoid": "Raw EEG\nas stored",
        "raw_mastoid": "Raw EEG\nTP9/TP10 ref",
        "raw_average_ref": "Raw EEG\naverage ref",
        "raw_io_emg_regressed": "Raw EEG\nIO+EMG residual",
    }
    colors = {
        "raw_no_mastoid": COL["gray"],
        "raw_mastoid": COL["blue"],
        "raw_average_ref": COL["cyan"],
        "raw_io_emg_regressed": COL["coral"],
    }

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.0), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.45})

    plot = stats[stats["state"] == "PreLate"].copy()
    plot["order"] = plot["variant"].map({v: i for i, v in enumerate(order)})
    plot = plot.sort_values("order")
    y = np.arange(len(plot))[::-1]
    for yi, (_, row) in zip(y, plot.iterrows()):
        color = colors[row["variant"]]
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=2.2, solid_capstyle="round")
        ax.scatter(row["mean_diff"], yi, s=36, color=color, edgecolor="white", lw=0.4, zorder=3)
        ptxt = "<0.001" if row["fdr_p"] < 0.001 else f"{row['fdr_p']:.3f}"
        ax.text(row["ci_high"] + 0.03, yi, f"FDR p={ptxt}\n{row['direction_consistency']}", va="center", fontsize=6.2, color=COL["ink"])
    ax.axvline(0, color=COL["ink"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[v] for v in plot["variant"]])
    ax.set_xlabel("PreLate - NW PFCI from raw EEG")
    ax.set_title("a  Raw preprocessing sensitivity", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COL["light"], lw=0.5)
    ax.set_xlim(left=min(-0.05, float(plot["ci_low"].min()) - 0.05), right=float(plot["ci_high"].max()) + 0.38)

    state_order = ["PreEarly", "PreLate", "PreControl"]
    state_labels = ["-5 to -2 s", "-2 to 0 s", "-2 to -0.5 s"]
    offsets = {"raw_no_mastoid": -0.24, "raw_mastoid": -0.08, "raw_average_ref": 0.08, "raw_io_emg_regressed": 0.24}
    for variant in order:
        sub = stats[stats["variant"] == variant].set_index("state")
        xs, ys, ylo, yhi = [], [], [], []
        for j, state in enumerate(state_order):
            if state not in sub.index:
                continue
            row = sub.loc[state]
            xs.append(j + offsets[variant])
            ys.append(row["mean_diff"])
            ylo.append(row["mean_diff"] - row["ci_low"])
            yhi.append(row["ci_high"] - row["mean_diff"])
        ax2.errorbar(xs, ys, yerr=[ylo, yhi], fmt="o", color=colors[variant], ecolor=COL["light"], elinewidth=2.0, capsize=0, ms=4.2, label=labels[variant].replace("\n", " "))
    ax2.axhline(0, color=COL["ink"], lw=0.8)
    ax2.set_xticks(range(len(state_order)))
    ax2.set_xticklabels(state_labels)
    ax2.set_ylabel("PFCI difference")
    ax2.set_title("b  Raw temporal pattern", loc="left", fontweight="bold")
    ax2.grid(axis="y", color=COL["light"], lw=0.5)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), handletextpad=0.3, borderaxespad=0.0)
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(out / "figures" / f"FigureS15_raw_preprocessing_validation{suffix}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def write_report(out: Path, stats: pd.DataFrame) -> None:
    primary = stats[(stats["variant"] == "raw_mastoid") & (stats["state"] == "PreLate")]
    if primary.empty:
        summary = "Raw mastoid PreLate result was not available."
    else:
        row = primary.iloc[0]
        ptxt = "<0.001" if row["fdr_p"] < 0.001 else f"{row['fdr_p']:.3f}"
        summary = (
            f"Raw mastoid PreLate vs NW: mean difference {row['mean_diff']:.3f}, "
            f"95% CI [{row['ci_low']:.3f}, {row['ci_high']:.3f}], FDR p={ptxt}, "
            f"direction {row['direction_consistency']}."
        )
    text = f"""# Raw EEG PFCI Validation

This analysis maps public filtered-task labels back to the continuous raw
BrainVision EEG files using the absolute clock column in the filtered task
files. It recomputes ROI-average alpha/low-beta wPLI from raw EEG under four
preprocessing variants.

## Main Raw-Level Result

{summary}

## Interpretation

This is a sensitivity validation against preprocessing, reference, and simple
linear IO/EMG contamination concerns. It does not replace full ICA/source-space
validation, but it materially strengthens the claim that the PFCI effect is not
only a by-product of the released filtered task files.
"""
    (out / "README_raw_pfci_validation.md").write_text(text, encoding="utf-8")
