#!/usr/bin/env python3
"""Build the JNE/Nature-style main figure set for the PFCI manuscript.

The script creates six main figures from reproducible CSV outputs only:

1. Dataset-to-measurement pipeline and planned primary effect.
2. Temporal specificity of PFCI.
3. Connectivity architecture and frequency-resolved context.
4. Robustness to implementation, preprocessing, sampling, and baseline choices.
5. Artifact and physiological-confound controls.
6. Discriminant validity, engineering proxy, reliability, and traceability.

No experimental values are hand-entered. Source-data CSVs are written beside the
figures so each plotted value can be traced back to generated results.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle


COL = {
    "ink": "#121826",
    "slate": "#4D5968",
    "gray": "#737B88",
    "mid": "#B9C2CF",
    "light": "#E8EDF4",
    "pale": "#F8FAFC",
    "white": "#FFFFFF",
    "blue": "#315AA6",
    "cyan": "#00A7A5",
    "magenta": "#C63B73",
    "orange": "#E8742D",
    "amber": "#F0B25D",
    "violet": "#6E56CF",
    "green": "#3F8F6B",
}

STATE_ORDER = ["PreEarly", "PreWide", "PreLate", "PreControl", "FoG", "Post"]
STATE_LABEL = {
    "PreEarly": "-5 to -2",
    "PreWide": "-3 to 0",
    "PreLate": "-2 to 0",
    "PreControl": "-2 to -0.5",
    "FoG": "FoG",
    "Post": "Post",
}
SHORT_STATE_LABEL = {
    "PreEarly": "-5:-2",
    "PreWide": "-3:0",
    "PreLate": "-2:0",
    "PreControl": "-2:-0.5",
    "FoG": "FoG",
    "Post": "Post",
}
ROI_ORDER = ["frontal", "fronto_central", "central_motor", "parietal", "occipital", "parieto_occipital"]
ROI_LABEL = {
    "frontal": "F",
    "fronto_central": "FC",
    "central_motor": "M",
    "parietal": "P",
    "occipital": "O",
    "parieto_occipital": "PO",
}

EEG_CHANNEL_POS = {
    "FP1": (-0.36, 0.92),
    "FP2": (0.36, 0.92),
    "F7": (-0.82, 0.48),
    "F3": (-0.45, 0.53),
    "FZ": (0.00, 0.58),
    "F4": (0.45, 0.53),
    "F8": (0.82, 0.48),
    "FC5": (-0.66, 0.25),
    "FC1": (-0.22, 0.28),
    "FC2": (0.22, 0.28),
    "FC6": (0.66, 0.25),
    "C3": (-0.48, 0.00),
    "CZ": (0.00, 0.00),
    "C4": (0.48, 0.00),
    "CP5": (-0.66, -0.25),
    "CP1": (-0.22, -0.28),
    "CP2": (0.22, -0.28),
    "CP6": (0.66, -0.25),
    "P7": (-0.78, -0.50),
    "P3": (-0.45, -0.54),
    "PZ": (0.00, -0.59),
    "P4": (0.45, -0.54),
    "P8": (0.78, -0.50),
    "O1": (-0.30, -0.88),
    "O2": (0.30, -0.88),
}

ROI_CHANNELS = {
    "frontal": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "fronto_central": ["FZ", "CZ", "FC1", "FC2", "FC5", "FC6"],
    "central_motor": ["C3", "C4", "CZ"],
    "parietal": ["P3", "P4", "P7", "P8", "PZ", "CP1", "CP2", "CP5", "CP6"],
    "occipital": ["O1", "O2"],
    "parieto_occipital": ["P3", "P4", "P7", "P8", "PZ", "O1", "O2"],
}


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
    figdir = jne / "figures" / "main"
    srcdir = jne / "source_data" / "jne_main"
    for path in [figdir, srcdir, manuscript / "tables"]:
        path.mkdir(parents=True, exist_ok=True)
    return filtered, v2, raw_eeg, jne, manuscript, figdir, srcdir


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def fmt_rec(value: object) -> str:
    text = str(value)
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
    for col in ["recording_id", "subject_id"]:
        if col in df.columns:
            df[col] = df[col].map(fmt_rec)
    return df


def source(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def fmt_p(value: object) -> str:
    try:
        x = float(value)
    except Exception:
        return "NA"
    if not np.isfinite(x):
        return "NA"
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def p_label(value: object) -> str:
    txt = fmt_p(value)
    if txt.startswith("<"):
        return f"p{txt}"
    return f"p={txt}"


def fnum(value: object, ndigits: int = 2) -> str:
    try:
        x = float(value)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    return f"{x:.{ndigits}f}"


def panel(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.06) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10.3, fontweight="bold", color=COL["ink"])


def clean(ax: plt.Axes, grid: str | None = "x") -> None:
    ax.spines["left"].set_color(COL["ink"])
    ax.spines["bottom"].set_color(COL["ink"])
    ax.tick_params(colors=COL["ink"], labelcolor=COL["ink"])
    if grid:
        ax.grid(axis=grid, color=COL["light"], lw=0.44, alpha=0.85)
    ax.set_axisbelow(True)


def title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", pad=3.5, fontweight="bold", color=COL["ink"])


def savefig(fig: plt.Figure, out: Path) -> None:
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(out.with_suffix(suffix), dpi=500, bbox_inches="tight")
    plt.close(fig)


def write_source(srcdir: Path, name: str, **frames: pd.DataFrame) -> None:
    rows: list[pd.DataFrame] = []
    for block, frame in frames.items():
        if frame is None or len(frame) == 0:
            continue
        tmp = frame.copy()
        tmp.insert(0, "source_block", block)
        rows.append(tmp)
    if rows:
        pd.concat(rows, ignore_index=True, sort=False).to_csv(srcdir / f"{name}_source_data.csv", index=False)


def save_table(df: pd.DataFrame, manuscript: Path, stem: str, title_text: str) -> None:
    out_csv = manuscript / "tables" / f"{stem}.csv"
    out_md = manuscript / "tables" / f"{stem}.md"
    df.to_csv(out_csv, index=False)
    lines = [f"# {title_text}", ""]
    lines.append("| " + " | ".join(df.columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(df.columns)) + " |")
    for _, row in df.iterrows():
        vals = ["" if pd.isna(row[c]) else str(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(v.replace("|", "\\|") for v in vals) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def forest(
    ax: plt.Axes,
    df: pd.DataFrame,
    label_col: str,
    value_col: str = "mean_diff",
    lo_col: str = "ci_low",
    hi_col: str = "ci_high",
    xlab: str = "Effect vs NW",
    color_col: str | None = None,
    default_color: str = COL["cyan"],
    p_col: str | None = "fdr_p",
    direction_col: str | None = "direction_consistency",
    annotate: bool = True,
) -> None:
    plot = df.reset_index(drop=True).copy()
    y = np.arange(len(plot))[::-1]
    colors = plot[color_col].tolist() if color_col and color_col in plot else [default_color] * len(plot)
    ax.axvline(0, color=COL["mid"], lw=0.75, zorder=0)
    for yi, (_, row), c in zip(y, plot.iterrows(), colors):
        val = float(row[value_col])
        lo = float(row[lo_col])
        hi = float(row[hi_col])
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.35, solid_capstyle="round", alpha=0.94)
        ax.scatter([val], [yi], s=22, color=c, edgecolor=COL["white"], lw=0.44, zorder=4)
        if annotate and p_col and p_col in row.index:
            p_txt = p_label(row[p_col])
            if direction_col and direction_col in row.index and str(row[direction_col]) not in ["", "nan"]:
                p_txt += f"; {row[direction_col]}"
            ax.text(1.012, yi, p_txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.7, color=COL["slate"], clip_on=False)
    ax.set_yticks(y, plot[label_col])
    ax.set_xlabel(xlab)
    clean(ax, "x")


def stat_text(ax: plt.Axes, text: str, x: float = 0.02, y: float = 0.96, color: str = COL["slate"]) -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=5.9, color=color)


def dataset_summary(filtered: Path) -> pd.DataFrame:
    audit = read(filtered / "audit" / "recording_audit.csv")
    return pd.DataFrame(
        [
            {
                "participants": audit["subject_id"].nunique(),
                "recordings": audit["recording_id"].nunique(),
                "tasks": int(audit["n_tasks"].sum()),
                "fog_events": int(audit["n_fog_events"].sum()),
                "fog_duration_min": float(audit["fog_duration_sec"].sum() / 60.0),
                "source_csv": source(filtered / "audit" / "recording_audit.csv"),
            }
        ]
    )


def draw_dataset_pipeline(ax: plt.Axes, summary: pd.DataFrame) -> None:
    ax.axis("off")
    vals = summary.iloc[0]
    items = [
        ("Participants", int(vals["participants"]), COL["blue"]),
        ("Recordings", int(vals["recordings"]), COL["cyan"]),
        ("Tasks", int(vals["tasks"]), COL["orange"]),
        ("FoG Events", int(vals["fog_events"]), COL["magenta"]),
    ]
    xs = [0.08, 0.37, 0.66, 0.94]
    for i, ((label, value, c), x) in enumerate(zip(items, xs)):
        ax.text(x, 0.75, f"{value}", transform=ax.transAxes, ha="center", va="center", fontsize=16.5, fontweight="bold", color=c)
        ax.text(x, 0.53, label, transform=ax.transAxes, ha="center", va="center", fontsize=5.15, color=COL["slate"])
        if i < len(items) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 0.095, 0.66),
                    (xs[i + 1] - 0.105, 0.66),
                    arrowstyle="-|>",
                    mutation_scale=7,
                    lw=0.65,
                    color=COL["mid"],
                    transform=ax.transAxes,
                )
            )
    ax.text(0.02, 0.29, f"FoG Duration {float(vals['fog_duration_min']):.1f} min", transform=ax.transAxes, ha="left", fontsize=7.4, color=COL["ink"])
    ax.text(0.02, 0.12, "Recursive Task Audit -> Event Extraction -> Epoch Index -> EEG Connectivity Features", transform=ax.transAxes, ha="left", fontsize=5.9, color=COL["gray"])


def draw_event_windows(ax: plt.Axes) -> pd.DataFrame:
    ax.axis("off")
    windows = pd.DataFrame(
        [
            {"state": "PreEarly", "start_sec": -5.0, "end_sec": -2.0, "color": COL["gray"]},
            {"state": "PreLate", "start_sec": -2.0, "end_sec": 0.0, "color": COL["cyan"]},
            {"state": "PreControl", "start_sec": -2.0, "end_sec": -0.5, "color": COL["magenta"]},
            {"state": "FoG", "start_sec": 0.0, "end_sec": 3.0, "color": COL["orange"]},
            {"state": "Post", "start_sec": 0.0, "end_sec": 3.0, "color": COL["mid"]},
        ]
    )
    xmin, xmax = -5.5, 3.5
    y0 = 0.48
    ax.plot([0.08, 0.92], [y0, y0], color=COL["ink"], lw=0.75, transform=ax.transAxes)
    for t in [-5, -2, -0.5, 0, 3]:
        x = 0.08 + (t - xmin) / (xmax - xmin) * 0.84
        ax.plot([x, x], [y0 - 0.04, y0 + 0.04], color=COL["ink"], lw=0.55, transform=ax.transAxes)
        tick_y = y0 - 0.18 if t == -0.5 else y0 - 0.12
        ax.text(x, tick_y, f"{t:g}", transform=ax.transAxes, ha="center", va="top", fontsize=5.8, color=COL["gray"])
    spans = [
        ("PreEarly", -5, -2, COL["gray"], 0.58),
        ("PreLate", -2, 0, COL["cyan"], 0.70),
        ("PreControl", -2, -0.5, COL["magenta"], 0.82),
        ("FoG", 0, 3, COL["orange"], 0.58),
    ]
    for state, start, end, c, y in spans:
        x0 = 0.08 + (start - xmin) / (xmax - xmin) * 0.84
        x1 = 0.08 + (end - xmin) / (xmax - xmin) * 0.84
        ax.add_patch(Rectangle((x0, y), x1 - x0, 0.055, transform=ax.transAxes, color=c, alpha=0.25, lw=0))
        ax.text((x0 + x1) / 2, y + 0.075, SHORT_STATE_LABEL.get(state, state), transform=ax.transAxes, ha="center", va="bottom", fontsize=5.7, color=c)
    x_on = 0.08 + (0 - xmin) / (xmax - xmin) * 0.84
    ax.plot([x_on, x_on], [0.46, 0.92], transform=ax.transAxes, color=COL["ink"], lw=0.7, ls="--")
    ax.text(x_on, 0.94, "FoG onset", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.1, color=COL["ink"])
    return windows


def draw_pfci_components(ax: plt.Axes) -> pd.DataFrame:
    ax.axis("off")
    components = pd.DataFrame(
        [
            ["z1", "low-beta", "Global wPLI"],
            ["z2", "low-beta", "Frontal-fronto-central"],
            ["z3", "low-beta", "Fronto-central-motor"],
            ["z4", "alpha", "Frontal-fronto-central"],
            ["z5", "alpha", "Parieto-occipital"],
        ],
        columns=["component", "band", "connection"],
    )
    for i, row in components.iterrows():
        y = 0.82 - i * 0.13
        c = COL["blue"] if row["band"] == "low-beta" else COL["cyan"]
        band_label = "Low-beta" if row["band"] == "low-beta" else "Alpha"
        ax.text(0.03, y, row["component"], transform=ax.transAxes, ha="left", va="center", fontsize=7.0, fontweight="bold", color=COL["ink"])
        ax.add_patch(Rectangle((0.16, y - 0.035), 0.20, 0.07, transform=ax.transAxes, color=c, alpha=0.13, lw=0))
        ax.text(0.26, y, band_label, transform=ax.transAxes, ha="center", va="center", fontsize=5.9, color=c)
        ax.text(0.41, y, row["connection"], transform=ax.transAxes, ha="left", va="center", fontsize=6.2, color=COL["ink"])
    ax.text(0.03, 0.08, "Within each recording: NW-standardized component z-scores\nPFCI = mean(z1, z2, z3, z4, z5)", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1, color=COL["slate"])
    return components


def draw_framework_timeline(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> pd.DataFrame:
    windows = pd.DataFrame(
        [
            {"state": "PreEarly", "start_sec": -5.0, "end_sec": -2.0, "color": COL["gray"]},
            {"state": "PreLate", "start_sec": -2.0, "end_sec": 0.0, "color": COL["cyan"]},
            {"state": "PreControl", "start_sec": -2.0, "end_sec": -0.5, "color": COL["magenta"]},
            {"state": "FoG", "start_sec": 0.0, "end_sec": 3.0, "color": COL["orange"]},
        ]
    )
    xmin, xmax = -5.5, 3.3
    y_axis = y0 + h * 0.33
    ax.plot([x0, x0 + w], [y_axis, y_axis], color=COL["ink"], lw=0.65, transform=ax.transAxes)
    for t in [-5, -2, -0.5, 0, 3]:
        x = x0 + (t - xmin) / (xmax - xmin) * w
        ax.plot([x, x], [y_axis - h * 0.10, y_axis + h * 0.10], color=COL["ink"], lw=0.46, transform=ax.transAxes)
        ax.text(x, y_axis - h * 0.20, f"{t:g}", transform=ax.transAxes, ha="center", va="top", fontsize=4.8, color=COL["gray"])
    y_map = {"PreEarly": 0.50, "PreLate": 0.66, "PreControl": 0.81, "FoG": 0.50}
    for _, row in windows.iterrows():
        x_left = x0 + (row["start_sec"] - xmin) / (xmax - xmin) * w
        x_right = x0 + (row["end_sec"] - xmin) / (xmax - xmin) * w
        y = y0 + h * y_map[row["state"]]
        ax.add_patch(Rectangle((x_left, y), x_right - x_left, h * 0.08, transform=ax.transAxes, color=row["color"], alpha=0.24, lw=0))
        ax.text((x_left + x_right) / 2, y + h * 0.11, SHORT_STATE_LABEL[row["state"]], transform=ax.transAxes, ha="center", va="bottom", fontsize=4.8, color=row["color"])
    x_on = x0 + (0 - xmin) / (xmax - xmin) * w
    ax.plot([x_on, x_on], [y_axis - h * 0.05, y0 + h * 0.95], color=COL["ink"], lw=0.65, ls="--", transform=ax.transAxes)
    ax.text(x_on + w * 0.02, y0 + h * 0.94, "FoG Onset", transform=ax.transAxes, ha="left", va="top", fontsize=5.0, color=COL["ink"])
    return windows


def draw_framework_connectivity(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> pd.DataFrame:
    components = pd.DataFrame(
        [
            ["z1", "Low-beta", "Global wPLI"],
            ["z2", "Low-beta", "Frontal-FC"],
            ["z3", "Low-beta", "FC-Motor"],
            ["z4", "Alpha", "Frontal-FC"],
            ["z5", "Alpha", "Parieto-occipital"],
        ],
        columns=["component", "band", "connection"],
    )
    cx, cy = x0 + w * 0.26, y0 + h * 0.54
    ax.add_patch(plt.Circle((cx, cy), h * 0.32, transform=ax.transAxes, facecolor=COL["pale"], edgecolor=COL["mid"], lw=0.7))
    roi_pts = {
        "F": (cx, cy + h * 0.20),
        "FC": (cx, cy + h * 0.08),
        "M": (cx, cy - h * 0.03),
        "PO": (cx, cy - h * 0.20),
    }
    for label, (px, py) in roi_pts.items():
        ax.text(px, py, label, transform=ax.transAxes, ha="center", va="center", fontsize=5.6, fontweight="bold", color=COL["ink"])
    ax.plot([roi_pts["F"][0], roi_pts["FC"][0]], [roi_pts["F"][1], roi_pts["FC"][1]], transform=ax.transAxes, color=COL["blue"], lw=1.8, solid_capstyle="round")
    ax.plot([roi_pts["FC"][0], roi_pts["M"][0]], [roi_pts["FC"][1], roi_pts["M"][1]], transform=ax.transAxes, color=COL["blue"], lw=1.5, solid_capstyle="round")
    ax.plot([roi_pts["F"][0] + w * 0.025, roi_pts["FC"][0] + w * 0.025], [roi_pts["F"][1], roi_pts["FC"][1]], transform=ax.transAxes, color=COL["cyan"], lw=1.5, solid_capstyle="round")
    ax.plot([roi_pts["M"][0], roi_pts["PO"][0]], [roi_pts["M"][1], roi_pts["PO"][1]], transform=ax.transAxes, color=COL["cyan"], lw=1.7, solid_capstyle="round")
    ax.text(x0 + w * 0.52, y0 + h * 0.70, "Alpha / Low-beta\nwPLI Components", transform=ax.transAxes, ha="left", va="center", fontsize=5.7, color=COL["ink"])
    ax.text(x0 + w * 0.52, y0 + h * 0.43, "Within-recording\nNW Standardization", transform=ax.transAxes, ha="left", va="center", fontsize=5.2, color=COL["slate"])
    ax.text(x0 + w * 0.52, y0 + h * 0.21, "PFCI = Mean(z1-z5)", transform=ax.transAxes, ha="left", va="center", fontsize=5.7, color=COL["magenta"], fontweight="bold")
    return components


def draw_integrated_framework(ax: plt.Axes, summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ax.axis("off")
    vals = summary.iloc[0]
    nodes = pd.DataFrame(
        [
            {
                "step": "Public Dataset",
                "description": f"{int(vals['participants'])} participants; {int(vals['recordings'])} recordings; {int(vals['tasks'])} tasks; {int(vals['fog_events'])} FoG events",
            },
            {"step": "Event-Aligned Design", "description": "NW, pre-FoG, FoG, and post-FoG windows around observed FoG onset/offset labels"},
            {"step": "EEG Connectivity Index", "description": "Predefined alpha/low-beta sensor-space wPLI components standardized to NW"},
            {"step": "Validation Logic", "description": "Temporal specificity, channel-pair validation, robustness checks, artifact controls, and decoding boundary"},
        ]
    )
    x_edges = [0.02, 0.27, 0.52, 0.77]
    widths = [0.22, 0.22, 0.22, 0.21]
    colors = [COL["blue"], COL["cyan"], COL["magenta"], COL["orange"]]
    for i, (x, w, color) in enumerate(zip(x_edges, widths, colors)):
        ax.add_patch(Rectangle((x, 0.16), w, 0.68, transform=ax.transAxes, facecolor=COL["pale"], edgecolor=COL["light"], lw=0.7))
        ax.text(x + 0.02, 0.78, nodes.loc[i, "step"], transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=COL["ink"])
        ax.plot([x + 0.02, x + w - 0.02], [0.72, 0.72], transform=ax.transAxes, color=color, lw=1.6, solid_capstyle="round")
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + w + 0.01, 0.50), (x_edges[i + 1] - 0.012, 0.50), arrowstyle="-|>", mutation_scale=8, lw=0.65, color=COL["mid"], transform=ax.transAxes))

    ax.text(0.04, 0.61, f"{int(vals['participants'])}", transform=ax.transAxes, ha="left", va="center", fontsize=13.0, color=COL["blue"], fontweight="bold")
    ax.text(0.115, 0.61, f"{int(vals['recordings'])}", transform=ax.transAxes, ha="left", va="center", fontsize=13.0, color=COL["cyan"], fontweight="bold")
    ax.text(0.18, 0.61, f"{int(vals['tasks'])}", transform=ax.transAxes, ha="left", va="center", fontsize=13.0, color=COL["orange"], fontweight="bold")
    ax.text(0.04, 0.44, "Participants  Recordings  Tasks", transform=ax.transAxes, ha="left", va="center", fontsize=4.9, color=COL["slate"])
    ax.text(0.04, 0.31, f"{int(vals['fog_events'])} FoG events; {float(vals['fog_duration_min']):.1f} min", transform=ax.transAxes, ha="left", va="center", fontsize=5.6, color=COL["ink"])

    windows = draw_framework_timeline(ax, 0.295, 0.27, 0.165, 0.40)
    components = draw_framework_connectivity(ax, 0.535, 0.24, 0.18, 0.46)

    ax.text(0.79, 0.61, "Core Question", transform=ax.transAxes, ha="left", va="center", fontsize=5.8, color=COL["ink"], fontweight="bold")
    ax.text(0.79, 0.49, "Does PFCI quantify a late\npre-freezing brain state?", transform=ax.transAxes, ha="left", va="center", fontsize=5.5, color=COL["slate"])
    ax.text(0.79, 0.31, "Claim Boundaries", transform=ax.transAxes, ha="left", va="center", fontsize=5.8, color=COL["ink"], fontweight="bold")
    ax.text(0.79, 0.235, "Measurement candidate;\nnot a clinical predictor", transform=ax.transAxes, ha="left", va="center", fontsize=5.35, color=COL["slate"])
    return nodes, windows, components


def figure1(filtered: Path, v2: Path, figdir: Path, srcdir: Path) -> None:
    summary = dataset_summary(filtered)
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0].to_frame().T
    feat = read(v2 / "features" / "pfci_v2_epoch_roi_cap10.csv")
    rec = feat[feat["state"].isin(["NW", "PreLate"])].groupby(["recording_id", "state"])["PFCI_v2"].mean().unstack().dropna().reset_index()
    rec["diff"] = rec["PreLate"] - rec["NW"]

    fig = plt.figure(figsize=(7.2, 4.85))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[0.96, 1.34], width_ratios=[1.25, 1.0, 1.05], wspace=0.45, hspace=0.34)

    ax = fig.add_subplot(gs[0, :])
    panel(ax, "A", -0.045, 1.06)
    title(ax, "Study framework and PFCI logic")
    framework_nodes, windows, components = draw_integrated_framework(ax, summary)

    ax = fig.add_subplot(gs[1, :2])
    panel(ax, "B", -0.055, 1.04)
    title(ax, "Recording-level primary contrast")
    for _, row in rec.iterrows():
        c = COL["cyan"] if row["diff"] > 0 else COL["gray"]
        ax.plot([0, 1], [row["NW"], row["PreLate"]], color=c, alpha=0.35, lw=0.85)
        ax.scatter([0, 1], [row["NW"], row["PreLate"]], s=13, color=c, edgecolor=COL["white"], lw=0.32, zorder=3)
    means = rec[["NW", "PreLate"]].mean()
    ax.plot([0, 1], [means["NW"], means["PreLate"]], color=COL["magenta"], lw=2.2, zorder=4)
    ax.scatter([0, 1], [means["NW"], means["PreLate"]], s=46, color=COL["magenta"], edgecolor=COL["white"], lw=0.50, zorder=5)
    ax.set_xticks([0, 1], ["NW", "Late pre-FoG"])
    ax.set_ylabel("PFCI")
    clean(ax, "y")
    stat = primary.iloc[0]
    stat_text(ax, f"Delta={float(stat['mean_diff']):.3f}; 95% CI [{float(stat['ci_low']):.3f}, {float(stat['ci_high']):.3f}]; FDR {p_label(stat['fdr_p'])}; {stat['direction_consistency']}", y=0.96)

    ax = fig.add_subplot(gs[1, 2])
    panel(ax, "C", -0.12, 1.04)
    title(ax, "Planned effect estimate")
    p = primary.copy()
    p["label"] = "Late pre-FoG PFCI"
    p["color"] = COL["magenta"]
    forest(ax, p, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)
    ax.set_xlim(min(-0.08, float(stat["ci_low"]) - 0.12), float(stat["ci_high"]) + 0.17)
    stat_text(ax, f"FDR {p_label(stat['fdr_p'])}; {stat['direction_consistency']}", y=0.92)
    stat_text(ax, "Planned window: -2 to 0 s", y=0.08)

    write_source(srcdir, "JNE_Figure1", dataset_summary=summary, framework_nodes=framework_nodes, event_windows=windows, components=components, recording_means=rec, primary_stats=primary)
    savefig(fig, figdir / "JNE_Figure1_dataset_to_pfci_measurement")


def figure2(v2: Path, figdir: Path, srcdir: Path) -> None:
    stats = read(v2 / "statistics" / "pfci_v2_state_specificity_stats.csv")
    stats = stats[stats["state"].isin(STATE_ORDER)].copy()
    stats["order"] = stats["state"].map({s: i for i, s in enumerate(STATE_ORDER)})
    stats = stats.sort_values("order")
    stats["label"] = stats["state"].map(STATE_LABEL)
    stats["color"] = stats["state"].map({"PreLate": COL["cyan"], "PreControl": COL["magenta"], "FoG": COL["orange"]}).fillna(COL["gray"])
    rec = read(v2 / "source_data" / "FigureV2_2_state_recording_diffs.csv")
    rec = rec[rec["state"].isin(STATE_ORDER)].copy()
    sliding = read(v2 / "source_data" / "FigureV2_S5_sliding_source_data.csv")
    paired = read(v2 / "features" / "pfci_v2_epoch_roi_cap10.csv")
    paired = paired[paired["state"].isin(["NW", "PreLate"])].groupby(["recording_id", "state"])["PFCI_v2"].mean().unstack().dropna().reset_index()
    paired["diff"] = paired["PreLate"] - paired["NW"]

    fig = plt.figure(figsize=(7.2, 5.25))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.18, 1.0], wspace=0.45, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Event-aligned PFCI trajectory")
    sliding = sliding.sort_values("window_mid_sec")
    ax.axhline(0, color=COL["mid"], lw=0.75)
    ax.axvline(0, color=COL["ink"], lw=0.75, ls="--")
    ax.fill_between(sliding["window_mid_sec"], sliding["ci_low"], sliding["ci_high"], color=COL["cyan"], alpha=0.10, lw=0)
    ax.plot(sliding["window_mid_sec"], sliding["mean_diff"], color=COL["cyan"], lw=1.9)
    ax.scatter(sliding["window_mid_sec"], sliding["mean_diff"], s=17, color=COL["cyan"], edgecolor=COL["white"], lw=0.40, zorder=3)
    ax.axvspan(-2, 0, color=COL["magenta"], alpha=0.06, lw=0)
    ax.text(-1, 0.97, "Planned late pre-FoG", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.6, color=COL["magenta"])
    ax.set_xlabel("Window midpoint relative to FoG onset (s)")
    ax.set_ylabel("Delta PFCI vs NW")
    clean(ax, "y")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Paired state shift by recording")
    for _, row in paired.iterrows():
        c = COL["cyan"] if row["diff"] > 0 else COL["gray"]
        ax.plot([0, 1], [row["NW"], row["PreLate"]], color=c, alpha=0.42, lw=0.9)
        ax.scatter([0, 1], [row["NW"], row["PreLate"]], s=13, color=c, edgecolor=COL["white"], lw=0.32, zorder=3)
    means = paired[["NW", "PreLate"]].mean()
    ax.plot([0, 1], [means["NW"], means["PreLate"]], color=COL["magenta"], lw=2.2, zorder=4)
    ax.scatter([0, 1], [means["NW"], means["PreLate"]], s=46, color=COL["magenta"], edgecolor=COL["white"], lw=0.50, zorder=5)
    ax.set_xticks([0, 1], ["NW", "Late\npre-FoG"])
    ax.set_ylabel("Recording mean PFCI")
    clean(ax, "y")
    stat_text(ax, f"{int((paired['diff'] > 0).sum())}/{len(paired)} recordings positive", y=0.96)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Window-specific effect estimates")
    forest(ax, stats, "label", color_col="color", xlab="Delta PFCI vs NW", direction_col=None)
    ax.set_xlim(min(-0.38, stats["ci_low"].min() - 0.08), max(1.25, stats["ci_high"].max() + 0.12))

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Recording x window effect map")
    pivot = rec.pivot(index="recording_id", columns="state", values="diff").reindex(columns=STATE_ORDER)
    cmap = LinearSegmentedColormap.from_list("jne_div", [COL["blue"], COL["white"], COL["magenta"]])
    vmax = float(np.nanpercentile(np.abs(pivot.to_numpy()), 95))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(STATE_ORDER)), [SHORT_STATE_LABEL[s] for s in STATE_ORDER], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Delta PFCI", fontsize=6.4)
    cbar.ax.tick_params(labelsize=6.0, length=2)

    write_source(srcdir, "JNE_Figure2", sliding_trajectory=sliding, paired_recording_shift=paired, temporal_stats=stats, recording_window_diffs=rec)
    savefig(fig, figdir / "JNE_Figure2_temporal_specificity")


def roi_matrix(stats: pd.DataFrame, band: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    mat = pd.DataFrame(np.nan, index=ROI_ORDER, columns=ROI_ORDER)
    sig = pd.DataFrame(False, index=ROI_ORDER, columns=ROI_ORDER)
    sub = stats[stats["band"].eq(band)]
    for _, row in sub.iterrows():
        a, b = row["roi_a"], row["roi_b"]
        if a in mat.index and b in mat.columns:
            mat.loc[a, b] = float(row["mean_diff"])
            mat.loc[b, a] = float(row["mean_diff"])
            sig.loc[a, b] = bool(float(row["fdr_p"]) < 0.05)
            sig.loc[b, a] = bool(float(row["fdr_p"]) < 0.05)
    return mat, sig


def draw_roi_heat(ax: plt.Axes, stats: pd.DataFrame, band: str, cmap, vmax: float) -> None:
    mat, sig = roi_matrix(stats, band)
    im = ax.imshow(mat.to_numpy(), cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(ROI_ORDER)), [ROI_LABEL[x] for x in ROI_ORDER], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(ROI_ORDER)), [ROI_LABEL[x] for x in ROI_ORDER])
    ax.set_title(band.replace("_", "-"), loc="left", pad=2.5, fontsize=7.4, fontweight="bold")
    ax.tick_params(length=0)
    for i in range(len(ROI_ORDER)):
        for j in range(len(ROI_ORDER)):
            val = mat.iloc[i, j]
            if np.isfinite(val) and sig.iloc[i, j]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=7.0, color=COL["ink"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def direction_fraction(value: object) -> float:
    text = str(value)
    if "/" not in text:
        return np.nan
    left, right = text.split("/", 1)
    try:
        return float(left) / float(right)
    except Exception:
        return np.nan


def roi_centroid(roi: str) -> tuple[float, float]:
    chans = ROI_CHANNELS.get(roi, [])
    pts = np.array([EEG_CHANNEL_POS[ch] for ch in chans if ch in EEG_CHANNEL_POS], dtype=float)
    if len(pts) == 0:
        return (0.0, 0.0)
    return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))


def draw_sensor_connectome(ax: plt.Axes, roi_stats: pd.DataFrame) -> pd.DataFrame:
    """Draw a sensor-space projection of ROI-level wPLI effects.

    The plotted effect magnitudes come from ROI-pair statistics. Sensor
    coordinates and ROI membership are fixed visualization metadata, not source
    localization estimates.
    """
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.26, 1.26)
    ax.set_ylim(-1.30, 1.44)
    ax.add_patch(plt.Circle((0, 0), 1.05, facecolor=COL["pale"], edgecolor=COL["mid"], lw=0.9, zorder=0))
    ax.plot([0, -0.065, 0.065, 0], [1.04, 1.15, 1.15, 1.04], color=COL["mid"], lw=0.9, zorder=1)
    ax.plot([-1.04, -1.14, -1.04], [0.10, 0.00, -0.10], color=COL["mid"], lw=0.9, zorder=1)
    ax.plot([1.04, 1.14, 1.04], [0.10, 0.00, -0.10], color=COL["mid"], lw=0.9, zorder=1)

    edge_specs = [
        ("low_beta", "frontal", "fronto_central", "low-beta F-FC"),
        ("low_beta", "fronto_central", "central_motor", "low-beta FC-M"),
        ("alpha", "frontal", "fronto_central", "alpha F-FC"),
        ("alpha", "parietal", "occipital", "alpha P-O"),
    ]
    edge_rows = []
    roi_stats = roi_stats.copy()
    max_abs = max(1e-6, float(np.nanmax(np.abs(roi_stats["mean_diff"].astype(float)))))
    for band, roi_a, roi_b, label in edge_specs:
        sub = roi_stats[
            roi_stats["band"].eq(band)
            & (
                (roi_stats["roi_a"].eq(roi_a) & roi_stats["roi_b"].eq(roi_b))
                | (roi_stats["roi_a"].eq(roi_b) & roi_stats["roi_b"].eq(roi_a))
            )
        ]
        if sub.empty:
            continue
        row = sub.iloc[0]
        x0, y0 = roi_centroid(roi_a)
        x1, y1 = roi_centroid(roi_b)
        val = float(row["mean_diff"])
        color = COL["blue"] if band == "low_beta" else COL["cyan"]
        lw = 0.80 + 2.75 * abs(val) / max_abs
        alpha = 0.58 + 0.25 * (float(row["fdr_p"]) < 0.10)
        if roi_a == "frontal" and roi_b == "fronto_central":
            rad = 0.28 if band == "alpha" else -0.28
        else:
            rad = 0.18 if y0 >= y1 else -0.18
        patch = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-",
            color=color,
            lw=lw,
            alpha=alpha,
            zorder=2,
            capstyle="round",
        )
        ax.add_patch(patch)
        edge_rows.append(
            {
                "band": band,
                "roi_a": roi_a,
                "roi_b": roi_b,
                "visual_label": label,
                "mean_diff": val,
                "fdr_p": float(row["fdr_p"]),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
            }
        )

    for roi, chans in ROI_CHANNELS.items():
        pts = np.array([EEG_CHANNEL_POS[ch] for ch in chans if ch in EEG_CHANNEL_POS], dtype=float)
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=14, color=COL["white"], edgecolor=COL["mid"], lw=0.50, zorder=3)

    for ch, (x, y) in EEG_CHANNEL_POS.items():
        c = COL["ink"] if ch in ["FZ", "CZ", "PZ"] else COL["slate"]
        ax.text(x, y - 0.035, ch, ha="center", va="top", fontsize=4.2, color=c, zorder=4)

    for roi in ["frontal", "fronto_central", "central_motor", "parietal", "occipital"]:
        x, y = roi_centroid(roi)
        ax.text(x, y + 0.075, ROI_LABEL[roi], ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=COL["ink"], zorder=5)

    ax.plot([-1.04, -0.76], [-1.02, -1.02], color=COL["blue"], lw=2.1, solid_capstyle="round")
    ax.text(-0.70, -1.02, "Low-beta PFCI edge", ha="left", va="center", fontsize=5.4, color=COL["slate"])
    ax.plot([-1.04, -0.76], [-1.12, -1.12], color=COL["cyan"], lw=2.1, solid_capstyle="round")
    ax.text(-0.70, -1.12, "Alpha PFCI edge", ha="left", va="center", fontsize=5.4, color=COL["slate"])
    ax.text(0.0, -1.24, "Sensor-space ROI projection; not source localization\nEdge thickness = ROI-pair Delta wPLI", ha="center", va="top", fontsize=5.1, color=COL["slate"])
    return pd.DataFrame(edge_rows)


def draw_component_radar(ax: plt.Axes, comps: pd.DataFrame) -> pd.DataFrame:
    comp_plot = comps[comps["state"].eq("PreLate")].copy()
    order = ["low-beta global", "low-beta F-FC", "low-beta FC-M", "alpha F-FC", "alpha P-O"]
    comp_plot["label"] = pd.Categorical(comp_plot["label"], order, ordered=True)
    comp_plot = comp_plot.sort_values("label").reset_index(drop=True)
    values = comp_plot["mean_diff"].astype(float).to_numpy()
    upper = comp_plot["ci_high"].astype(float).to_numpy()
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    closed_angles = np.r_[angles, angles[0]]
    closed_values = np.r_[values, values[0]]
    closed_upper = np.r_[upper, upper[0]]
    ax.plot(closed_angles, closed_upper, color=COL["mid"], lw=0.8, ls="--")
    ax.fill(closed_angles, closed_values, color=COL["magenta"], alpha=0.10)
    ax.plot(closed_angles, closed_values, color=COL["magenta"], lw=1.7)
    ax.scatter(angles, values, s=20, color=[COL["blue"], COL["blue"], COL["blue"], COL["cyan"], COL["cyan"]], edgecolor=COL["white"], lw=0.45, zorder=3)
    ax.set_xticks(angles, ["Beta\nGlobal", "Beta\nF-FC", "Beta\nFC-M", "Alpha\nF-FC", "Alpha\nP-O"])
    ax.tick_params(axis="x", pad=0, labelsize=5.7)
    ax.set_ylim(0, max(1.0, float(np.nanmax(upper)) * 1.05))
    ax.set_yticks([0.4, 0.8, 1.2])
    ax.set_yticklabels(["0.4", "0.8", "1.2"], fontsize=5.4)
    ax.grid(color=COL["light"], lw=0.55)
    ax.spines["polar"].set_color(COL["mid"])
    comp_plot["radar_angle"] = angles
    return comp_plot


def robustness_landscape(primary: pd.DataFrame, cp: pd.DataFrame, metric: pd.DataFrame, sampling: pd.DataFrame, raw: pd.DataFrame, raw_cp: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    label_maps = {
        "PFCI v2 ROI-average": "ROI-average",
        "PFCI v2 channel-pair": "Channel-pair",
        "imaginary_coherence": "imaginary coherence",
        "raw_average_ref": "average ref",
        "raw_io_emg_regressed": "IO/EMG regressed",
        "raw_mastoid": "mastoid ref",
        "raw_no_mastoid": "stored ref",
        "within_recording_NW": "within recording",
        "pooled_NW": "pooled NW",
        "leave_one_recording_NW": "leave-one recording",
        "leave_one_subject_NW": "leave-one subject",
    }

    def add(frame: pd.DataFrame, family: str, label_col: str = "label", state: str | None = "PreLate") -> None:
        use = frame.copy()
        if state is not None and "state" in use.columns:
            use = use[use["state"].eq(state)]
        for _, row in use.iterrows():
            label = str(row[label_col])
            label = label_maps.get(label, label.replace("_", " "))
            if family == "Raw channel-pair":
                label = f"CP {label}"
            elif family == "Raw ROI preprocessing":
                label = f"ROI {label}"
            label = label[:1].upper() + label[1:]
            rows.append(
                {
                    "family": family,
                    "label": label,
                    "mean_diff": float(row["mean_diff"]),
                    "ci_low": float(row["ci_low"]),
                    "ci_high": float(row["ci_high"]),
                    "fdr_p": float(row.get("fdr_p", row.get("wilcoxon_p", np.nan))),
                    "direction_consistency": row.get("direction_consistency", ""),
                }
            )

    add(primary, "PFCI implementation")
    add(cp, "PFCI implementation")
    add(metric, "Connectivity metric")
    add(sampling, "Sampling")
    add(raw, "Raw ROI preprocessing", label_col="variant")
    add(raw_cp, "Raw channel-pair", label_col="variant")
    add(baseline, "NW baseline")
    out = pd.DataFrame(rows)
    family_order = {
        "PFCI implementation": 0,
        "Connectivity metric": 1,
        "Sampling": 2,
        "Raw ROI preprocessing": 3,
        "Raw channel-pair": 4,
        "NW baseline": 5,
    }
    out["family_order"] = out["family"].map(family_order)
    out = out.sort_values(["family_order", "label"]).reset_index(drop=True)
    return out


def draw_robustness_landscape(ax: plt.Axes, landscape: pd.DataFrame) -> None:
    families = list(landscape["family"].drop_duplicates())
    mat = pd.DataFrame(np.nan, index=landscape["label"], columns=families)
    sig = pd.DataFrame(False, index=landscape["label"], columns=families)
    for _, row in landscape.iterrows():
        mat.loc[row["label"], row["family"]] = row["mean_diff"]
        sig.loc[row["label"], row["family"]] = bool(row["fdr_p"] < 0.05)
    cmap = LinearSegmentedColormap.from_list("robust", [COL["pale"], "#C9E3E1", COL["cyan"], COL["magenta"]])
    vmax = max(0.75, float(np.nanpercentile(mat.to_numpy(), 95)))
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(np.arange(len(families)), families, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(mat.index)), mat.index)
    ax.tick_params(length=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}" + ("*" if sig.iloc[i, j] else ""), ha="center", va="center", fontsize=5.2, color=COL["ink"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.030, pad=0.012)
    cbar.set_label("Delta PFCI / score", fontsize=6.1)
    cbar.ax.tick_params(labelsize=5.8, length=2)


def evidence_rows(primary: pd.Series, power: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "marker": "PFCI",
            "family": "Connectivity index",
            "effect": float(primary["cohens_dz"]),
            "fdr_p": float(primary["fdr_p"]),
            "direction_fraction": direction_fraction(primary["direction_consistency"]),
            "color": COL["magenta"],
        }
    ]
    for _, row in power.iterrows():
        rows.append(
            {
                "marker": str(row["label"]).replace("Fronto-central", "FC").replace("Central", "C"),
                "family": "Spectral power",
                "effect": float(row["cohens_dz"]),
                "fdr_p": float(row["fdr_p"]),
                "direction_fraction": direction_fraction(row["direction_consistency"]),
                "color": COL["gray"] if float(row["fdr_p"]) >= 0.05 else COL["cyan"],
            }
        )
    out = pd.DataFrame(rows)
    out["neg_log10_fdr"] = -np.log10(np.clip(out["fdr_p"].astype(float), 1e-12, 1))
    return out


def figure3(v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    roi = read(v2 / "statistics" / "pfci_v2_roi_pair_wpli_map_stats.csv")
    comps = read(v2 / "statistics" / "pfci_v2_component_stats.csv")
    subset = read(jne / "statistics" / "jne_alternative_index_subset_benchmark.csv")
    freq = read(jne / "statistics" / "jne_frequency_resolved_wpli_stats.csv")

    fig = plt.figure(figsize=(7.2, 5.35))
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.18, 0.92, 1.20], height_ratios=[1.05, 1.0], wspace=0.48, hspace=0.58)
    cmap = LinearSegmentedColormap.from_list("conn_div", [COL["blue"], COL["white"], COL["magenta"]])
    vmax = float(np.nanpercentile(np.abs(roi["mean_diff"].to_numpy()), 96))

    ax = fig.add_subplot(gs[:, 0])
    panel(ax, "A", -0.02, 1.02)
    connectome_edges = draw_sensor_connectome(ax, roi)
    ax.text(-1.18, 1.38, "Sensor-space connectivity projection", color=COL["ink"], fontsize=8.4, fontweight="bold", ha="left", va="top")

    ax = fig.add_subplot(gs[0, 1], projection="polar")
    panel(ax, "B", -0.18, 1.10)
    ax.set_title("Component profile", y=1.15, fontsize=7.8, fontweight="bold", color=COL["ink"])
    radar_source = draw_component_radar(ax, comps)

    ax = fig.add_subplot(gs[0, 2])
    panel(ax, "C", -0.10, 1.08)
    title(ax, "Component effect estimates")
    comp_plot = comps[comps["state"].eq("PreLate")].copy()
    comp_order = ["low-beta global", "low-beta F-FC", "low-beta FC-M", "alpha F-FC", "alpha P-O"]
    comp_plot["label"] = pd.Categorical(comp_plot["label"], comp_order, ordered=True)
    comp_plot = comp_plot.sort_values("label")
    comp_plot["plot_label"] = comp_plot["label"].astype(str).map(lambda x: x[:1].upper() + x[1:])
    comp_plot["color"] = comp_plot["component"].map(lambda x: COL["blue"] if str(x).startswith("low_beta") else COL["cyan"])
    forest(ax, comp_plot, "plot_label", color_col="color", xlab="Component z-score difference", annotate=False)
    ax.set_xlim(min(-0.22, comp_plot["ci_low"].min() - 0.08), comp_plot["ci_high"].max() + 0.18)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D", -0.18, 1.06)
    title(ax, "Component-subset benchmark")
    subset_plot = subset.copy()
    subset_plot["subset_size"] = subset_plot["n_components"].astype(int)
    sig = subset_plot["fdr_p"].astype(float) < 0.05
    rng = np.random.default_rng(20260528)
    x = subset_plot["subset_size"].to_numpy(dtype=float) + rng.uniform(-0.055, 0.055, len(subset_plot))
    ax.scatter(x[~sig], subset_plot.loc[~sig, "mean_diff"], s=14, color=COL["mid"], edgecolor=COL["white"], lw=0.30, alpha=0.82)
    ax.scatter(x[sig], subset_plot.loc[sig, "mean_diff"], s=17, color=COL["cyan"], edgecolor=COL["white"], lw=0.30, alpha=0.88)
    full_rows = subset_plot[subset_plot.get("is_full_pfci", 0).astype(int).eq(1)]
    full = full_rows.iloc[0] if len(full_rows) else subset_plot[subset_plot["subset_size"].eq(5)].iloc[0]
    ax.scatter([5], [float(full["mean_diff"])], s=58, color=COL["magenta"], edgecolor=COL["white"], lw=0.55, zorder=5)
    ax.text(4.55, float(full["mean_diff"]) + 0.10, "Full PFCI", fontsize=6.0, color=COL["magenta"])
    ax.axhline(0, color=COL["mid"], lw=0.7)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Number of PFCI components")
    ax.set_ylabel("Delta score vs NW")
    clean(ax, "y")
    stat_text(ax, f"{int(sig.sum())}/{len(sig)} subsets FDR<0.05", y=0.10)

    ax = fig.add_subplot(gs[1, 2])
    panel(ax, "E", -0.10, 1.06)
    title(ax, "Frequency-resolved context")
    conn_order = ["global", "frontal_frontocentral", "frontocentral_motor", "parietal_occipital"]
    conn_label = {"global": "Global", "frontal_frontocentral": "F-FC", "frontocentral_motor": "FC-M", "parietal_occipital": "P-O"}
    mat = freq.pivot(index="connection", columns="freq_mid", values="mean_diff").reindex(conn_order)
    vmax_f = float(np.nanpercentile(np.abs(mat.to_numpy()), 96))
    im2 = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=-vmax_f, vmax=vmax_f)
    ax.set_yticks(np.arange(len(conn_order)), [conn_label[x] for x in conn_order])
    ax.set_xticks(np.arange(len(mat.columns))[::2], [f"{int(x)}" for x in mat.columns[::2]], rotation=35, ha="right")
    ax.set_xlabel("Frequency midpoint (Hz)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.045, pad=0.02)
    cbar2.set_label("Delta z-wPLI", fontsize=6.4)
    cbar2.ax.tick_params(labelsize=6.0, length=2)

    write_source(srcdir, "JNE_Figure3", sensor_connectome_edges=connectome_edges, component_radar=radar_source, roi_pair_wpli=roi, component_effects=comps, component_subset_benchmark=subset, frequency_resolved_wpli=freq)
    savefig(fig, figdir / "JNE_Figure3_connectivity_architecture")


def figure4(v2: Path, raw_eeg: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0].to_frame().T
    cp = read(v2 / "statistics" / "pfci_v2_channel_pair_stats.csv")
    metric = read(v2 / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv")
    sampling = read(v2 / "statistics" / "pfci_v2_sampling_stats.csv")
    raw = read(raw_eeg / "statistics" / "pfci_raw_preprocessing_sensitivity_stats.csv")
    raw_cp = read(jne / "statistics" / "jne_raw_channel_pair_stats.csv")
    baseline = read(jne / "statistics" / "jne_cross_baseline_generalization_stats.csv")
    loro = read(v2 / "statistics" / "pfci_v2_leave_one_recording_out.csv")
    loso = read(v2 / "statistics" / "pfci_v2_leave_one_subject_out.csv")
    landscape = robustness_landscape(primary, cp, metric, sampling, raw, raw_cp, baseline)

    fig = plt.figure(figsize=(7.2, 5.45))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0], wspace=0.55, hspace=0.62)

    ax = fig.add_subplot(gs[0, :])
    panel(ax, "A")
    title(ax, "Robustness landscape across analysis choices")
    draw_robustness_landscape(ax, landscape)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "B")
    title(ax, "Implementation and raw EEG validation")
    metric_plot = metric.copy()
    metric_plot["label"] = metric_plot["label"].replace({"imaginary_coherence": "Imaginary coherence"})
    impl = pd.concat(
        [
            primary.assign(label="ROI-average", color=COL["blue"]),
            cp.assign(label="Channel-pair", color=COL["cyan"]),
            metric_plot.assign(color=COL["gray"]),
            raw[raw["state"].eq("PreLate") & raw["variant"].isin(["raw_mastoid", "raw_io_emg_regressed"])].assign(
                label=lambda d: d["variant"].map({"raw_mastoid": "Mastoid ref", "raw_io_emg_regressed": "IO/EMG regressed"}),
                color=COL["orange"],
            ),
            raw_cp[raw_cp["state"].eq("PreLate") & raw_cp["variant"].isin(["raw_mastoid"])].assign(label="Raw channel-pair", color=COL["magenta"]),
        ],
        ignore_index=True,
        sort=False,
    )
    forest(ax, impl, "label", color_col="color", xlab="Delta score vs NW", annotate=False)
    ax.set_xlim(0, max(impl["ci_high"].astype(float)) + 0.18)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "C")
    title(ax, "Sampling, baseline, and influence stability")
    for x0, frame, color, label in [
        (0, sampling, COL["cyan"], "Sampling"),
        (1, baseline, COL["magenta"], "Baseline"),
    ]:
        vals = frame["mean_diff"].astype(float).to_numpy()
        jitter = np.linspace(-0.15, 0.15, len(vals))
        ax.scatter(np.full(len(vals), x0) + jitter, vals, color=color, s=19, edgecolor=COL["white"], lw=0.35, label=label, zorder=3, alpha=0.90)
        ax.plot([x0 - 0.19, x0 + 0.19], [np.nanmean(vals), np.nanmean(vals)], color=color, lw=1.6)
    ax.scatter(np.full(len(loro), 2) - 0.06, loro["mean_diff"], color=COL["blue"], s=11, alpha=0.68, edgecolor=COL["white"], lw=0.25, label="Leave-one-recording")
    ax.scatter(np.full(len(loso), 2) + 0.06, loso["mean_diff"], color=COL["orange"], s=11, alpha=0.68, edgecolor=COL["white"], lw=0.25, label="Leave-one-subject")
    ax.axhline(0, color=COL["mid"], lw=0.75)
    ax.set_xticks([0, 1, 2], ["Sampling", "Baseline", "Influence"])
    ax.set_ylabel("Delta PFCI vs NW")
    clean(ax, "y")
    ax.legend(frameon=False, loc="upper right", fontsize=5.7, ncols=1)

    write_source(srcdir, "JNE_Figure4", robustness_landscape=landscape, primary_stats=primary, channel_pair=cp, connectivity_metric=metric, sampling=sampling, raw_preprocessing=raw, raw_channel_pair=raw_cp, baseline_generalization=baseline, leave_one_recording=loro, leave_one_subject=loso)
    savefig(fig, figdir / "JNE_Figure4_robustness_and_preprocessing")


def figure5(v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    dose = read(jne / "statistics" / "jne_artifact_dose_response_stats.csv")
    art = read(v2 / "statistics" / "pfci_v2_artifact_stats.csv")
    matched = read(v2 / "statistics" / "pfci_v2_artifact_matching_stats.csv")
    ecg = read(v2 / "statistics" / "pfci_v2_ecg_io_control_stats.csv")
    mixed = read(v2 / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    hier = read(jne / "statistics" / "jne_hierarchical_event_model_coefficients.csv")
    strat = read(jne / "statistics" / "jne_artifact_stratified_stats.csv")
    pseudo = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv")
    pseudo_null = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation_null.csv")
    pseudo_control = read(v2 / "statistics" / "pfci_v2_pseudo_onset_negative_control.csv")

    fig = plt.figure(figsize=(7.2, 5.25))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.58, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Artifact dose-response")
    metric_colors = {"EMG RMS": COL["magenta"], "ACC/Gyro RMS": COL["orange"], "ECG RMS": COL["cyan"]}
    for metric, group in dose.groupby("artifact_label"):
        group = group.sort_values("exclude_top_percent")
        c = metric_colors.get(metric, COL["gray"])
        ax.plot(group["exclude_top_percent"], group["mean_diff"], color=c, lw=1.6, marker="o", ms=3.2, label=metric)
        ax.fill_between(group["exclude_top_percent"], group["ci_low"], group["ci_high"], color=c, alpha=0.07)
    ax.axhline(0, color=COL["mid"], lw=0.75)
    ax.set_xlabel("Top artifact epochs excluded (%)")
    ax.set_ylabel("Delta PFCI vs NW")
    ax.legend(frameon=False, loc="upper right", handlelength=1.5)
    clean(ax, "y")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "Matched pseudo-onset null")
    pseudo_row = pseudo.iloc[0]
    ax.hist(pseudo_null["pseudo_mean_diff"], bins=34, color=COL["light"], edgecolor=COL["white"], lw=0.35)
    ax.axvline(float(pseudo_row["pseudo_null_mean"]), color=COL["gray"], lw=1.2, ls="--", label="Pseudo mean")
    ax.axvline(float(pseudo_row["observed_mean_diff"]), color=COL["magenta"], lw=1.9, label="Observed PreLate")
    ax.set_xlabel("Mean Delta PFCI")
    ax.set_ylabel("Permutation count")
    ax.legend(frameon=False, loc="upper right")
    clean(ax, "y")
    stat_text(ax, f"Permutation {p_label(pseudo_row['permutation_p'])}; n={int(pseudo_row['n_permutations'])}", y=0.92)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Artifact, ECG, and pseudo controls")
    rows = []
    for _, row in pseudo_control.iterrows():
        label = "Pseudo -2:0 vs NW" if "Pseudo-onset" in str(row["label"]) else "Real minus pseudo"
        rows.append({"label": label, "mean_diff": row["mean_diff"], "ci_low": row["ci_low"], "ci_high": row["ci_high"], "fdr_p": row["fdr_p"], "direction_consistency": row["direction_consistency"], "color": COL["orange"]})
    for _, row in art.iterrows():
        rows.append({"label": row["label"], "mean_diff": row["mean_diff"], "ci_low": row["ci_low"], "ci_high": row["ci_high"], "fdr_p": row["fdr_p"], "direction_consistency": row["direction_consistency"], "color": COL["cyan"]})
    for _, row in matched.iterrows():
        rows.append({"label": "Artifact-matched", "mean_diff": row["mean_diff"], "ci_low": row["ci_low"], "ci_high": row["ci_high"], "fdr_p": row["fdr_p"], "direction_consistency": row["direction_consistency"], "color": COL["magenta"]})
    for _, row in ecg[ecg["n"].astype(str).ne("1")].iterrows():
        rows.append({"label": row["label"], "mean_diff": row["mean_diff"], "ci_low": row["ci_low"], "ci_high": row["ci_high"], "fdr_p": row["fdr_p"], "direction_consistency": row["direction_consistency"], "color": COL["orange"]})
    controls = pd.DataFrame(rows)
    forest(ax, controls, "label", color_col="color", xlab="Delta PFCI vs NW", annotate=False)
    ax.set_xlim(min(-0.10, controls["ci_low"].astype(float).min() - 0.06), max(controls["ci_high"].astype(float)) + 0.12)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Covariate-adjusted event model")
    h = hier[(hier["model"].eq("MixedLM recording intercept"))].copy()
    term_label = {
        "is_prelate": "PreLate state",
        "log_emg_rms_z": "EMG",
        "log_acc_rms_z": "ACC/Gyro",
        "log_ecg_rms_z": "ECG",
        "prelate_event_duration_z": "FoG duration",
    }
    h["label"] = h["term"].map(term_label)
    h["color"] = h["term"].map(lambda x: COL["magenta"] if x == "is_prelate" else COL["gray"])
    order = ["FoG duration", "ECG", "ACC/Gyro", "EMG", "PreLate state"]
    h["label"] = pd.Categorical(h["label"], order, ordered=True)
    h = h.sort_values("label")
    forest(ax, h, "label", value_col="estimate", lo_col="ci_low", hi_col="ci_high", p_col="fdr_p", direction_col=None, color_col="color", xlab="Model coefficient", annotate=False)
    ax.set_xlim(min(-0.30, h["ci_low"].min() - 0.05), max(0.42, h["ci_high"].max() + 0.05))

    write_source(srcdir, "JNE_Figure5", artifact_dose_response=dose, matched_pseudo=pseudo, matched_pseudo_null=pseudo_null, pseudo_control=pseudo_control, artifact_controls=art, artifact_matching=matched, ecg_controls=ecg, mixed_artifact_model=mixed, hierarchical_event_model=hier, artifact_strata=strat)
    savefig(fig, figdir / "JNE_Figure5_artifact_and_confound_controls")


def figure6(filtered: Path, v2: Path, jne: Path, figdir: Path, srcdir: Path) -> None:
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    power = read(filtered / "statistics" / "spectral_power_primary_stats.csv")
    decode = read(filtered / "statistics" / "classification_fixed_score_permutation.csv")
    events = read(jne / "statistics" / "jne_event_level_pseudo_alert_stats.csv")
    lead = read(jne / "statistics" / "jne_event_level_sliding_lead_time_stats.csv")
    runtime = read(jne / "statistics" / "jne_runtime_benchmark.csv")
    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv")
    audit = read(jne / "statistics" / "jne_final_reproducibility_audit.csv")
    evidence = evidence_rows(primary, power)

    fig = plt.figure(figsize=(7.2, 5.25))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.50, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    title(ax, "Effect-evidence plane")
    duplicate_jitter = {"FC beta": (0.012, -0.02), "C beta": (0.020, -0.07), "C low-beta": (0.028, -0.12)}
    label_offsets = {
        "PFCI": (0.035, 0.03),
        "FC alpha": (0.035, 0.02),
        "FC theta": (0.035, 0.04),
    }
    for _, row in evidence.iterrows():
        size = 22 + 60 * float(row["direction_fraction"])
        jx, jy = duplicate_jitter.get(row["marker"], (0.0, 0.0))
        px = float(row["effect"]) + jx
        py = float(row["neg_log10_fdr"]) + jy
        ax.scatter(px, py, s=size, color=row["color"], edgecolor=COL["white"], lw=0.55, alpha=0.90, zorder=3)
        dx, dy = label_offsets.get(row["marker"], (0.035, 0.02))
        if row["marker"] in ["PFCI", "FC alpha", "FC theta"]:
            ax.text(px + dx, py + dy, row["marker"], fontsize=5.7, color=COL["ink"], va="center")
    ax.text(0.17, 0.47, "Beta power\nmarkers", fontsize=5.7, color=COL["slate"], ha="left", va="center")
    ax.axhline(-np.log10(0.05), color=COL["mid"], lw=0.8, ls="--")
    ax.axvline(0, color=COL["mid"], lw=0.75)
    ax.set_xlim(-0.04, 0.96)
    ax.set_ylim(0.30, max(3.85, float(evidence["neg_log10_fdr"].max()) + 0.34))
    ax.set_xlabel("Paired standardized effect (Cohen dz)")
    ax.set_ylabel("-log10(FDR p)")
    clean(ax, "both")
    stat_text(ax, "Point size encodes direction consistency", y=0.95)

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    title(ax, "EEG-only power decoding is modest")
    x = np.arange(len(decode))
    width = 0.31
    ax.axhline(0.5, color=COL["mid"], lw=0.85, ls="--")
    ax.bar(x - width / 2, decode["balanced_accuracy"], width=width, color=COL["blue"], label="Balanced accuracy")
    ax.bar(x + width / 2, decode["auroc"], width=width, color=COL["cyan"], label="AUROC")
    ax.set_xticks(x, decode["task"].str.replace("_vs_", "\nvs\n", regex=False))
    ax.set_ylim(0.45, max(0.68, float(decode[["balanced_accuracy", "auroc"]].max().max()) + 0.055))
    ax.set_ylabel("LOSO performance")
    clean(ax, "y")
    ax.legend(frameon=False, loc="upper left")
    for i, row in decode.iterrows():
        ax.text(i - width / 2, float(row["balanced_accuracy"]) + 0.012, fmt_p(row["p_balanced_accuracy"]), ha="center", va="bottom", fontsize=5.7, color=COL["slate"])
        ax.text(i + width / 2, float(row["auroc"]) + 0.012, fmt_p(row["p_auroc"]), ha="center", va="bottom", fontsize=5.7, color=COL["slate"])

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    title(ax, "Offline event-level engineering proxy")
    q95 = events[events["threshold_quantile"].astype(float).eq(0.95)].copy()
    order = ["NW", "PseudoPre", "PreLate", "PreControl"]
    labels = ["NW", "Pseudo", "-2:0", "-2:-0.5"]
    colors = [COL["gray"], COL["orange"], COL["cyan"], COL["magenta"]]
    vals = []
    for state in order:
        row = q95[q95["state"].eq(state)].iloc[0]
        val = row["event_hit_rate"] if str(row.get("event_hit_rate", "")) not in ["", "nan"] else row.get("epoch_alert_rate", np.nan)
        vals.append(float(val))
    ax.bar(np.arange(len(vals)), vals, color=colors, width=0.62)
    ax.set_xticks(np.arange(len(vals)), labels)
    ax.set_ylabel("Rate above NW 95th threshold")
    ax.set_ylim(0, max(vals) * 1.32)
    clean(ax, "y")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.017, f"{v:.2f}", ha="center", fontsize=6.3, color=COL["ink"])
    strict = lead[(lead["window_definition"].eq("strict_pre_onset_1s")) & (lead["threshold_quantile"].astype(float).eq(0.95))]
    if not strict.empty:
        row = strict.iloc[0]
        stat_text(ax, f"Strict sliding hit={float(row['event_any_alert_rate']):.2f}; median latest lead={float(row['median_latest_alert_lead_time_sec_among_alerted']):.0f} s", y=0.96)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    title(ax, "Reliability, runtime, and traceability")
    rel_row = rel.iloc[0]
    rel_metrics = pd.DataFrame(
        [
            {"label": "Pearson r", "value": rel_row["pearson_r"], "color": COL["blue"]},
            {"label": "SB corrected", "value": rel_row["spearman_brown_pearson"], "color": COL["cyan"]},
            {"label": "ICC", "value": rel_row["icc_consistency_2_half"], "color": COL["magenta"]},
        ]
    )
    ax.bar(np.arange(len(rel_metrics)), rel_metrics["value"], color=rel_metrics["color"], width=0.58)
    ax.set_xticks(np.arange(len(rel_metrics)), rel_metrics["label"], rotation=18, ha="right")
    ax.set_ylabel("Reliability estimate")
    ax.set_ylim(0, 1.03)
    clean(ax, "y")
    for i, row in rel_metrics.iterrows():
        ax.text(i, float(row["value"]) + 0.035, f"{float(row['value']):.2f}", ha="center", fontsize=6.4)
    audit_pass = int((audit["status"] == "PASS").sum())
    audit_total = int(len(audit))
    roi_rt = runtime[runtime["mode"].eq("raw_mastoid_roi_average")]
    cp_rt = runtime[runtime["mode"].eq("raw_mastoid_channel_pair")]
    rt_text = ""
    if not roi_rt.empty and not cp_rt.empty:
        rt_text = f"; ROI/CP {float(roi_rt.iloc[0]['component_eval_ms_per_window']):.1f}/{float(cp_rt.iloc[0]['component_eval_ms_per_window']):.1f} ms"
    stat_text(ax, f"Audit {audit_pass}/{audit_total} PASS{rt_text}", y=0.96)

    write_source(srcdir, "JNE_Figure6", evidence_plane=evidence, primary_stats=primary.to_frame().T, power_markers=power, decoding=decode, event_thresholds=events, sliding_lead=lead, runtime=runtime, reliability=rel, audit=audit)
    savefig(fig, figdir / "JNE_Figure6_discriminant_validity_and_engineering")


def manifest(jne: Path, srcdir: Path, figdir: Path, manuscript: Path) -> pd.DataFrame:
    rows = []
    specs = [
        ("JNE_Figure1_dataset_to_pfci_measurement", "Dataset-to-measurement pipeline and predefined PFCI construction"),
        ("JNE_Figure2_temporal_specificity", "Event-aligned dynamics and recording-level state shift"),
        ("JNE_Figure3_connectivity_architecture", "Sensor-space connectivity architecture and component structure"),
        ("JNE_Figure4_robustness_and_preprocessing", "Robustness landscape across implementation and preprocessing choices"),
        ("JNE_Figure5_artifact_and_confound_controls", "Artifact, pseudo-onset, and covariate-control dashboard"),
        ("JNE_Figure6_discriminant_validity_and_engineering", "Evidence plane, decoding boundary, event proxy, and traceability"),
    ]
    for i, (name, desc) in enumerate(specs, start=1):
        src = srcdir / f"JNE_Figure{i}_source_data.csv"
        rows.append(
            {
                "figure": f"Figure {i}",
                "file_stem": name,
                "question_answered": desc,
                "png": source(figdir / f"{name}.png"),
                "pdf": source(figdir / f"{name}.pdf"),
                "svg": source(figdir / f"{name}.svg"),
                "source_data_csv": source(src),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(jne / "source_data" / "jne_main_figure_manifest.csv", index=False)
    save_table(df, manuscript, "Table_14_jne_main_figure_map", "Table 14. JNE main figure source-data map")
    return df


def figure_audit(jne: Path, manifest_df: pd.DataFrame) -> pd.DataFrame:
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
    audit = pd.DataFrame(rows)
    audit.to_csv(jne / "statistics" / "jne_nature_grade_figure_audit.csv", index=False)
    return audit


def manuscript_layout_plan(jne: Path, manuscript: Path, manifest_df: pd.DataFrame) -> pd.DataFrame:
    plan_rows = [
        {
            "figure": "Figure 1",
            "result_section": "Data and measurement definition",
            "recommended_width": "Full width",
            "core_message": "Public dataset audit, event windows, PFCI definition, and planned primary contrast.",
            "text_integration": "Use near the end of Methods or opening Results to anchor the reproducible pipeline before statistical claims.",
        },
        {
            "figure": "Figure 2",
            "result_section": "Temporal specificity",
            "recommended_width": "Full width",
            "core_message": "PFCI shows an event-aligned late pre-FoG state shift across recordings.",
            "text_integration": "Introduce first in Results because it carries the main physiological timing claim.",
        },
        {
            "figure": "Figure 3",
            "result_section": "Connectivity architecture",
            "recommended_width": "Full width",
            "core_message": "The effect is interpretable as a sensor-space alpha/low-beta connectivity pattern, not a single power marker.",
            "text_integration": "Place after temporal specificity to move from when the effect occurs to where it appears in the EEG sensor network.",
        },
        {
            "figure": "Figure 4",
            "result_section": "Robustness",
            "recommended_width": "Full width",
            "core_message": "The PFCI effect persists across implementation, sampling, raw preprocessing, and baseline choices.",
            "text_integration": "Use as the central engineering-validation figure; keep detailed variants in supplementary figures.",
        },
        {
            "figure": "Figure 5",
            "result_section": "Artifact and negative controls",
            "recommended_width": "Full width",
            "core_message": "The late pre-FoG effect is not explained away by high-artifact epochs, ECG/EMG/ACC covariates, or matched pseudo-onsets.",
            "text_integration": "Place before decoding to protect the physiological interpretation before discussing boundary conditions.",
        },
        {
            "figure": "Figure 6",
            "result_section": "Discriminant validity and engineering boundary",
            "recommended_width": "Full width",
            "core_message": "PFCI has stronger measurement evidence than single power markers, while EEG-only power decoding remains modest.",
            "text_integration": "Close Results with this figure to define the engineering boundary and avoid overclaiming prediction.",
        },
    ]
    plan = pd.DataFrame(plan_rows)
    plan = plan.merge(manifest_df[["figure", "png", "source_data_csv"]], on="figure", how="left")
    save_table(plan, manuscript, "Table_17_jne_main_text_layout_plan", "Table 17. JNE main figure manuscript-layout plan")

    fig = plt.figure(figsize=(7.2, 8.4))
    fig.text(0.035, 0.985, "JNE Main Figure Text-Flow Preview", ha="left", va="top", fontsize=10.0, fontweight="bold", color=COL["ink"])
    fig.text(0.035, 0.958, "Planning artifact for manuscript placement; formal figures remain the separate PNG/PDF/SVG exports.", ha="left", va="top", fontsize=6.2, color=COL["slate"])
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.035, right=0.985, bottom=0.035, top=0.92, wspace=0.08, hspace=0.23)
    for idx, row in manifest_df.iterrows():
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        img = plt.imread(row["png"])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{row['figure']}. {row['question_answered']}", loc="left", fontsize=6.3, fontweight="bold", color=COL["ink"], pad=2.0)
    layout_dir = jne / "figures" / "layout"
    layout_dir.mkdir(parents=True, exist_ok=True)
    out = layout_dir / "JNE_main_text_layout_preview"
    for suffix in [".png", ".pdf"]:
        fig.savefig(out.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)
    refresh_table_index(manuscript)
    return plan


def append_legends(manuscript: Path) -> None:
    text = """# JNE Main Figure Legends

## Figure 1. Public data audit and predefined PFCI measurement construction

(A) Integrated study framework linking the public filtered FoG EEG dataset, event-aligned design, predefined alpha/low-beta wPLI components, PFCI construction, and validation logic. Dataset counts are read from the reproducible audit tables; the panel is a conceptual analysis-framework schematic, not an additional statistical result. (B) Recording-level paired PFCI values for normal walking and the planned late pre-FoG window. (C) Planned PreLate (-2 to 0 s) versus NW effect estimate with bootstrap 95% CI.

## Figure 2. Event-aligned PFCI dynamics and recording-level state transition

(A) Sliding-window PFCI trajectory around FoG onset with bootstrap 95% CIs; the planned -2 to 0 s late pre-FoG interval is shaded. (B) Recording-level paired shift from NW to late pre-FoG PFCI. (C) Window-specific PFCI differences relative to NW with bootstrap 95% CIs and FDR-adjusted p values. (D) Recording-by-window heatmap of state-specific PFCI differences.

## Figure 3. Sensor-space connectivity architecture and component structure

(A) Sensor-space projection of predefined ROI-level alpha/low-beta wPLI effects. This panel visualizes sensor-space ROI connectivity and is not source localization. (B) Radar profile of the five predefined PFCI components. (C) Component-level effect estimates. (D) Alternative component-subset benchmark. (E) Frequency-resolved ROI-average wPLI effect map from 4 to 40 Hz.

## Figure 4. Robustness landscape across implementation, preprocessing, sampling, and baseline choices

(A) Unified robustness landscape across PFCI implementation, alternative connectivity metrics, epoch sampling, raw EEG preprocessing, raw channel-pair validation, and NW baseline scoring. Values are effect estimates; asterisks indicate FDR p < 0.05. (B) Selected implementation and raw EEG validation effect estimates. (C) Sampling, baseline, and leave-one-recording/subject influence stability.

## Figure 5. Artifact, pseudo-onset, and physiological-confound controls

(A) Artifact dose-response curves after excluding high EMG, ACC/Gyro, or ECG epochs. (B) Matched pseudo-onset permutation null compared with the observed PreLate effect. (C) Artifact, ECG, and pseudo-onset control contrasts. (D) Covariate-adjusted hierarchical event model.

## Figure 6. Discriminant validity, engineering boundary, reliability, and traceability

(A) Effect-evidence plane comparing PFCI with single spectral-power markers. (B) Supplemental EEG-only power decoding performance. (C) Offline event-level threshold proxy using the NW 95th percentile threshold. (D) Split-half reliability, local runtime benchmark, and file-level traceability audit.
"""
    (manuscript / "jne_main_figure_legends.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    filtered, v2, raw_eeg, jne, manuscript, figdir, srcdir = paths(args)
    style()
    figure1(filtered, v2, figdir, srcdir)
    figure2(v2, figdir, srcdir)
    figure3(v2, jne, figdir, srcdir)
    figure4(v2, raw_eeg, jne, figdir, srcdir)
    figure5(v2, jne, figdir, srcdir)
    figure6(filtered, v2, jne, figdir, srcdir)
    manifest_df = manifest(jne, srcdir, figdir, manuscript)
    manuscript_layout_plan(jne, manuscript, manifest_df)
    audit = figure_audit(jne, manifest_df)
    append_legends(manuscript)
    failed = audit[audit["status"].ne("PASS")]
    if len(failed):
        raise SystemExit(f"Figure audit failed with {len(failed)} missing items")
    print(f"JNE nature-grade main figures written to {figdir}", flush=True)
    print(f"JNE nature-grade source data written to {srcdir}", flush=True)


if __name__ == "__main__":
    main()
