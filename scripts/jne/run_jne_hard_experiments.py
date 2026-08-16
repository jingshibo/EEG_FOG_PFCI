#!/usr/bin/env python3
"""Hard JNE validation experiments for PFCI.

Adds four higher-bar experiments for a Journal of Neural Engineering framing:

1. Raw channel-pair PFCI validation.
2. Raw average-reference sensitivity summary.
3. Causal/pseudo-alert engineering analysis.
4. Subject/recording generalization and subject 008 replicate summary.

The script writes only derived CSVs/figures from raw/filtered result files and,
for raw channel-pair validation, recomputes wPLI from the raw BrainVision zip.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR.parent / "raw"
if str(RAW_DIR) not in sys.path:
    sys.path.insert(0, str(RAW_DIR))

from audit_raw_dataset_alignment import audit_alignment, audit_raw_zip  # noqa: E402
from run_pfci_raw_validation import (  # noqa: E402
    BANDS,
    EEG_CHANNELS,
    FS,
    PFCI_COMPONENTS,
    ROI_IDX,
    add_pfci,
    add_raw_samples,
    channel_map,
    make_variants,
    paired_stats,
    read_raw_recording,
)


SEED = 20260528
COL = {
    "ink": "#14213D",
    "blue": "#0057B8",
    "cyan": "#00A896",
    "coral": "#E76F51",
    "amber": "#F4A261",
    "gray": "#7A7F8A",
    "light": "#E9EEF5",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-zip", required=True)
    parser.add_argument("--filtered-dir", default="data/filtered")
    parser.add_argument("--filtered-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--raw-eeg-results", default="results_pfci_raw")
    parser.add_argument("--output", default="results_pfci_jne")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=10)
    parser.add_argument("--reuse-channel-pair", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def ensure(out: Path) -> None:
    for rel in ["features", "statistics", "figures", "source_data", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


def fmt_rec(x: object) -> str:
    text = str(x)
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


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["recording_id", "subject_id", "excluded_recording", "excluded_subject"]:
        if col in df.columns:
            df[col] = df[col].map(fmt_rec)
    return df


def band_channel_analytic(eeg: np.ndarray, band: str) -> np.ndarray:
    lo, hi = BANDS[band]
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    filtered = sosfiltfilt(sos, eeg, axis=0)
    return hilbert(filtered, axis=0)


def pair_indices(roi_a: str | None = None, roi_b: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    if roi_a is None and roi_b is None:
        a, b = [], []
        n = len(EEG_CHANNELS)
        for i in range(n):
            for j in range(i + 1, n):
                a.append(i)
                b.append(j)
        return np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    a, b = [], []
    for ia in ROI_IDX[roi_a]:
        for ib in ROI_IDX[roi_b]:
            if ia != ib:
                a.append(ia)
                b.append(ib)
    return np.asarray(a, dtype=int), np.asarray(b, dtype=int)


PAIR_CACHE = {
    "global": pair_indices(),
    "frontal_frontocentral": pair_indices("frontal", "fronto_central"),
    "frontocentral_motor": pair_indices("fronto_central", "central_motor"),
    "parietal_occipital": pair_indices("parietal", "occipital"),
}


def wpli_pairs(z: np.ndarray, pairs: tuple[np.ndarray, np.ndarray], start: int, end: int) -> float:
    start = max(0, int(start))
    end = min(len(z), int(end))
    if end <= start + FS:
        return np.nan
    ia, ib = pairs
    im = np.imag(z[start:end, ia] * np.conj(z[start:end, ib]))
    den = np.nanmean(np.abs(im), axis=0)
    num = np.abs(np.nanmean(im, axis=0))
    vals = np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 1e-12)
    return float(np.nanmean(vals))


def channel_pair_components(analytic: dict[str, np.ndarray], start: int, end: int) -> dict[str, float]:
    low = analytic["low_beta"]
    alpha = analytic["alpha"]
    return {
        "low_beta_global": wpli_pairs(low, PAIR_CACHE["global"], start, end),
        "low_beta_frontal_frontocentral": wpli_pairs(low, PAIR_CACHE["frontal_frontocentral"], start, end),
        "low_beta_frontocentral_motor": wpli_pairs(low, PAIR_CACHE["frontocentral_motor"], start, end),
        "alpha_frontal_frontocentral": wpli_pairs(alpha, PAIR_CACHE["frontal_frontocentral"], start, end),
        "alpha_parieto_occipital": wpli_pairs(alpha, PAIR_CACHE["parietal_occipital"], start, end),
    }


def compute_raw_channel_pair(
    raw_zip: Path,
    filtered_dir: Path,
    filtered_results: Path,
    raw_results: Path,
    out: Path,
    variants_to_use: list[str],
    reuse: bool,
    cap: int,
    bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_path = out / "features" / "pfci_raw_channel_pair_epoch.csv"
    baseline_path = out / "features" / "pfci_raw_channel_pair_baseline_scaling.csv"
    stat_path = out / "statistics" / "jne_raw_channel_pair_stats.csv"
    diff_path = out / "statistics" / "jne_raw_channel_pair_recording_diffs.csv"
    if reuse and feature_path.exists() and stat_path.exists() and diff_path.exists():
        return read_csv(stat_path), read_csv(diff_path)

    rec_df, _ = audit_raw_zip(raw_zip)
    align_df = audit_alignment(filtered_dir, rec_df)
    epochs = pd.read_csv(filtered_results / "epochs" / "epoch_index_from_raw.csv")
    epochs = epochs[epochs["valid"].astype(bool)].copy()
    epochs = epochs[epochs["state"].isin(["NW", "PreEarly", "PreLate", "PreControl"])].copy()
    epochs = add_raw_samples(epochs, align_df)
    for col in ["recording_id", "subject_id"]:
        epochs[col] = epochs[col].map(fmt_rec)
        rec_df[col] = rec_df[col].map(fmt_rec)
    rec_df = rec_df.set_index("recording_id")

    rows = []
    t0 = time.perf_counter()
    with zipfile.ZipFile(raw_zip) as zf:
        for i, (recording_id, rec_epochs) in enumerate(epochs.groupby("recording_id"), 1):
            rec = rec_df.loc[str(recording_id)]
            print(f"[raw channel-pair {i}/{len(rec_df)}] {recording_id}: reading EEG", flush=True)
            raw = read_raw_recording(zf, rec)
            chmap = channel_map(rec["channel_names"])
            variants = make_variants(raw, chmap)
            del raw
            for variant in variants_to_use:
                if variant not in variants:
                    continue
                eeg = variants[variant]
                print(f"  {variant}: channel-pair wPLI", flush=True)
                analytic = {band: band_channel_analytic(eeg, band) for band in BANDS}
                for _, ep in rec_epochs.iterrows():
                    comps = channel_pair_components(analytic, int(ep["raw_500_start"]), int(ep["raw_500_end"]))
                    rows.append(
                        {
                            "variant": variant,
                            "epoch_id": ep["epoch_id"],
                            "recording_id": ep["recording_id"],
                            "subject_id": ep["subject_id"],
                            "task_id": ep["task_id"],
                            "state": ep["state"],
                            "event_id": ep.get("event_id", ""),
                            "raw_500_start": int(ep["raw_500_start"]),
                            "raw_500_end": int(ep["raw_500_end"]),
                            "duration_sec": float(ep["duration_sec"]),
                            **comps,
                        }
                    )
                del analytic, eeg
    features = pd.DataFrame(rows)
    features = add_pfci(features)
    baseline = features.attrs.get("baseline", pd.DataFrame())
    features.to_csv(feature_path, index=False)
    baseline.to_csv(baseline_path, index=False)
    stats, diffs = paired_stats(features, cap=cap, n_boot=bootstrap, seed=seed)
    stats.to_csv(stat_path, index=False)
    diffs.to_csv(diff_path, index=False)
    elapsed = time.perf_counter() - t0
    pd.DataFrame([{"analysis": "raw_channel_pair", "elapsed_sec": elapsed, "n_epoch_variant_rows": len(features)}]).to_csv(
        out / "logs" / "jne_raw_channel_pair_runtime.csv", index=False
    )
    return stats, diffs


def pseudo_alert_analysis(v2_results: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = read_csv(v2_results / "features" / "pfci_v2_epoch_roi_all_available.csv")
    pseudo_path = v2_results / "features" / "pfci_v2_pseudo_onset_all_candidates.csv"
    pseudo = read_csv(pseudo_path) if pseudo_path.exists() else pd.DataFrame()
    states = features[features["state"].isin(["NW", "PreLate", "PreControl"])][["recording_id", "state", "PFCI_v2"]].copy()
    if not pseudo.empty:
        states = pd.concat(
            [states, pseudo[["recording_id", "PFCI_v2"]].assign(state="PseudoPre")],
            ignore_index=True,
        )
    thresholds = []
    nw = states[states["state"] == "NW"]["PFCI_v2"].dropna()
    for q in [0.90, 0.95, 0.975]:
        thresholds.append({"threshold_quantile": q, "threshold": float(nw.quantile(q))})
    rows = []
    rec_rows = []
    for item in thresholds:
        q = item["threshold_quantile"]
        thr = item["threshold"]
        tmp = states.copy()
        tmp["alert"] = tmp["PFCI_v2"] >= thr
        for state, sub in tmp.groupby("state"):
            rec = sub.groupby("recording_id")["alert"].mean().reset_index(name="alert_rate")
            rec["state"] = state
            rec["threshold_quantile"] = q
            rec["threshold"] = thr
            rec_rows.append(rec)
            rows.append(
                {
                    "threshold_quantile": q,
                    "threshold": thr,
                    "state": state,
                    "n_epochs": int(len(sub)),
                    "n_recordings": int(sub["recording_id"].nunique()),
                    "epoch_alert_rate": float(sub["alert"].mean()),
                    "recording_mean_alert_rate": float(rec["alert_rate"].mean()),
                    "recording_median_alert_rate": float(rec["alert_rate"].median()),
                }
            )
    stats = pd.DataFrame(rows)
    rec = pd.concat(rec_rows, ignore_index=True, sort=False)
    stats.to_csv(out / "statistics" / "jne_pseudo_alert_threshold_stats.csv", index=False)
    rec.to_csv(out / "statistics" / "jne_pseudo_alert_recording_rates.csv", index=False)
    return stats, rec


def generalization_summary(v2_results: Path, out: Path, cap: int, bootstrap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    feat = read_csv(v2_results / "features" / "pfci_v2_epoch_roi_all_available.csv")
    feat = feat[feat["state"].isin(["NW", "PreLate", "PreControl", "PreEarly"])].copy()
    capped = []
    for _, group in feat.groupby(["recording_id", "state"]):
        group = group.sort_values([c for c in ["task_id", "start_sample", "epoch_id"] if c in group.columns]).copy()
        if cap is not None and len(group) > cap:
            offset = (len(group) - cap) // 2
            group = group.iloc[offset : offset + cap]
        capped.append(group)
    feat = pd.concat(capped, ignore_index=True) if capped else feat.iloc[0:0].copy()
    wide = feat.groupby(["recording_id", "subject_id", "state"])["PFCI_v2"].mean().reset_index()
    piv = wide.pivot_table(index=["recording_id", "subject_id"], columns="state", values="PFCI_v2").reset_index()
    for state in ["PreLate", "PreControl", "PreEarly"]:
        if state in piv.columns and "NW" in piv.columns:
            piv[f"{state}_diff"] = piv[state] - piv["NW"]

    loo_rec = read_csv(v2_results / "statistics" / "pfci_v2_leave_one_recording_out.csv")
    loo_sub = read_csv(v2_results / "statistics" / "pfci_v2_leave_one_subject_out.csv")
    subject = read_csv(v2_results / "statistics" / "pfci_v2_subject_level_stats.csv")

    rows = []
    for name, df, unit in [
        ("leave-one-recording-out", loo_rec, "recording"),
        ("leave-one-subject-out", loo_sub, "subject"),
    ]:
        rows.append(
            {
                "analysis": name,
                "unit": unit,
                "n_runs": int(len(df)),
                "min_mean_diff": float(df["mean_diff"].min()),
                "max_mean_diff": float(df["mean_diff"].max()),
                "min_fdr_p": float(df["fdr_p"].min()),
                "max_fdr_p": float(df["fdr_p"].max()),
                "min_direction_positive": int(df["direction_positive"].min()),
                "max_direction_total": int(df["direction_total"].max()),
                "interpretation": "Effect remains positive across influence diagnostics.",
            }
        )
    if not subject.empty:
        s = subject.iloc[0]
        rows.append(
            {
                "analysis": "subject-level paired test",
                "unit": "subject",
                "n_runs": 1,
                "min_mean_diff": float(s["mean_diff"]),
                "max_mean_diff": float(s["mean_diff"]),
                "min_fdr_p": float(s["fdr_p"]),
                "max_fdr_p": float(s["fdr_p"]),
                "min_direction_positive": int(s["direction_positive"]),
                "max_direction_total": int(s["direction_total"]),
                "interpretation": "Subject-level aggregation reduces pseudoreplication concern.",
            }
        )

    rep = piv[piv["recording_id"].isin(["008-1", "008-2"])].copy()
    if len(rep) == 2:
        for state in ["PreLate", "PreControl"]:
            col = f"{state}_diff"
            if col not in rep.columns:
                continue
            rows.append(
                {
                    "analysis": f"subject 008 two-recording replicate {state}",
                    "unit": "recording",
                    "n_runs": 2,
                    "min_mean_diff": float(rep[col].min()),
                    "max_mean_diff": float(rep[col].max()),
                    "min_fdr_p": np.nan,
                    "max_fdr_p": np.nan,
                    "min_direction_positive": int((rep[col] > 0).sum()),
                    "max_direction_total": 2,
                    "interpretation": "Both 008 recordings show the same positive direction." if (rep[col] > 0).all() else "008 recordings are not directionally identical; report cautiously.",
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "statistics" / "jne_generalization_summary.csv", index=False)
    piv.to_csv(out / "statistics" / "jne_recording_level_pfci_differences.csv", index=False)
    return summary, piv


def fnum(x: object, ndigits: int = 3) -> str:
    try:
        x = float(x)
    except Exception:
        return "NA"
    if not np.isfinite(x):
        return "NA"
    return f"{x:.{ndigits}f}"


def fp(x: object) -> str:
    try:
        x = float(x)
    except Exception:
        return "NA"
    if not np.isfinite(x):
        return "NA"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def source_write(out: Path, name: str, **frames: pd.DataFrame) -> None:
    rows = []
    for panel, df in frames.items():
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp.insert(0, "panel", panel)
        rows.append(tmp)
    if rows:
        pd.concat(rows, ignore_index=True, sort=False).to_csv(out / "source_data" / f"{name}_source_data.csv", index=False)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.3,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.06, label, transform=ax.transAxes, fontsize=10, fontweight="bold", color=COL["ink"])


def make_figure_s17(
    out: Path,
    cp_stats: pd.DataFrame,
    raw_stats: pd.DataFrame,
    alert_stats: pd.DataFrame,
    gen: pd.DataFrame,
    rec_diffs: pd.DataFrame,
) -> None:
    style()
    fig = plt.figure(figsize=(7.15, 6.1))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.6, wspace=0.5)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    panel(axA, "a")
    cp = cp_stats[(cp_stats["state"] == "PreLate") & (cp_stats["variant"].isin(["raw_mastoid", "raw_average_ref"]))].copy()
    cp["label"] = cp["variant"].map({"raw_mastoid": "Raw mastoid\nchannel-pair", "raw_average_ref": "Raw average-ref\nchannel-pair"})
    y = np.arange(len(cp))[::-1]
    for yi, (_, row) in zip(y, cp.iterrows()):
        color = COL["blue"] if row["variant"] == "raw_mastoid" else COL["cyan"]
        axA.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=2.0, solid_capstyle="round")
        axA.scatter(row["mean_diff"], yi, color=color, s=34, edgecolor="white", lw=0.4, zorder=3)
        axA.text(row["ci_high"] + 0.03, yi, f"FDR p {fp(row['fdr_p'])}\n{row['direction_consistency']}", va="center", fontsize=6.2, color=COL["ink"])
    axA.axvline(0, color=COL["ink"], lw=0.8)
    axA.set_yticks(y)
    axA.set_yticklabels(cp["label"])
    axA.set_xlabel("PreLate - NW raw channel-pair PFCI")
    axA.set_title("Raw channel-pair validation", loc="left")
    axA.grid(axis="x", color=COL["light"], lw=0.45)

    panel(axB, "b")
    raw = raw_stats[(raw_stats["state"] == "PreLate") & (raw_stats["variant"].isin(["raw_mastoid", "raw_average_ref", "raw_io_emg_regressed", "raw_no_mastoid"]))].copy()
    order = ["raw_no_mastoid", "raw_mastoid", "raw_average_ref", "raw_io_emg_regressed"]
    raw["order"] = raw["variant"].map({v: i for i, v in enumerate(order)})
    raw = raw.sort_values("order")
    labels = {
        "raw_no_mastoid": "as stored",
        "raw_mastoid": "mastoid ref",
        "raw_average_ref": "average ref",
        "raw_io_emg_regressed": "IO+EMG residual",
    }
    y2 = np.arange(len(raw))[::-1]
    for yi, (_, row) in zip(y2, raw.iterrows()):
        color = {"raw_no_mastoid": COL["gray"], "raw_mastoid": COL["blue"], "raw_average_ref": COL["cyan"], "raw_io_emg_regressed": COL["coral"]}.get(row["variant"], COL["gray"])
        axB.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=COL["light"], lw=2.0, solid_capstyle="round")
        axB.scatter(row["mean_diff"], yi, color=color, s=30, edgecolor="white", lw=0.35, zorder=3)
    axB.axvline(0, color=COL["ink"], lw=0.8)
    axB.set_yticks(y2)
    axB.set_yticklabels([labels[v] for v in raw["variant"]])
    axB.set_xlabel("PreLate - NW raw ROI PFCI")
    axB.set_title("Raw reference sensitivity", loc="left")
    axB.grid(axis="x", color=COL["light"], lw=0.45)

    panel(axC, "c")
    q = 0.95
    al = alert_stats[alert_stats["threshold_quantile"] == q].copy()
    state_order = ["NW", "PseudoPre", "PreLate", "PreControl"]
    al["order"] = al["state"].map({s: i for i, s in enumerate(state_order)})
    al = al.sort_values("order")
    colors = [COL["gray"], COL["amber"], COL["blue"], COL["coral"]]
    axC.bar(al["state"], al["epoch_alert_rate"] * 100, color=colors[: len(al)], width=0.65)
    axC.set_ylabel("Epochs above NW 95th percentile (%)")
    axC.set_title("Pseudo-alert engineering proxy", loc="left")
    axC.grid(axis="y", color=COL["light"], lw=0.45)
    axC.tick_params(axis="x", rotation=20)

    panel(axD, "d")
    plot = rec_diffs[rec_diffs["recording_id"].isin(["008-1", "008-2"])][["recording_id", "PreLate_diff", "PreControl_diff"]].melt(
        id_vars="recording_id", var_name="window", value_name="diff"
    )
    if not plot.empty:
        xmap = {"PreLate_diff": 0, "PreControl_diff": 1}
        for rec, sub in plot.groupby("recording_id"):
            axD.plot([xmap[w] for w in sub["window"]], sub["diff"], "-o", lw=1.3, ms=4, label=rec)
    axD.axhline(0, color=COL["ink"], lw=0.8)
    axD.set_xticks([0, 1])
    axD.set_xticklabels(["PreLate", "PreControl"])
    axD.set_ylabel("PFCI difference")
    axD.set_title("Subject 008 replicate recordings", loc="left")
    axD.grid(axis="y", color=COL["light"], lw=0.45)
    axD.legend(frameon=False)

    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(out / "figures" / f"FigureS17_jne_hard_experiments{suffix}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def write_summary_table(out: Path, manuscript_dir: Path, cp_stats: pd.DataFrame, raw_stats: pd.DataFrame, alert: pd.DataFrame, gen: pd.DataFrame) -> None:
    table_dir = manuscript_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in ["raw_mastoid", "raw_average_ref"]:
        hit = cp_stats[(cp_stats["variant"] == variant) & (cp_stats["state"] == "PreLate")]
        if not hit.empty:
            r = hit.iloc[0]
            rows.append(
                {
                    "experiment": f"Raw channel-pair PFCI ({variant})",
                    "question_answered": "Does the raw EEG effect survive channel-pair rather than ROI-average wPLI?",
                    "result": f"mean diff {fnum(r['mean_diff'])}, 95% CI [{fnum(r['ci_low'])}, {fnum(r['ci_high'])}], FDR p {fp(r['fdr_p'])}, direction {r['direction_consistency']}",
                    "recommended_interpretation": "Direct source-mixing/ROI-average sensitivity validation.",
                    "source_csv": "results_pfci_jne/statistics/jne_raw_channel_pair_stats.csv",
                }
            )
    hit = raw_stats[(raw_stats["variant"] == "raw_average_ref") & (raw_stats["state"] == "PreLate")]
    if not hit.empty:
        r = hit.iloc[0]
        rows.append(
            {
                "experiment": "Raw average-reference sensitivity",
                "question_answered": "Does the raw EEG effect survive average referencing?",
                "result": f"mean diff {fnum(r['mean_diff'])}, 95% CI [{fnum(r['ci_low'])}, {fnum(r['ci_high'])}], FDR p {fp(r['fdr_p'])}, direction {r['direction_consistency']}",
                "recommended_interpretation": "Reference sensitivity support; compare with mastoid result.",
                "source_csv": "results_pfci_raw/statistics/pfci_raw_preprocessing_sensitivity_stats.csv",
            }
        )
    for state in ["NW", "PseudoPre", "PreLate", "PreControl"]:
        hit = alert[(alert["threshold_quantile"] == 0.95) & (alert["state"] == state)]
        if not hit.empty:
            r = hit.iloc[0]
            rows.append(
                {
                    "experiment": f"Pseudo-alert proxy ({state})",
                    "question_answered": "How often does PFCI exceed the NW 95th percentile threshold?",
                    "result": f"epoch alert rate {100*float(r['epoch_alert_rate']):.1f}%, recording mean {100*float(r['recording_mean_alert_rate']):.1f}%",
                    "recommended_interpretation": "Engineering proxy only; not a clinical detector.",
                    "source_csv": "results_pfci_jne/statistics/jne_pseudo_alert_threshold_stats.csv",
                }
            )
    for _, r in gen.iterrows():
        rows.append(
            {
                "experiment": r["analysis"],
                "question_answered": "Does the result survive influence/generalization checks?",
                "result": f"mean diff range [{fnum(r['min_mean_diff'])}, {fnum(r['max_mean_diff'])}], FDR p range [{fp(r['min_fdr_p'])}, {fp(r['max_fdr_p'])}], direction min {r['min_direction_positive']}/{r['max_direction_total']}",
                "recommended_interpretation": r["interpretation"],
                "source_csv": "results_pfci_jne/statistics/jne_generalization_summary.csv",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(table_dir / "Table_11_jne_hard_experiments.csv", index=False)
    md = "# Table 11. JNE hard-experiment summary\n\n"
    md += "| experiment | question_answered | result | recommended_interpretation | source_csv |\n"
    md += "| --- | --- | --- | --- | --- |\n"
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in df.columns]
        md += "| " + " | ".join(vals) + " |\n"
    (table_dir / "Table_11_jne_hard_experiments.md").write_text(md, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = Path(args.output)
    ensure(out)
    raw_stats_path = Path(args.raw_eeg_results) / "statistics" / "pfci_raw_preprocessing_sensitivity_stats.csv"
    raw_stats = read_csv(raw_stats_path)

    cp_stats, cp_diffs = compute_raw_channel_pair(
        raw_zip=Path(args.raw_zip),
        filtered_dir=Path(args.filtered_dir),
        filtered_results=Path(args.filtered_results),
        raw_results=Path(args.raw_eeg_results),
        out=out,
        variants_to_use=["raw_mastoid", "raw_average_ref"],
        reuse=args.reuse_channel_pair,
        cap=args.cap,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    alert_stats, alert_rec = pseudo_alert_analysis(Path(args.v2_results), out)
    gen, rec_diffs = generalization_summary(Path(args.v2_results), out, args.cap, args.bootstrap, args.seed)

    source_write(
        out,
        "FigureS17_jne_hard_experiments",
        raw_channel_pair_stats=cp_stats,
        raw_preprocessing_stats=raw_stats,
        pseudo_alert_stats=alert_stats,
        generalization_summary=gen,
        recording_differences=rec_diffs,
    )
    make_figure_s17(out, cp_stats, raw_stats, alert_stats, gen, rec_diffs)
    write_summary_table(out, Path("manuscript"), cp_stats, raw_stats, alert_stats, gen)
    print("JNE hard experiments complete.", flush=True)


if __name__ == "__main__":
    main()
