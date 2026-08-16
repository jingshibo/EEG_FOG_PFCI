#!/usr/bin/env python3
"""Final closure experiments for the JNE-oriented PFCI package.

This script adds three pragmatic validation layers that are useful for a
Journal of Neural Engineering framing without changing the core claim:

1. Event-level pseudo-alert and sliding-window lead-time summaries.
2. Local runtime benchmarks for ROI-average and channel-pair PFCI computation.
3. A reproducibility audit tying figures, source-data CSVs, tables, and key
   statistics back to generated files.

All numerical outputs are derived from public-data result CSV files or from
the public raw BrainVision zip. No experimental numbers are hand-entered.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
RAW_DIR = SCRIPT_DIR.parent / "raw"
if str(RAW_DIR) not in sys.path:
    sys.path.insert(0, str(RAW_DIR))

from audit_raw_dataset_alignment import audit_alignment, audit_raw_zip  # noqa: E402
from run_jne_hard_experiments import band_channel_analytic, channel_pair_components  # noqa: E402
from run_pfci_raw_validation import (  # noqa: E402
    BANDS,
    FS,
    add_raw_samples,
    band_roi_analytic,
    channel_map,
    compute_components,
    make_variants,
    read_raw_recording,
    roi_timeseries,
)


SEED = 20260528
COL = {
    "ink": "#132238",
    "blue": "#2455A4",
    "teal": "#009B95",
    "magenta": "#C43B73",
    "orange": "#E07A33",
    "gray": "#68707D",
    "light": "#E9EEF5",
    "pale": "#F7F9FC",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-zip", default="C:/Users/yongk/Desktop/t8j8v4hnm4-1.zip")
    parser.add_argument("--filtered-dir", default="data/filtered")
    parser.add_argument("--filtered-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--raw-eeg-results", default="results_pfci_raw")
    parser.add_argument("--jne-results", "--output", dest="jne_results", default="results_pfci_jne")
    parser.add_argument("--manuscript-dir", default="manuscript")
    parser.add_argument("--benchmark-recording", default="001")
    parser.add_argument("--benchmark-windows", type=int, default=80)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def ensure(out: Path) -> None:
    for rel in ["features", "statistics", "figures", "source_data", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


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


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["recording_id", "subject_id", "excluded_recording", "excluded_subject"]:
        if col in df.columns:
            df[col] = df[col].map(fmt_rec)
    return df


def source(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def fnum(value: object, ndigits: int = 3) -> str:
    try:
        x = float(value)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    return f"{x:.{ndigits}f}"


def fp(value: object) -> str:
    try:
        x = float(value)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def md_escape(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = ["| " + " | ".join(md_escape(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(md_escape(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, manuscript_dir: Path, name: str, title: str) -> None:
    out = manuscript_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(f"# {title}\n\n{to_markdown(df)}\n", encoding="utf-8")


def threshold_values(features: pd.DataFrame) -> pd.DataFrame:
    nw = features.loc[features["state"].eq("NW"), "PFCI_v2"].dropna()
    rows = []
    for q in [0.90, 0.95, 0.975]:
        rows.append(
            {
                "threshold_quantile": q,
                "threshold_label": f"NW q{int(q * 1000):03d}".replace("q950", "q95").replace("q900", "q90"),
                "threshold": float(nw.quantile(q)),
                "source_state": "NW",
                "n_NW_epochs": int(nw.size),
            }
        )
    return pd.DataFrame(rows)


def event_level_pseudo_alerts(v2: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = read_csv(v2 / "features" / "pfci_v2_epoch_roi_all_available.csv")
    pseudo = read_csv(v2 / "features" / "pfci_v2_pseudo_onset_all_candidates.csv")
    sliding = read_csv(v2 / "features" / "pfci_v2_sliding_window_features.csv")
    thresholds = threshold_values(features)

    event_rows: list[dict[str, object]] = []
    stat_rows: list[dict[str, object]] = []
    states = [
        ("PreEarly", "-5 to -2 s", "early pre-FoG"),
        ("PreLate", "-2 to 0 s", "late pre-FoG"),
        ("PreControl", "-2 to -0.5 s", "pre-onset control"),
    ]
    for _, thr in thresholds.iterrows():
        threshold = float(thr["threshold"])
        for state, window, interpretation in states:
            df = features.loc[features["state"].eq(state) & features["event_id"].notna()].copy()
            df = df.drop_duplicates(["recording_id", "event_id", "state"])
            df["threshold_quantile"] = float(thr["threshold_quantile"])
            df["threshold"] = threshold
            df["alert"] = df["PFCI_v2"].ge(threshold)
            for _, r in df.iterrows():
                event_rows.append(
                    {
                        "threshold_quantile": float(thr["threshold_quantile"]),
                        "threshold": threshold,
                        "recording_id": r["recording_id"],
                        "subject_id": r["subject_id"],
                        "task_id": r["task_id"],
                        "event_id": r["event_id"],
                        "state": state,
                        "window": window,
                        "PFCI_v2": float(r["PFCI_v2"]),
                        "alert": int(bool(r["alert"])),
                    }
                )
            rec_rates = df.groupby("recording_id")["alert"].mean()
            stat_rows.append(
                {
                    "analysis": "event_level_threshold",
                    "threshold_quantile": float(thr["threshold_quantile"]),
                    "threshold": threshold,
                    "state": state,
                    "window": window,
                    "n_events": int(len(df)),
                    "n_recordings": int(df["recording_id"].nunique()),
                    "event_hit_rate": float(df["alert"].mean()) if len(df) else np.nan,
                    "recording_mean_hit_rate": float(rec_rates.mean()) if len(rec_rates) else np.nan,
                    "recording_median_hit_rate": float(rec_rates.median()) if len(rec_rates) else np.nan,
                    "mean_PFCI_v2": float(df["PFCI_v2"].mean()) if len(df) else np.nan,
                    "median_PFCI_v2": float(df["PFCI_v2"].median()) if len(df) else np.nan,
                    "interpretation": interpretation,
                    "source_csv": source(v2 / "features" / "pfci_v2_epoch_roi_all_available.csv"),
                }
            )

        for state, df, label in [
            ("NW", features.loc[features["state"].eq("NW")].copy(), "normal-walking false-alert proxy"),
            ("PseudoPre", pseudo.copy(), "matched pseudo-onset false-alert proxy"),
        ]:
            df["alert"] = df["PFCI_v2"].ge(threshold)
            rec_rates = df.groupby("recording_id")["alert"].mean()
            stat_rows.append(
                {
                    "analysis": "epoch_level_false_alert_proxy",
                    "threshold_quantile": float(thr["threshold_quantile"]),
                    "threshold": threshold,
                    "state": state,
                    "window": "non-FoG proxy",
                    "n_events": "",
                    "n_recordings": int(df["recording_id"].nunique()),
                    "event_hit_rate": "",
                    "epoch_alert_rate": float(df["alert"].mean()) if len(df) else np.nan,
                    "recording_mean_hit_rate": float(rec_rates.mean()) if len(rec_rates) else np.nan,
                    "recording_median_hit_rate": float(rec_rates.median()) if len(rec_rates) else np.nan,
                    "mean_PFCI_v2": float(df["PFCI_v2"].mean()) if len(df) else np.nan,
                    "median_PFCI_v2": float(df["PFCI_v2"].median()) if len(df) else np.nan,
                    "interpretation": label,
                    "source_csv": source(
                        v2 / "features" / ("pfci_v2_epoch_roi_all_available.csv" if state == "NW" else "pfci_v2_pseudo_onset_all_candidates.csv")
                    ),
                }
            )

    sliding_rows: list[dict[str, object]] = []
    lead_rows: list[dict[str, object]] = []
    lead_definitions = [
        ("boundary_pre_onset", "window_end_sec <= 0", sliding.loc[sliding["window_end_sec"].le(0)].copy()),
        ("strict_pre_onset_1s", "window_end_sec <= -1", sliding.loc[sliding["window_end_sec"].le(-1)].copy()),
    ]
    for definition, definition_rule, pre in lead_definitions:
        for _, thr in thresholds.iterrows():
            threshold = float(thr["threshold"])
            for (rec, event_id), g in pre.groupby(["recording_id", "event_id"]):
                g = g.sort_values(["window_start_sec", "window_end_sec"])
                hits = g.loc[g["PFCI_v2"].ge(threshold)].copy()
                any_hit = len(hits) > 0
                max_lead = float((-hits["window_end_sec"]).max()) if any_hit else np.nan
                latest_lead = float((-hits["window_end_sec"]).min()) if any_hit else np.nan
                first_hit = hits.iloc[0] if any_hit else None
                row = {
                    "window_definition": definition,
                    "window_definition_rule": definition_rule,
                    "threshold_quantile": float(thr["threshold_quantile"]),
                    "threshold": threshold,
                    "recording_id": rec,
                    "subject_id": g["subject_id"].iloc[0],
                    "task_id": g["task_id"].iloc[0],
                    "event_id": event_id,
                    "n_pre_onset_windows": int(len(g)),
                    "any_pre_onset_alert": int(any_hit),
                    "n_alert_windows": int(len(hits)),
                    "max_lead_time_sec": max_lead,
                    "latest_alert_lead_time_sec": latest_lead,
                    "first_alert_window": first_hit["state"] if any_hit else "",
                    "first_alert_PFCI_v2": float(first_hit["PFCI_v2"]) if any_hit else np.nan,
                }
                sliding_rows.append(row)
            ev = pd.DataFrame(
                [
                    r
                    for r in sliding_rows
                    if r["window_definition"] == definition and r["threshold_quantile"] == float(thr["threshold_quantile"])
                ]
            )
            hit = ev.loc[ev["any_pre_onset_alert"].eq(1)]
            rec_rates = ev.groupby("recording_id")["any_pre_onset_alert"].mean()
            lead_rows.append(
                {
                    "analysis": "sliding_pre_onset_threshold",
                    "window_definition": definition,
                    "window_definition_rule": definition_rule,
                    "threshold_quantile": float(thr["threshold_quantile"]),
                    "threshold": threshold,
                    "n_events": int(len(ev)),
                    "n_recordings": int(ev["recording_id"].nunique()) if len(ev) else 0,
                    "event_any_alert_rate": float(ev["any_pre_onset_alert"].mean()) if len(ev) else np.nan,
                    "recording_mean_any_alert_rate": float(rec_rates.mean()) if len(rec_rates) else np.nan,
                    "median_max_lead_time_sec_among_alerted": float(hit["max_lead_time_sec"].median()) if len(hit) else np.nan,
                    "median_latest_alert_lead_time_sec_among_alerted": float(hit["latest_alert_lead_time_sec"].median()) if len(hit) else np.nan,
                    "mean_alert_windows_among_alerted": float(hit["n_alert_windows"].mean()) if len(hit) else np.nan,
                    "interpretation": "pre-onset engineering proxy; not a real-time clinical detector",
                    "source_csv": source(v2 / "features" / "pfci_v2_sliding_window_features.csv"),
                }
            )

    event_detail = pd.DataFrame(event_rows)
    event_stats = pd.DataFrame(stat_rows)
    lead_detail = pd.DataFrame(sliding_rows)
    lead_stats = pd.DataFrame(lead_rows)
    event_detail.to_csv(out / "statistics" / "jne_event_level_pseudo_alert_events.csv", index=False)
    event_stats.to_csv(out / "statistics" / "jne_event_level_pseudo_alert_stats.csv", index=False)
    lead_detail.to_csv(out / "statistics" / "jne_event_level_sliding_lead_time_events.csv", index=False)
    lead_stats.to_csv(out / "statistics" / "jne_event_level_sliding_lead_time_stats.csv", index=False)
    return event_stats, event_detail, lead_stats, lead_detail


def select_benchmark_epochs(filtered_results: Path, filtered_dir: Path, raw_zip: Path, recording_id: str, n_windows: int) -> tuple[pd.Series | None, pd.DataFrame]:
    rec_df, _ = audit_raw_zip(raw_zip)
    rec_df["recording_id"] = rec_df["recording_id"].map(fmt_rec)
    align_df = audit_alignment(filtered_dir, rec_df)
    epochs = pd.read_csv(filtered_results / "epochs" / "epoch_index_from_raw.csv")
    epochs = epochs[epochs["valid"].astype(bool)].copy()
    epochs = epochs[epochs["state"].isin(["NW", "PreLate", "PreControl"])].copy()
    epochs = add_raw_samples(epochs, align_df)
    epochs["recording_id"] = epochs["recording_id"].map(fmt_rec)
    rec_id = fmt_rec(recording_id)
    rec_epochs = epochs.loc[epochs["recording_id"].eq(rec_id)].copy()
    if rec_epochs.empty:
        rec_id = str(rec_df["recording_id"].iloc[0])
        rec_epochs = epochs.loc[epochs["recording_id"].eq(rec_id)].copy()
    rec_epochs = rec_epochs.sort_values(["task_id", "start_sample", "state"]).head(n_windows)
    rec = rec_df.loc[rec_df["recording_id"].eq(rec_id)].iloc[0] if not rec_df.loc[rec_df["recording_id"].eq(rec_id)].empty else None
    return rec, rec_epochs


def runtime_benchmark(args: argparse.Namespace, out: Path) -> pd.DataFrame:
    raw_zip = Path(args.raw_zip)
    if not raw_zip.exists():
        fallback = out / "logs" / "jne_raw_channel_pair_runtime.csv"
        if fallback.exists():
            rt = pd.read_csv(fallback).iloc[0]
            df = pd.DataFrame(
                [
                    {
                        "mode": "raw_channel_pair_existing_log",
                        "recording_id": "",
                        "n_windows": int(rt.get("n_epoch_variant_rows", 0)),
                        "prep_sec": "",
                        "component_eval_sec_total": float(rt["elapsed_sec"]),
                        "component_eval_ms_per_window": float(rt["elapsed_sec"]) * 1000 / max(float(rt["n_epoch_variant_rows"]), 1.0),
                        "total_sec": float(rt["elapsed_sec"]),
                        "note": "Fallback from existing full raw channel-pair runtime log; raw zip not available.",
                        "source_csv": source(fallback),
                    }
                ]
            )
            df.to_csv(out / "statistics" / "jne_runtime_benchmark.csv", index=False)
            return df
        return pd.DataFrame()

    rec, rec_epochs = select_benchmark_epochs(
        Path(args.filtered_results),
        Path(args.filtered_dir),
        raw_zip,
        args.benchmark_recording,
        args.benchmark_windows,
    )
    if rec is None or rec_epochs.empty:
        return pd.DataFrame()

    rows = []
    with zipfile.ZipFile(raw_zip) as zf:
        t_read0 = time.perf_counter()
        raw = read_raw_recording(zf, rec)
        read_sec = time.perf_counter() - t_read0
        chmap = channel_map(rec["channel_names"])
        t_var0 = time.perf_counter()
        variants = make_variants(raw, chmap)
        variant_sec = time.perf_counter() - t_var0
    eeg = variants.get("raw_mastoid", next(iter(variants.values())))
    del raw
    rec_id = fmt_rec(rec["recording_id"])

    t0 = time.perf_counter()
    roi_ts = roi_timeseries(eeg)
    roi_analytic = {band: band_roi_analytic(roi_ts, band) for band in BANDS}
    roi_prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _, ep in rec_epochs.iterrows():
        compute_components(roi_analytic, int(ep["raw_500_start"]), int(ep["raw_500_end"]))
    roi_eval = time.perf_counter() - t1
    rows.append(
        {
            "mode": "raw_mastoid_roi_average",
            "recording_id": rec_id,
            "n_windows": int(len(rec_epochs)),
            "raw_read_sec": read_sec,
            "reference_resample_sec": variant_sec,
            "prep_sec": roi_prep,
            "component_eval_sec_total": roi_eval,
            "component_eval_ms_per_window": roi_eval * 1000 / max(len(rec_epochs), 1),
            "total_sec": read_sec + variant_sec + roi_prep + roi_eval,
            "note": "Local single-recording benchmark; machine-dependent.",
            "source_csv": source(Path(args.filtered_results) / "epochs" / "epoch_index_from_raw.csv"),
        }
    )

    t0 = time.perf_counter()
    cp_analytic = {band: band_channel_analytic(eeg, band) for band in BANDS}
    cp_prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _, ep in rec_epochs.iterrows():
        channel_pair_components(cp_analytic, int(ep["raw_500_start"]), int(ep["raw_500_end"]))
    cp_eval = time.perf_counter() - t1
    rows.append(
        {
            "mode": "raw_mastoid_channel_pair",
            "recording_id": rec_id,
            "n_windows": int(len(rec_epochs)),
            "raw_read_sec": read_sec,
            "reference_resample_sec": variant_sec,
            "prep_sec": cp_prep,
            "component_eval_sec_total": cp_eval,
            "component_eval_ms_per_window": cp_eval * 1000 / max(len(rec_epochs), 1),
            "total_sec": read_sec + variant_sec + cp_prep + cp_eval,
            "note": "Local single-recording benchmark; machine-dependent.",
            "source_csv": source(Path(args.filtered_results) / "epochs" / "epoch_index_from_raw.csv"),
        }
    )
    df = pd.DataFrame(rows)
    df.to_csv(out / "statistics" / "jne_runtime_benchmark.csv", index=False)
    return df


def check_file(category: str, label: str, path: Path, required: bool = True) -> dict[str, object]:
    exists = path.exists()
    rows = ""
    cols = ""
    try:
        if exists and path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            rows = int(len(df))
            cols = int(len(df.columns))
    except Exception:
        rows = "read_error"
        cols = "read_error"
    return {
        "category": category,
        "item": label,
        "path": source(path),
        "required": int(required),
        "exists": int(exists),
        "n_rows": rows,
        "n_columns": cols,
        "status": "PASS" if exists or not required else "MISSING",
    }


def reproducibility_audit(jne: Path, v2: Path, raw_results: Path, raw_eeg: Path, manuscript: Path) -> pd.DataFrame:
    checks: list[dict[str, object]] = []
    for fig in [
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure1_measurement_and_primary_effect.png", "Nature Figure 1 PNG"),
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure1_measurement_and_primary_effect.pdf", "Nature Figure 1 PDF"),
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure1_measurement_and_primary_effect.svg", "Nature Figure 1 SVG"),
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure2_temporal_specificity.png", "Nature Figure 2 PNG"),
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure3_robustness.png", "Nature Figure 3 PNG"),
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure4_discriminant_validity.png", "Nature Figure 4 PNG"),
        (v2 / "figures" / "nature_style" / "main" / "Nature_Figure5_connectivity_architecture.png", "Nature Figure 5 PNG"),
        (raw_eeg / "figures" / "FigureS15_raw_preprocessing_validation.png", "Figure S15 PNG"),
        (jne / "figures" / "FigureS16_jne_engineering_validations.png", "Figure S16 PNG"),
        (jne / "figures" / "FigureS17_jne_hard_experiments.png", "Figure S17 PNG"),
        (jne / "figures" / "FigureS19_jne_defensive_validations.png", "Figure S19 PNG"),
    ]:
        checks.append(check_file("figure_output", fig[1], fig[0]))
    for src in [
        (v2 / "source_data" / "nature_style" / "Nature_Figure1_source_data.csv", "Nature Figure 1 source data"),
        (v2 / "source_data" / "nature_style" / "Nature_Figure2_source_data.csv", "Nature Figure 2 source data"),
        (v2 / "source_data" / "nature_style" / "Nature_Figure3_source_data.csv", "Nature Figure 3 source data"),
        (v2 / "source_data" / "nature_style" / "Nature_Figure4_source_data.csv", "Nature Figure 4 source data"),
        (v2 / "source_data" / "nature_style" / "Nature_Figure5_source_data.csv", "Nature Figure 5 source data"),
        (raw_eeg / "source_data" / "FigureS15_raw_validation_source_data.csv", "Figure S15 source data"),
        (jne / "source_data" / "FigureS16_jne_validation_source_data.csv", "Figure S16 source data"),
        (jne / "source_data" / "FigureS17_jne_hard_experiments_source_data.csv", "Figure S17 source data"),
        (jne / "source_data" / "FigureS19_jne_defensive_validations_source_data.csv", "Figure S19 source data"),
    ]:
        checks.append(check_file("figure_source_data", src[1], src[0]))
    for stat in [
        (raw_results / "audit" / "recording_audit.csv", "filtered recording audit"),
        (raw_results / "events" / "fog_events_from_raw.csv", "filtered FoG event extraction"),
        (raw_results / "epochs" / "epoch_index_from_raw.csv", "filtered epoch index"),
        (v2 / "statistics" / "pfci_v2_primary_stats.csv", "primary PFCI statistics"),
        (v2 / "statistics" / "pfci_v2_state_specificity_stats.csv", "temporal specificity statistics"),
        (v2 / "statistics" / "pfci_v2_artifact_stats.csv", "filtered artifact exclusion statistics"),
        (raw_eeg / "statistics" / "pfci_raw_preprocessing_sensitivity_stats.csv", "raw EEG preprocessing statistics"),
        (jne / "statistics" / "jne_artifact_dose_response_stats.csv", "JNE artifact dose-response statistics"),
        (jne / "statistics" / "jne_raw_channel_pair_stats.csv", "raw channel-pair statistics"),
        (jne / "statistics" / "jne_generalization_summary.csv", "generalization statistics"),
        (jne / "statistics" / "jne_event_level_pseudo_alert_stats.csv", "event-level pseudo-alert statistics"),
        (jne / "statistics" / "jne_event_level_sliding_lead_time_stats.csv", "sliding lead-time statistics"),
        (jne / "statistics" / "jne_runtime_benchmark.csv", "runtime benchmark"),
        (jne / "statistics" / "jne_alternative_index_subset_benchmark.csv", "alternative-index benchmark"),
        (jne / "statistics" / "jne_cross_baseline_generalization_stats.csv", "cross-baseline generalization"),
        (jne / "statistics" / "jne_hierarchical_event_model_coefficients.csv", "hierarchical event model"),
        (jne / "statistics" / "jne_frequency_resolved_wpli_stats.csv", "frequency-resolved connectivity"),
    ]:
        checks.append(check_file("statistics", stat[1], stat[0]))
    for table in [
        "Table_1_dataset_audit_by_recording.csv",
        "Table_2_primary_temporal_results.csv",
        "Table_3_robustness_validation.csv",
        "Table_4_artifact_controls.csv",
        "Table_5_components_and_specificity.csv",
        "Table_6_power_decoding_reliability.csv",
        "Table_7_claim_evidence_strength.csv",
        "Table_8_figure_source_map.csv",
        "Table_9_raw_eeg_validation.csv",
        "Table_10_jne_engineering_validation.csv",
        "Table_11_jne_hard_experiments.csv",
        "Table_12_jne_event_level_engineering.csv",
        "Table_13_jne_runtime_reproducibility_audit.csv",
        "Table_14_jne_main_figure_map.csv",
        "Table_15_jne_defensive_validations.csv",
    ]:
        checks.append(check_file("manuscript_table", table.replace(".csv", ""), manuscript / "tables" / table, required=table.startswith("Table_") and not table.startswith("Table_13")))
    audit = pd.DataFrame(checks)
    audit.to_csv(jne / "statistics" / "jne_final_reproducibility_audit.csv", index=False)
    return audit


def table_event_level(event_stats: pd.DataFrame, lead_stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in event_stats.iterrows():
        if float(r["threshold_quantile"]) != 0.95:
            continue
        rows.append(
            {
                "analysis": r["analysis"],
                "state_or_proxy": r["state"],
                "window": r["window"],
                "threshold": "NW 95th percentile",
                "n_events_or_epochs": r["n_events"] if r["n_events"] != "" else "",
                "n_recordings": r["n_recordings"],
                "event_hit_or_epoch_alert_rate": fnum(
                    r["event_hit_rate"] if str(r.get("event_hit_rate", "")) not in ["", "nan"] else r.get("epoch_alert_rate", "")
                ),
                "recording_mean_rate": fnum(r["recording_mean_hit_rate"]),
                "interpretation_for_paper": r["interpretation"],
                "source_csv": source("results_pfci_jne/statistics/jne_event_level_pseudo_alert_stats.csv"),
            }
        )
    for _, r in lead_stats.iterrows():
        if float(r["threshold_quantile"]) != 0.95:
            continue
        rows.append(
            {
                "analysis": "sliding_window_lead_time",
                "state_or_proxy": r.get("window_definition", "pre-onset sliding windows"),
                "window": r.get("window_definition_rule", "-8 to 0 s sliding windows"),
                "threshold": "NW 95th percentile",
                "n_events_or_epochs": r["n_events"],
                "n_recordings": r["n_recordings"],
                "event_hit_or_epoch_alert_rate": fnum(r["event_any_alert_rate"]),
                "recording_mean_rate": fnum(r["recording_mean_any_alert_rate"]),
                "interpretation_for_paper": "Engineering proxy only; supports feasibility discussion without clinical prediction claim.",
                "source_csv": source("results_pfci_jne/statistics/jne_event_level_sliding_lead_time_stats.csv"),
            }
        )
    return pd.DataFrame(rows)


def table_runtime_audit(runtime: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in runtime.iterrows():
        rows.append(
            {
                "block": "runtime_benchmark",
                "item": r["mode"],
                "n": int(r["n_windows"]) if str(r["n_windows"]) != "" else "",
                "metric": "component_eval_ms_per_window",
                "value": fnum(r["component_eval_ms_per_window"], 4),
                "status": "machine-dependent benchmark",
                "source_csv": source("results_pfci_jne/statistics/jne_runtime_benchmark.csv"),
            }
        )
    grouped = audit.groupby("category")["status"].agg(total="count", passed=lambda x: int((x == "PASS").sum())).reset_index()
    for _, r in grouped.iterrows():
        rows.append(
            {
                "block": "reproducibility_audit",
                "item": r["category"],
                "n": int(r["total"]),
                "metric": "files_present",
                "value": f"{int(r['passed'])}/{int(r['total'])}",
                "status": "PASS" if int(r["passed"]) == int(r["total"]) else "CHECK",
                "source_csv": source("results_pfci_jne/statistics/jne_final_reproducibility_audit.csv"),
            }
        )
    return pd.DataFrame(rows)


def make_figure_s18(
    event_stats: pd.DataFrame,
    lead_stats: pd.DataFrame,
    runtime: pd.DataFrame,
    audit: pd.DataFrame,
    out: Path,
) -> pd.DataFrame:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    src_rows: list[dict[str, object]] = []
    q95 = event_stats.loc[event_stats["threshold_quantile"].astype(float).eq(0.95)].copy()
    fig = plt.figure(figsize=(7.3, 6.0), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.44)

    ax = fig.add_subplot(gs[0, 0])
    plot_order = ["NW", "PseudoPre", "PreEarly", "PreLate", "PreControl"]
    labels = {
        "NW": "NW",
        "PseudoPre": "Pseudo",
        "PreEarly": "-5:-2",
        "PreLate": "-2:0",
        "PreControl": "-2:-0.5",
    }
    vals = []
    for state in plot_order:
        rr = q95.loc[q95["state"].eq(state)].iloc[0]
        val = rr["event_hit_rate"] if rr["event_hit_rate"] != "" else rr["epoch_alert_rate"]
        vals.append(float(val))
        src_rows.append({"panel": "A", "metric": "hit_or_false_alert_rate", "label": state, "value": float(val), "source_csv": source(out / "statistics" / "jne_event_level_pseudo_alert_stats.csv")})
    colors = [COL["gray"], COL["orange"], COL["blue"], COL["teal"], COL["magenta"]]
    ax.bar(np.arange(len(vals)), vals, color=colors, width=0.68)
    ax.set_xticks(np.arange(len(vals)), [labels[x] for x in plot_order], rotation=0)
    ax.set_ylabel("Rate above NW 95th threshold")
    ax.set_ylim(0, max(vals) * 1.30)
    ax.set_title("Event-level pseudo-alert proxy", loc="left", fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.text(-0.18, 1.08, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")

    ax = fig.add_subplot(gs[0, 1])
    lead = lead_stats.loc[lead_stats.get("window_definition", "").eq("strict_pre_onset_1s")].copy()
    if lead.empty:
        lead = lead_stats.copy()
    qs = lead["threshold_quantile"].astype(float).to_numpy()
    hit_rate = lead["event_any_alert_rate"].astype(float).to_numpy()
    med_lead = lead["median_latest_alert_lead_time_sec_among_alerted"].astype(float).to_numpy()
    x = np.arange(len(qs))
    ax.bar(x - 0.18, hit_rate, width=0.36, color=COL["teal"], label="Any pre-onset alert")
    ax2 = ax.twinx()
    ax2.plot(x + 0.18, med_lead, color=COL["magenta"], marker="o", lw=1.6, label="Median latest lead")
    ax.set_xticks(x, [f"q{int(q*100):02d}" if q < 0.975 else "q97.5" for q in qs])
    ax.set_ylabel("Event hit rate")
    ax2.set_ylabel("Lead time (s)")
    ax.set_title("Strict sliding lead-time proxy", loc="left", fontweight="bold")
    ax.set_ylim(0, min(1.0, max(hit_rate) * 1.25))
    ax2.set_ylim(0, max(1.0, np.nanmax(med_lead) * 1.30))
    for _, r in lead.iterrows():
        label = f"{r.get('window_definition', 'pre_onset')} q{r['threshold_quantile']}"
        src_rows.append({"panel": "B", "metric": "event_any_alert_rate", "label": label, "value": float(r["event_any_alert_rate"]), "source_csv": source(out / "statistics" / "jne_event_level_sliding_lead_time_stats.csv")})
        src_rows.append({"panel": "B", "metric": "median_latest_alert_lead_time_sec", "label": label, "value": float(r["median_latest_alert_lead_time_sec_among_alerted"]), "source_csv": source(out / "statistics" / "jne_event_level_sliding_lead_time_stats.csv")})
    ax.text(-0.18, 1.08, "B", transform=ax.transAxes, fontsize=12, fontweight="bold")

    ax = fig.add_subplot(gs[1, 0])
    if not runtime.empty:
        runtime_plot = runtime.copy()
        runtime_plot["short"] = runtime_plot["mode"].str.replace("raw_mastoid_", "", regex=False).str.replace("_", "\n")
        vals = runtime_plot["component_eval_ms_per_window"].astype(float).to_numpy()
        ax.bar(np.arange(len(vals)), vals, color=[COL["blue"], COL["teal"]][: len(vals)], width=0.62)
        ax.set_xticks(np.arange(len(vals)), runtime_plot["short"])
        ax.set_ylabel("ms per window")
        for i, (_, r) in enumerate(runtime_plot.iterrows()):
            ax.text(i, vals[i] + max(vals) * 0.04, f"{vals[i]:.2f}", ha="center", va="bottom", fontsize=7)
            src_rows.append({"panel": "C", "metric": "component_eval_ms_per_window", "label": r["mode"], "value": float(r["component_eval_ms_per_window"]), "source_csv": source(out / "statistics" / "jne_runtime_benchmark.csv")})
    ax.set_title("Local compute benchmark", loc="left", fontweight="bold")
    ax.text(-0.18, 1.08, "C", transform=ax.transAxes, fontsize=12, fontweight="bold")

    ax = fig.add_subplot(gs[1, 1])
    grouped = audit.groupby("category")["status"].agg(total="count", passed=lambda x: int((x == "PASS").sum())).reset_index()
    category_label = {
        "statistics": "statistics",
        "manuscript_table": "manuscript tables",
        "figure_source_data": "figure source data",
        "figure_output": "figure outputs",
    }
    ypos = np.arange(len(grouped))
    total = grouped["total"].astype(float).to_numpy()
    passed = grouped["passed"].astype(float).to_numpy()
    ax.barh(ypos, total, color=COL["light"], height=0.55)
    ax.barh(ypos, passed, color=COL["blue"], height=0.55)
    ax.set_yticks(ypos, [category_label.get(x, x) for x in grouped["category"]])
    ax.set_xlabel("Files checked")
    ax.set_title("Traceability audit", loc="left", fontweight="bold")
    for i, r in grouped.iterrows():
        ax.text(float(r["total"]) + 0.2, i, f"{int(r['passed'])}/{int(r['total'])}", va="center", fontsize=7)
        src_rows.append({"panel": "D", "metric": "audit_passed_over_total", "label": r["category"], "value": f"{int(r['passed'])}/{int(r['total'])}", "source_csv": source(out / "statistics" / "jne_final_reproducibility_audit.csv")})
    ax.set_xlim(0, max(total) + 4)
    ax.text(-0.18, 1.08, "D", transform=ax.transAxes, fontsize=12, fontweight="bold")

    source_df = pd.DataFrame(src_rows)
    source_df.to_csv(out / "source_data" / "FigureS18_jne_final_closure_source_data.csv", index=False)
    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(out / "figures" / f"FigureS18_jne_final_closure{ext}", dpi=450, bbox_inches="tight")
    plt.close(fig)
    return source_df


def append_legend(manuscript: Path) -> None:
    legend_path = manuscript / "figure_legends_draft.md"
    text = legend_path.read_text(encoding="utf-8") if legend_path.exists() else "# Figure Legends\n"
    marker = "## Figure S18."
    if marker in text:
        return
    addition = """

## Figure S18. Event-level engineering proxy, runtime, and reproducibility closure

(A) Event-level threshold summary using the 95th percentile of normal-walking PFCI as a fixed threshold. NW and pseudo-onset bars are false-alert proxies; pre-FoG bars are event-level hit rates. (B) Strict sliding-window pre-onset threshold analysis using only windows ending at least 1 s before FoG onset. Lead time is an engineering proxy from offline event-aligned windows, not a real-time clinical prediction latency. (C) Local runtime benchmark for raw mastoid-referenced ROI-average and channel-pair PFCI component evaluation. Runtime is machine-dependent. (D) File-level audit of generated figure outputs, source-data CSVs, statistics, and manuscript tables.
"""
    legend_path.write_text(text.rstrip() + addition + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    jne = Path(args.jne_results)
    v2 = Path(args.v2_results)
    raw_results = Path(args.filtered_results)
    raw_eeg = Path(args.raw_eeg_results)
    manuscript = Path(args.manuscript_dir)
    ensure(jne)

    event_stats, _, lead_stats, _ = event_level_pseudo_alerts(v2, jne)
    runtime = runtime_benchmark(args, jne)
    event_table = table_event_level(event_stats, lead_stats)
    save_table(event_table, manuscript, "Table_12_jne_event_level_engineering", "Table 12. JNE event-level engineering analysis")

    preliminary_audit = reproducibility_audit(jne, v2, raw_results, raw_eeg, manuscript)
    figure_source = make_figure_s18(event_stats, lead_stats, runtime, preliminary_audit, jne)
    save_table(
        table_runtime_audit(runtime, preliminary_audit),
        manuscript,
        "Table_13_jne_runtime_reproducibility_audit",
        "Table 13. Runtime benchmark and reproducibility audit",
    )

    # Add the newly generated S18 outputs to the final audit after the figure exists.
    final_audit = reproducibility_audit(jne, v2, raw_results, raw_eeg, manuscript)
    s18_checks = [
        check_file("figure_output", "Figure S18 PNG", jne / "figures" / "FigureS18_jne_final_closure.png"),
        check_file("figure_output", "Figure S18 PDF", jne / "figures" / "FigureS18_jne_final_closure.pdf"),
        check_file("figure_output", "Figure S18 SVG", jne / "figures" / "FigureS18_jne_final_closure.svg"),
        check_file("figure_source_data", "Figure S18 source data", jne / "source_data" / "FigureS18_jne_final_closure_source_data.csv"),
    ]
    audit = pd.concat([final_audit, pd.DataFrame(s18_checks)], ignore_index=True)
    audit.to_csv(jne / "statistics" / "jne_final_reproducibility_audit.csv", index=False)
    audit_md = "# JNE Final Reproducibility Audit\n\n" + to_markdown(audit) + "\n"
    (manuscript / "JNE_final_reproducibility_audit.md").write_text(audit_md, encoding="utf-8")
    figure_source = make_figure_s18(event_stats, lead_stats, runtime, audit, jne)
    save_table(table_runtime_audit(runtime, audit), manuscript, "Table_13_jne_runtime_reproducibility_audit", "Table 13. Runtime benchmark and reproducibility audit")
    append_legend(manuscript)

    print("Final JNE closure experiments complete.", flush=True)
    print(f"  Event stats: {jne / 'statistics' / 'jne_event_level_pseudo_alert_stats.csv'}", flush=True)
    print(f"  Lead-time stats: {jne / 'statistics' / 'jne_event_level_sliding_lead_time_stats.csv'}", flush=True)
    print(f"  Runtime benchmark: {jne / 'statistics' / 'jne_runtime_benchmark.csv'}", flush=True)
    print(f"  Figure S18 source rows: {len(figure_source)}", flush=True)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
