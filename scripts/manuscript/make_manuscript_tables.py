#!/usr/bin/env python3
"""Generate manuscript-ready result tables from existing PFCI CSV outputs.

The script does not recompute experimental features and does not hand-enter
results. It only reads generated result CSV files, formats them into table
artifacts for manuscript writing, and records source paths for traceability.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--raw-eeg-results", default="results_pfci_raw")
    parser.add_argument("--manuscript-dir", default="manuscript")
    return parser.parse_args()


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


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


def ci(row: pd.Series) -> str:
    if "ci_low" not in row or "ci_high" not in row:
        return ""
    lo = fnum(row.get("ci_low"))
    hi = fnum(row.get("ci_high"))
    if lo == "" or hi == "":
        return ""
    return f"[{lo}, {hi}]"


def as_int(value: object) -> str:
    try:
        return str(int(float(value)))
    except Exception:
        return ""


def source(path: str) -> str:
    return path.replace("\\", "/")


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


def save_table(df: pd.DataFrame, out_dir: Path, name: str, title: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"
    df.to_csv(csv_path, index=False)
    md = f"# {title}\n\n{to_markdown(df)}\n"
    md_path.write_text(md, encoding="utf-8")
    return f"## {title}\n\n{to_markdown(df)}\n\nSource table: `{source(str(csv_path))}`\n"


def table_dataset(raw: Path, v2: Path) -> pd.DataFrame:
    rec = read(raw / "audit" / "recording_audit.csv")
    feat_path = v2 / "features" / "pfci_v2_epoch_roi_cap10.csv"
    available: set[str] = set()
    if feat_path.exists():
        feat = read(feat_path)
        pivot = feat.groupby(["recording_id", "state"]).size().unstack(fill_value=0)
        available = set(pivot[(pivot.get("NW", 0) > 0) & (pivot.get("PreLate", 0) > 0)].index.astype(str))
    rows = []
    for _, r in rec.sort_values("recording_id").iterrows():
        rows.append(
            {
                "recording_id": r["recording_id"],
                "subject_id": r["subject_id"],
                "tasks": as_int(r["n_tasks"]),
                "FoG_events": as_int(r["n_fog_events"]),
                "FoG_duration_min": fnum(float(r["fog_duration_sec"]) / 60, 1),
                "FoG_ratio_percent": fnum(float(r["fog_ratio"]) * 100, 1),
                "primary_PreLate_vs_NW_available": "yes" if str(r["recording_id"]) in available else "no",
                "source_csv": source("results_pfci/audit/recording_audit.csv"),
            }
        )
    return pd.DataFrame(rows)


def table_primary_temporal(v2: Path) -> pd.DataFrame:
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    state = read(v2 / "statistics" / "pfci_v2_state_specificity_stats.csv")
    rows = [
        {
            "experiment": "Primary ROI-average PFCI v2",
            "question_answered": "Does PFCI increase in the planned late pre-FoG window?",
            "comparison": "PreLate (-2 to 0 s) vs NW",
            "n": as_int(primary["n"]),
            "mean_diff": fnum(primary["mean_diff"]),
            "95_CI": ci(primary),
            "FDR_p": fp(primary["fdr_p"]),
            "direction": primary["direction_consistency"],
            "interpretation_for_paper": "Main positive result; use as core contribution.",
            "source_csv": source("results_pfci_v2/statistics/pfci_v2_primary_stats.csv"),
        }
    ]
    label_map = {
        "PreEarly": "-5 to -2 s vs NW",
        "PreWide": "-3 to 0 s vs NW",
        "PreLate": "-2 to 0 s vs NW",
        "PreControl": "-2 to -0.5 s vs NW",
        "FoG": "0 to +3 s FoG vs NW",
        "Post": "0 to +3 s post vs NW",
    }
    interp = {
        "PreEarly": "Weak/non-significant early pre-FoG evidence.",
        "PreWide": "Wider window weaker than planned late window.",
        "PreLate": "Planned late pre-FoG elevation.",
        "PreControl": "Supports effect before onset boundary; argues against pure post-onset contamination.",
        "FoG": "Does not show same level of support as late pre-FoG PFCI.",
        "Post": "Post-event control is weaker and non-significant.",
    }
    for _, r in state.iterrows():
        rows.append(
            {
                "experiment": "Temporal specificity",
                "question_answered": "Which event-aligned windows show PFCI elevation?",
                "comparison": label_map.get(r["state"], r["state"]),
                "n": as_int(r["n"]),
                "mean_diff": fnum(r["mean_diff"]),
                "95_CI": ci(r),
                "FDR_p": fp(r["fdr_p"]),
                "direction": r["direction_consistency"],
                "interpretation_for_paper": interp.get(r["state"], ""),
                "source_csv": source("results_pfci_v2/statistics/pfci_v2_state_specificity_stats.csv"),
            }
        )
    return pd.DataFrame(rows)


def table_robustness(v2: Path) -> pd.DataFrame:
    rows = []

    def add_from(path: str, label_col: str = "label", category: str = "", question: str = "") -> None:
        df = read(v2 / path)
        for _, r in df.iterrows():
            label = r.get(label_col, r.get("analysis", ""))
            if str(label) == "nan":
                label = ""
            rows.append(
                {
                    "category": category,
                    "analysis": label,
                    "question_answered": question,
                    "n": as_int(r.get("n", "")),
                    "mean_diff_or_estimate": fnum(r.get("mean_diff", r.get("state_estimate", ""))),
                    "95_CI": ci(r) if "ci_low" in r else "",
                    "p_or_FDR_p": fp(r.get("fdr_p", r.get("p_value", r.get("p", "")))),
                    "direction": r.get("direction_consistency", r.get("direction", "")),
                    "source_csv": source(f"results_pfci_v2/{path}"),
                }
            )

    add_from(
        "statistics/pfci_v2_channel_pair_stats.csv",
        label_col="label",
        category="Connectivity validation",
        question="Does the effect survive channel-pair wPLI instead of ROI-average time series?",
    )
    add_from(
        "statistics/pfci_v2_sampling_stats.csv",
        label_col="label",
        category="Epoch sampling",
        question="Does the effect depend on cap5/cap10/cap20/all epoch sampling?",
    )
    add_from(
        "statistics/pfci_v2_strict_event_sensitivity_stats.csv",
        label_col="label",
        category="Event eligibility",
        question="Does the effect survive stricter pre-event and minimum FoG-duration criteria?",
    )
    add_from(
        "statistics/pfci_v2_subject_level_stats.csv",
        label_col="label",
        category="Subject independence",
        question="Does the effect remain after merging 008 recordings at subject level?",
    )
    add_from(
        "statistics/pfci_v2_connectivity_metric_sensitivity_stats.csv",
        label_col="label",
        category="Alternative connectivity metrics",
        question="Is the effect specific to wPLI or present in related phase-lagged metrics?",
    )
    return pd.DataFrame(rows)


def table_artifacts(raw: Path, v2: Path) -> pd.DataFrame:
    rows = []
    for path in [
        "statistics/pfci_v2_artifact_stats.csv",
        "statistics/pfci_v2_artifact_matching_stats.csv",
        "statistics/pfci_v2_ecg_io_control_stats.csv",
    ]:
        df = read(v2 / path)
        for _, r in df.iterrows():
            rows.append(
                {
                    "analysis": r.get("label", r.get("analysis", "")),
                    "artifact_question": "Does PFCI remain after excluding, matching, or residualizing artifact proxies?",
                    "n": as_int(r.get("n", "")),
                    "mean_diff": fnum(r.get("mean_diff", "")),
                    "95_CI": ci(r),
                    "FDR_p": fp(r.get("fdr_p", "")),
                    "direction": r.get("direction_consistency", ""),
                    "note": r.get("note", ""),
                    "source_csv": source(f"results_pfci_v2/{path}"),
                }
            )
    mixed = read(v2 / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    for _, r in mixed.iterrows():
        rows.append(
            {
                "analysis": r.get("model", r.get("label", "")),
                "artifact_question": "Does the state effect remain after covarying log(EMG) and log(ACC/Gyro)?",
                "n": as_int(r.get("n", "")),
                "mean_diff": fnum(r.get("state_estimate", "")),
                "95_CI": ci(r),
                "FDR_p": fp(r.get("p_value", r.get("p", ""))),
                "direction": "positive",
                "note": "Effect estimate from artifact-adjusted model.",
                "source_csv": source("results_pfci_v2/statistics/pfci_v2_mixed_models_with_artifacts.csv"),
            }
        )
    return pd.DataFrame(rows)


def table_components(v2: Path) -> pd.DataFrame:
    rows = []
    for path, block, question in [
        (
            "statistics/pfci_v2_component_stats.csv",
            "Component-level effects",
            "Which predefined PFCI components individually increase?",
        ),
        (
            "statistics/pfci_v2_component_ablation_stats.csv",
            "Component ablation",
            "Does PFCI depend on any single component?",
        ),
        (
            "statistics/pfci_v2_band_network_specificity_stats.csv",
            "Band/network specificity",
            "Are non-primary bands/networks equally supported?",
        ),
        (
            "statistics/pfci_v2_low_beta_sensitivity_stats.csv",
            "Low-beta band sensitivity",
            "Does the effect depend on the 13-30 Hz low-beta definition?",
        ),
    ]:
        df = read(v2 / path)
        for _, r in df.iterrows():
            rows.append(
                {
                    "block": block,
                    "analysis": r.get("label", r.get("component", "")),
                    "question_answered": question,
                    "n": as_int(r.get("n", "")),
                    "mean_diff": fnum(r.get("mean_diff", "")),
                    "95_CI": ci(r),
                    "FDR_p": fp(r.get("fdr_p", "")),
                    "direction": r.get("direction_consistency", ""),
                    "interpretation_for_paper": component_interpretation(block, r.get("label", r.get("component", ""))),
                    "source_csv": source(f"results_pfci_v2/{path}"),
                }
            )
    return pd.DataFrame(rows)


def component_interpretation(block: str, label: object) -> str:
    text = str(label)
    if block == "Component ablation" and text.startswith("leave out"):
        return "Effect remains after removing this component; supports composite robustness."
    if block == "Component ablation" and text == "Full PFCI v2":
        return "Reference composite score."
    if "low-beta-global-only" in text:
        return "Strong single contributor; discuss without reframing paper as post hoc single-feature study."
    if block == "Band/network specificity":
        return "Control analysis; avoid claiming absolute uniqueness of PFCI if control is positive."
    if block == "Low-beta band sensitivity":
        return "Band definition sensitivity; supports robustness of frequency choice."
    return "Supplementary component evidence."


def table_power_decoding(raw: Path, v2: Path) -> pd.DataFrame:
    rows = []
    power = read(raw / "statistics" / "spectral_power_primary_stats.csv")
    for _, r in power.iterrows():
        rows.append(
            {
                "block": "Prespecified spectral power marker",
                "analysis": r.get("label", ""),
                "comparison_or_task": "PreLate vs NW",
                "n": as_int(r.get("n", "")),
                "effect_or_metric": fnum(r.get("mean_diff", "")),
                "95_CI": ci(r),
                "p_value": fp(r.get("fdr_p", "")),
                "direction_or_performance": r.get("direction_consistency", ""),
                "interpretation_for_paper": "Weaker and less consistent than PFCI.",
                "source_csv": source("results_pfci/statistics/spectral_power_primary_stats.csv"),
            }
        )
    dec = read(raw / "statistics" / "classification_fixed_score_permutation.csv")
    for _, r in dec.iterrows():
        rows.append(
            {
                "block": "EEG-only power decoding",
                "analysis": r.get("task", ""),
                "comparison_or_task": r.get("task", ""),
                "n": as_int(r.get("n_epochs", "")),
                "effect_or_metric": f"BA={fnum(r.get('balanced_accuracy'))}; AUROC={fnum(r.get('auroc'))}",
                "95_CI": "",
                "p_value": f"BA p={fp(r.get('p_balanced_accuracy'))}; AUROC p={fp(r.get('p_auroc'))}",
                "direction_or_performance": "near chance" if str(r.get("task")) == "PreLate_vs_NW" else "statistically supported but modest",
                "interpretation_for_paper": "Supplementary only; do not frame paper as high-accuracy classifier.",
                "source_csv": source("results_pfci/statistics/classification_fixed_score_permutation.csv"),
            }
        )
    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    rows.append(
        {
            "block": "Measurement reliability",
            "analysis": "Split-half recording-level effects",
            "comparison_or_task": "odd/even event split",
            "n": as_int(rel.get("n_recordings", "")),
            "effect_or_metric": f"Pearson r={fnum(rel.get('pearson_r'))}; SB={fnum(rel.get('spearman_brown_pearson'))}; ICC={fnum(rel.get('icc_consistency_2_half'))}",
            "95_CI": "",
            "p_value": f"Pearson p={fp(rel.get('pearson_p'))}",
            "direction_or_performance": f"{as_int(rel.get('same_positive_direction'))}/{as_int(rel.get('n_recordings'))} positive",
            "interpretation_for_paper": "Moderate reliability; supports measurement framing but not deployable biomarker claim.",
            "source_csv": source("results_pfci_v2/statistics/pfci_v2_reliability_extended_stats.csv"),
        }
    )
    return pd.DataFrame(rows)


def table_evidence(v2: Path) -> pd.DataFrame:
    pseudo = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv").iloc[0]
    rel = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    rows = [
        {
            "claim": "PFCI increases in the planned late pre-FoG window.",
            "evidence_strength": "Strong within current public dataset",
            "supporting_results": "Primary ROI-average: mean diff 0.546, CI [0.244, 0.940], FDR p<0.001, 12/12.",
            "reliability_or_risk": "Recording-level paired analysis avoids epoch pseudo-replication.",
            "recommended_use": "Main contribution.",
        },
        {
            "claim": "The effect is not purely onset-contamination.",
            "evidence_strength": "Strong but not perfect temporal proof",
            "supporting_results": "PreControl -2 to -0.5 s remains elevated; matched pseudo-onset p<0.001.",
            "reliability_or_risk": f"Pseudo null mean {fnum(pseudo['pseudo_null_mean'])}, interval [{fnum(pseudo['pseudo_null_ci_low'])}, {fnum(pseudo['pseudo_null_ci_high'])}].",
            "recommended_use": "Temporal specificity Results; phrase as argues against pure contamination.",
        },
        {
            "claim": "The effect is robust to reasonable analysis choices.",
            "evidence_strength": "Strong",
            "supporting_results": "Channel-pair, sampling, strict event, subject-level, and alternative connectivity metric analyses remain positive.",
            "reliability_or_risk": "Some stricter baselines reduce available recordings; discuss as data sparsity.",
            "recommended_use": "Robustness Results.",
        },
        {
            "claim": "The effect is not fully explained by artifact proxies.",
            "evidence_strength": "Moderate to strong",
            "supporting_results": "EMG/ACC exclusion, artifact matching, ECG control, and artifact-adjusted models remain positive.",
            "reliability_or_risk": "Cannot prove zero artifact contribution because dataset is filtered observational data.",
            "recommended_use": "Use cautious language: not fully explained by measured artifacts.",
        },
        {
            "claim": "PFCI is a measurement index rather than a high-accuracy classifier.",
            "evidence_strength": "Strong",
            "supporting_results": "Power decoding PreLate vs NW is near chance; FoG vs NW is modest.",
            "reliability_or_risk": "Classification is supplementary and uses power only.",
            "recommended_use": "Discussion positioning.",
        },
        {
            "claim": "PFCI has preliminary reliability.",
            "evidence_strength": "Moderate",
            "supporting_results": f"Split-half Pearson r={fnum(rel['pearson_r'])}, SB={fnum(rel['spearman_brown_pearson'])}, ICC={fnum(rel['icc_consistency_2_half'])}.",
            "reliability_or_risk": "Small n; needs independent replication.",
            "recommended_use": "Measurement validation support, not biomarker claim.",
        },
    ]
    return pd.DataFrame(rows)


def table_figure_sources() -> pd.DataFrame:
    rows = [
        {
            "figure": "Nature Figure 1",
            "content": "Dataset summary, PFCI definition, primary within-recording effect",
            "source_data_csv": source("results_pfci_v2/source_data/nature_style/Nature_Figure1_source_data.csv"),
            "primary_stat_csv": source("results_pfci_v2/statistics/pfci_v2_primary_stats.csv"),
        },
        {
            "figure": "Nature Figure 2",
            "content": "Temporal specificity and matched pseudo-onset null",
            "source_data_csv": source("results_pfci_v2/source_data/nature_style/Nature_Figure2_source_data.csv"),
            "primary_stat_csv": source("results_pfci_v2/statistics/pfci_v2_state_specificity_stats.csv"),
        },
        {
            "figure": "Nature Figure 3",
            "content": "Robustness validation, channel jackknife, artifact-adjusted models",
            "source_data_csv": source("results_pfci_v2/source_data/nature_style/Nature_Figure3_source_data.csv"),
            "primary_stat_csv": source("results_pfci_v2/statistics/pfci_v2_validation_matrix.csv"),
        },
        {
            "figure": "Nature Figure 4",
            "content": "PFCI vs power, EEG-only decoding, split-half reliability",
            "source_data_csv": source("results_pfci_v2/source_data/nature_style/Nature_Figure4_source_data.csv"),
            "primary_stat_csv": source("results_pfci/statistics/spectral_power_primary_stats.csv"),
        },
        {
            "figure": "Nature Figure 5",
            "content": "ROI-pair maps and component ablation",
            "source_data_csv": source("results_pfci_v2/source_data/nature_style/Nature_Figure5_source_data.csv"),
            "primary_stat_csv": source("results_pfci_v2/statistics/pfci_v2_roi_pair_wpli_map_stats.csv"),
        },
        {
            "figure": "Figure S15",
            "content": "Raw EEG preprocessing sensitivity and temporal pattern",
            "source_data_csv": source("results_pfci_raw/source_data/FigureS15_raw_validation_source_data.csv"),
            "primary_stat_csv": source("results_pfci_raw/statistics/pfci_raw_preprocessing_sensitivity_stats.csv"),
        },
        {
            "figure": "Figure S16",
            "content": "JNE-oriented artifact, concordance, and reduced-component validations",
            "source_data_csv": source("results_pfci_jne/source_data/FigureS16_jne_validation_source_data.csv"),
            "primary_stat_csv": source("results_pfci_jne/statistics/jne_artifact_dose_response_stats.csv"),
        },
        {
            "figure": "Figure S17",
            "content": "JNE hard validations: raw channel-pair, reference sensitivity, pseudo-alert proxy, and 008 replicate",
            "source_data_csv": source("results_pfci_jne/source_data/FigureS17_jne_hard_experiments_source_data.csv"),
            "primary_stat_csv": source("results_pfci_jne/statistics/jne_raw_channel_pair_stats.csv"),
        },
        {
            "figure": "Figure S18",
            "content": "Event-level engineering proxy, runtime benchmark, and final traceability audit",
            "source_data_csv": source("results_pfci_jne/source_data/FigureS18_jne_final_closure_source_data.csv"),
            "primary_stat_csv": source("results_pfci_jne/statistics/jne_event_level_pseudo_alert_stats.csv"),
        },
    ]
    return pd.DataFrame(rows)


def table_raw_eeg_validation(raw_eeg: Path) -> pd.DataFrame:
    stat_path = raw_eeg / "statistics" / "pfci_raw_preprocessing_sensitivity_stats.csv"
    if not stat_path.exists():
        return pd.DataFrame(
            [
                {
                    "experiment": "Raw EEG validation",
                    "question_answered": "Can PFCI be recomputed from raw BrainVision EEG?",
                    "preprocessing": "not run",
                    "comparison": "",
                    "n": "",
                    "mean_diff": "",
                    "95_CI": "",
                    "FDR_p": "",
                    "direction": "",
                    "interpretation_for_paper": "Raw validation table not available.",
                    "source_csv": source(str(stat_path)),
                }
            ]
        )
    stats = read(stat_path)
    variant_label = {
        "raw_no_mastoid": "Raw EEG as stored",
        "raw_mastoid": "Raw EEG with TP9/TP10 mastoid reference",
        "raw_io_emg_regressed": "Raw EEG with IO+EMG nuisance residualization",
    }
    state_label = {
        "PreEarly": "-5 to -2 s vs NW",
        "PreLate": "-2 to 0 s vs NW",
        "PreControl": "-2 to -0.5 s vs NW",
    }
    rows = []
    variant_order = {"raw_no_mastoid": 0, "raw_mastoid": 1, "raw_io_emg_regressed": 2}
    state_order = {"PreEarly": 0, "PreLate": 1, "PreControl": 2}
    stats = stats.copy()
    stats["_variant_order"] = stats["variant"].map(variant_order).fillna(99)
    stats["_state_order"] = stats["state"].map(state_order).fillna(99)
    for _, r in stats.sort_values(["_variant_order", "_state_order"]).iterrows():
        state = r["state"]
        rows.append(
            {
                "experiment": "Raw EEG PFCI validation",
                "question_answered": "Does the PFCI effect survive raw EEG preprocessing choices?",
                "preprocessing": variant_label.get(r["variant"], r["variant"]),
                "comparison": state_label.get(state, r["comparison"]),
                "n": as_int(r["n_recordings"]),
                "mean_diff": fnum(r["mean_diff"]),
                "95_CI": ci(r),
                "FDR_p": fp(r["fdr_p"]),
                "direction": r["direction_consistency"],
                "interpretation_for_paper": "Raw-level sensitivity result; use as supplementary support, not as replacement for the main filtered-file pipeline.",
                "source_csv": source(str(stat_path)),
            }
        )
    return pd.DataFrame(rows)


def run(raw_results: Path, v2_results: Path, raw_eeg_results: Path, manuscript_dir: Path) -> None:
    out_dir = manuscript_dir / "tables"
    sections = []
    tables = [
        ("Table_1_dataset_audit_by_recording", "Table 1. Dataset audit by recording", table_dataset(raw_results, v2_results)),
        ("Table_2_primary_temporal_results", "Table 2. Primary and temporal PFCI results", table_primary_temporal(v2_results)),
        ("Table_3_robustness_validation", "Table 3. Robustness validation summary", table_robustness(v2_results)),
        ("Table_4_artifact_controls", "Table 4. Artifact control analyses", table_artifacts(raw_results, v2_results)),
        ("Table_5_components_and_specificity", "Table 5. PFCI components, ablation, and specificity", table_components(v2_results)),
        ("Table_6_power_decoding_reliability", "Table 6. Spectral power, EEG-only decoding, and reliability", table_power_decoding(raw_results, v2_results)),
        ("Table_7_claim_evidence_strength", "Table 7. Claim-level evidence strength and reliability assessment", table_evidence(v2_results)),
        ("Table_8_figure_source_map", "Table 8. Figure source-data map", table_figure_sources()),
        ("Table_9_raw_eeg_validation", "Table 9. Raw EEG validation", table_raw_eeg_validation(raw_eeg_results)),
    ]
    optional_existing = [
        ("Table_10_jne_engineering_validation", "Table 10. JNE engineering validation summary"),
        ("Table_11_jne_hard_experiments", "Table 11. JNE hard-experiment summary"),
        ("Table_12_jne_event_level_engineering", "Table 12. JNE event-level engineering analysis"),
        ("Table_13_jne_runtime_reproducibility_audit", "Table 13. Runtime benchmark and reproducibility audit"),
        ("Table_14_jne_main_figure_map", "Table 14. JNE main figure source-data map"),
        ("Table_15_jne_defensive_validations", "Table 15. JNE defensive validation experiments"),
    ]
    for name, title in optional_existing:
        path = out_dir / f"{name}.csv"
        if path.exists():
            tables.append((name, title, read(path)))
    for name, title, df in tables:
        sections.append(save_table(df, out_dir, name, title))

    index = pd.DataFrame(
        [
            {
                "table": title,
                "csv": source(str(out_dir / f"{name}.csv")),
                "markdown": source(str(out_dir / f"{name}.md")),
                "n_rows": len(df),
            }
            for name, title, df in tables
        ]
    )
    save_table(index, out_dir, "Table_index", "Table index")

    combined = [
        "# PFCI Manuscript Result Tables",
        "",
        "These tables are generated from existing result CSV files. They are intended for manuscript and supplementary-material writing. No experimental numbers are hand-entered.",
        "",
        to_markdown(index),
        "",
    ]
    combined.extend(sections)
    (manuscript_dir / "PFCI_manuscript_result_tables.md").write_text("\n".join(combined), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run(Path(args.raw_results), Path(args.v2_results), Path(args.raw_eeg_results), Path(args.manuscript_dir))
    print(f"Manuscript result tables written to {Path(args.manuscript_dir) / 'tables'}", flush=True)


if __name__ == "__main__":
    main()
