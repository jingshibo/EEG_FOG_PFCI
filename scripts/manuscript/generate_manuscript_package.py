#!/usr/bin/env python3
"""Generate manuscript-facing text assets from PFCI result CSV files.

The script does not compute new statistics. It reads already generated,
raw-derived CSV outputs and creates manuscript drafts, figure legends, and an
evidence matrix so the paper narrative stays traceable to source data.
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
    parser.add_argument("--output", default="manuscript")
    return parser.parse_args()


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def fmt(x: object, digits: int = 2) -> str:
    try:
        val = float(x)
    except Exception:
        return "NA"
    if not np.isfinite(val):
        return "NA"
    return f"{val:.{digits}f}"


def ptxt(p: object) -> str:
    try:
        val = float(p)
    except Exception:
        return "NA"
    if not np.isfinite(val):
        return "NA"
    if val < 0.001:
        return "<0.001"
    return f"{val:.3f}"


def ci(row: pd.Series) -> str:
    return f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]"


def row_by(df: pd.DataFrame, col: str, value: str) -> pd.Series:
    hit = df[df[col].astype(str) == value]
    if hit.empty:
        raise KeyError(f"{value} not found in {col}")
    return hit.iloc[0]


def dataset_summary(raw: Path) -> dict:
    audit = read(raw / "audit" / "recording_audit.csv")
    return {
        "participants": int(audit["subject_id"].nunique()),
        "recordings": int(audit["recording_id"].nunique()),
        "tasks": int(audit["n_tasks"].sum()),
        "events": int(audit["n_fog_events"].sum()),
        "fog_min": float(audit["fog_duration_sec"].sum() / 60.0),
    }


def make_key_results(raw: Path, v2: Path, out: Path) -> pd.DataFrame:
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    state = read(v2 / "statistics" / "pfci_v2_state_specificity_stats.csv")
    channel = read(v2 / "statistics" / "pfci_v2_channel_pair_stats.csv").iloc[0]
    sampling = read(v2 / "statistics" / "pfci_v2_sampling_stats.csv")
    artifact = read(v2 / "statistics" / "pfci_v2_artifact_stats.csv")
    matched_artifact = read(v2 / "statistics" / "pfci_v2_artifact_matching_stats.csv").iloc[0]
    pseudo = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv").iloc[0]
    strict = read(v2 / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    subject = read(v2 / "statistics" / "pfci_v2_subject_level_stats.csv").iloc[0]
    mixed = read(v2 / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    metrics = read(v2 / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv")
    reliability = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    power = read(raw / "statistics" / "spectral_power_primary_stats.csv")
    decoding = read(raw / "statistics" / "classification_fixed_score_permutation.csv")

    rows = [
        {
            "result": "Primary ROI-average PFCI v2",
            "comparison": "PreLate vs NW",
            "n": primary["n"],
            "effect": primary["mean_diff"],
            "ci_low": primary["ci_low"],
            "ci_high": primary["ci_high"],
            "p_value": primary["fdr_p"],
            "direction": primary["direction_consistency"],
            "source_csv": "results_pfci_v2/statistics/pfci_v2_primary_stats.csv",
        },
        {
            "result": "PreControl onset-contamination control",
            "comparison": "-2 to -0.5 s vs NW",
            "n": row_by(state, "state", "PreControl")["n"],
            "effect": row_by(state, "state", "PreControl")["mean_diff"],
            "ci_low": row_by(state, "state", "PreControl")["ci_low"],
            "ci_high": row_by(state, "state", "PreControl")["ci_high"],
            "p_value": row_by(state, "state", "PreControl")["fdr_p"],
            "direction": row_by(state, "state", "PreControl")["direction_consistency"],
            "source_csv": "results_pfci_v2/statistics/pfci_v2_state_specificity_stats.csv",
        },
        {
            "result": "Channel-pair validation",
            "comparison": "PreLate vs NW",
            "n": channel["n"],
            "effect": channel["mean_diff"],
            "ci_low": channel["ci_low"],
            "ci_high": channel["ci_high"],
            "p_value": channel["fdr_p"],
            "direction": channel["direction_consistency"],
            "source_csv": "results_pfci_v2/statistics/pfci_v2_channel_pair_stats.csv",
        },
        {
            "result": "Matched pseudo-onset permutation",
            "comparison": "Observed PreLate effect vs matched pseudo null",
            "n": pseudo["n_recordings_observed"],
            "effect": pseudo["observed_mean_diff"],
            "ci_low": pseudo["pseudo_null_ci_low"],
            "ci_high": pseudo["pseudo_null_ci_high"],
            "p_value": pseudo["permutation_p"],
            "direction": "NA",
            "interval_type": "pseudo_null_95_interval",
            "source_csv": "results_pfci_v2/statistics/pfci_v2_matched_pseudo_permutation.csv",
        },
        {
            "result": "Strict event sensitivity",
            "comparison": "pre>=15s, FoG>=2s",
            "n": row_by(strict, "label", "pre>=15s, FoG>=2s")["n"],
            "effect": row_by(strict, "label", "pre>=15s, FoG>=2s")["mean_diff"],
            "ci_low": row_by(strict, "label", "pre>=15s, FoG>=2s")["ci_low"],
            "ci_high": row_by(strict, "label", "pre>=15s, FoG>=2s")["ci_high"],
            "p_value": row_by(strict, "label", "pre>=15s, FoG>=2s")["fdr_p"],
            "direction": row_by(strict, "label", "pre>=15s, FoG>=2s")["direction_consistency"],
            "source_csv": "results_pfci_v2/statistics/pfci_v2_strict_event_sensitivity_stats.csv",
        },
        {
            "result": "Subject-level independence",
            "comparison": "PreLate vs NW",
            "n": subject["n"],
            "effect": subject["mean_diff"],
            "ci_low": subject["ci_low"],
            "ci_high": subject["ci_high"],
            "p_value": subject["fdr_p"],
            "direction": subject["direction_consistency"],
            "source_csv": "results_pfci_v2/statistics/pfci_v2_subject_level_stats.csv",
        },
        {
            "result": "Artifact-matched epochs",
            "comparison": "PreLate vs NW",
            "n": matched_artifact["n"],
            "effect": matched_artifact["mean_diff"],
            "ci_low": matched_artifact["ci_low"],
            "ci_high": matched_artifact["ci_high"],
            "p_value": matched_artifact["fdr_p"],
            "direction": matched_artifact["direction_consistency"],
            "source_csv": "results_pfci_v2/statistics/pfci_v2_artifact_matching_stats.csv",
        },
        {
            "result": "Split-half reliability",
            "comparison": "odd/even recording effects",
            "n": reliability["n_recordings"],
            "effect": reliability["spearman_brown_pearson"],
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": reliability["pearson_p"],
            "direction": f"{int(reliability['same_positive_direction'])}/{int(reliability['n_recordings'])}",
            "source_csv": "results_pfci_v2/statistics/pfci_v2_reliability_extended_stats.csv",
        },
        {
            "result": "EEG-only power decoding",
            "comparison": "FoG vs NW",
            "n": row_by(decoding, "task", "FoG_vs_NW")["n_epochs"],
            "effect": row_by(decoding, "task", "FoG_vs_NW")["balanced_accuracy"],
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": row_by(decoding, "task", "FoG_vs_NW")["p_balanced_accuracy"],
            "direction": "modest",
            "source_csv": "results_pfci/statistics/classification_fixed_score_permutation.csv",
        },
    ]

    for _, row in sampling.iterrows():
        rows.append(
            {
                "result": f"Sampling sensitivity: {row['label']}",
                "comparison": "PreLate vs NW",
                "n": row["n"],
                "effect": row["mean_diff"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "p_value": row["fdr_p"],
                "direction": row["direction_consistency"],
                "source_csv": "results_pfci_v2/statistics/pfci_v2_sampling_stats.csv",
            }
        )

    for _, row in artifact.iterrows():
        rows.append(
            {
                "result": f"Artifact control: {row['label']}",
                "comparison": "PreLate vs NW",
                "n": row["n"],
                "effect": row["mean_diff"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "p_value": row["fdr_p"],
                "direction": row["direction_consistency"],
                "source_csv": "results_pfci_v2/statistics/pfci_v2_artifact_stats.csv",
            }
        )

    for _, row in mixed.iterrows():
        rows.append(
            {
                "result": row["model"],
                "comparison": "state effect controlling EMG/ACC",
                "n": row["n_epochs"],
                "effect": row["state_estimate"],
                "ci_low": row["state_estimate"] - 1.96 * row["state_se"],
                "ci_high": row["state_estimate"] + 1.96 * row["state_se"],
                "p_value": row["state_p"],
                "direction": "positive",
                "source_csv": "results_pfci_v2/statistics/pfci_v2_mixed_models_with_artifacts.csv",
            }
        )

    for _, row in metrics.iterrows():
        rows.append(
            {
                "result": f"Connectivity metric: {row['label']}",
                "comparison": "PreLate vs NW",
                "n": row["n"],
                "effect": row["mean_diff"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "p_value": row["fdr_p"],
                "direction": row["direction_consistency"],
                "source_csv": "results_pfci_v2/statistics/pfci_v2_connectivity_metric_sensitivity_stats.csv",
            }
        )

    strongest_power = power.sort_values("fdr_p").iloc[0]
    rows.append(
        {
            "result": f"Strongest single power marker: {strongest_power['label']}",
            "comparison": "PreLate vs NW",
            "n": strongest_power["n"],
            "effect": strongest_power["mean_diff"],
            "ci_low": strongest_power["ci_low"],
            "ci_high": strongest_power["ci_high"],
            "p_value": strongest_power["fdr_p"],
            "direction": strongest_power["direction_consistency"],
            "source_csv": "results_pfci/statistics/spectral_power_primary_stats.csv",
        }
    )

    key = pd.DataFrame(rows)
    if "interval_type" not in key.columns:
        key["interval_type"] = "effect_95_ci"
    key["interval_type"] = key["interval_type"].fillna("effect_95_ci")
    key.to_csv(out / "key_results_table.csv", index=False)
    return key


def make_claim_matrix(out: Path) -> pd.DataFrame:
    rows = [
        {
            "claim": "PFCI is a candidate EEG connectivity-based physiological measurement of the late pre-FoG brain state.",
            "support": "Primary ROI-average PFCI v2, subject-level analysis, channel-pair validation, strict event sensitivity.",
            "strength": "Strong within this public dataset; not yet clinically validated.",
            "recommended_location": "Abstract conclusion and Discussion opening.",
        },
        {
            "claim": "PFCI increases in the planned late pre-FoG window.",
            "support": "PreLate vs NW and PreControl vs NW statistics.",
            "strength": "Strong.",
            "recommended_location": "Results primary analysis.",
        },
        {
            "claim": "The effect is robust to artifact-related controls.",
            "support": "EMG/ACC exclusion, artifact matching, ECG control, artifact-adjusted mixed models.",
            "strength": "Strong but not proof of zero artifact influence.",
            "recommended_location": "Robustness Results and Discussion.",
        },
        {
            "claim": "PFCI is more robust than individual spectral power markers.",
            "support": "PFCI has stronger and more consistent support than the prespecified power markers.",
            "strength": "Moderate; avoid claiming unique superiority in all possible features.",
            "recommended_location": "Discriminant validity Results.",
        },
        {
            "claim": "EEG-only power decoding is statistically supported but modest.",
            "support": "FoG vs NW power decoding is modest; PreLate vs NW is near chance.",
            "strength": "Cautious supplementary finding.",
            "recommended_location": "Supplemental classification analysis.",
        },
        {
            "claim": "PFCI is temporally specific to the final two seconds before FoG.",
            "support": "Not fully supported; pseudo/sliding analyses show broader event-proximal elevation.",
            "strength": "Do not claim.",
            "recommended_location": "Limitations.",
        },
        {
            "claim": "PFCI can clinically predict FoG.",
            "support": "Not tested in real-time or independent validation.",
            "strength": "Do not claim.",
            "recommended_location": "Nowhere.",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(out / "claims_evidence_matrix.csv", index=False)
    return df


def markdown_table(df: pd.DataFrame, cols: list[str]) -> str:
    sub = df[cols].copy()
    lines = ["|" + "|".join(cols) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in sub.iterrows():
        lines.append("|" + "|".join(str(row[c]).replace("|", "/") for c in cols) + "|")
    return "\n".join(lines)


def write_manuscript(raw: Path, v2: Path, out: Path, key: pd.DataFrame) -> None:
    summary = dataset_summary(raw)
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    state = read(v2 / "statistics" / "pfci_v2_state_specificity_stats.csv")
    pseudo = read(v2 / "statistics" / "pfci_v2_matched_pseudo_permutation.csv").iloc[0]
    strict = read(v2 / "statistics" / "pfci_v2_strict_event_sensitivity_stats.csv")
    channel = read(v2 / "statistics" / "pfci_v2_channel_pair_stats.csv").iloc[0]
    subject = read(v2 / "statistics" / "pfci_v2_subject_level_stats.csv").iloc[0]
    artifact = read(v2 / "statistics" / "pfci_v2_artifact_matching_stats.csv").iloc[0]
    mixed = read(v2 / "statistics" / "pfci_v2_mixed_models_with_artifacts.csv")
    metrics = read(v2 / "statistics" / "pfci_v2_connectivity_metric_sensitivity_stats.csv")
    reliability = read(v2 / "statistics" / "pfci_v2_reliability_extended_stats.csv").iloc[0]
    power = read(raw / "statistics" / "spectral_power_primary_stats.csv")
    decoding = read(raw / "statistics" / "classification_fixed_score_permutation.csv")

    precontrol = row_by(state, "state", "PreControl")
    preearly = row_by(state, "state", "PreEarly")
    strict15 = row_by(strict, "label", "pre>=15s, FoG>=2s")
    fog_decode = row_by(decoding, "task", "FoG_vs_NW")
    pre_decode = row_by(decoding, "task", "PreLate_vs_NW")
    strongest_power = power.sort_values("fdr_p").iloc[0]
    mixed_primary = mixed.iloc[0]
    pli = row_by(metrics, "label", "PLI")
    imcoh = row_by(metrics, "label", "imaginary_coherence")

    draft = f"""# Pre-FoG Connectivity Index as an EEG Connectivity-Based Measurement of FoG-Associated Brain State in Parkinson's Disease

## Working Title

Pre-FoG Connectivity Index: an EEG connectivity-based physiological measurement of the late pre-freezing brain state in Parkinson's disease

## Target Journal

Physiological Measurement

## Draft Abstract

**Objective.** Freezing of gait (FoG) in Parkinson's disease is associated with transient changes in brain state, but EEG markers suitable for physiological measurement remain underdeveloped. We evaluated a predefined Pre-FoG Connectivity Index (PFCI), based on alpha and low-beta EEG connectivity, using a public multimodal FoG dataset.

**Approach.** Starting from filtered task files, the pipeline extracted FoG events, segmented event-aligned epochs, computed alpha and low-beta weighted phase-lag index (wPLI) connectivity, standardized five predefined connectivity components within recording using normal-walking epochs, and tested the resulting PFCI v2 score. The analysis included {summary['participants']} participants, {summary['recordings']} recordings, {summary['tasks']} walking tasks, {summary['events']} FoG events, and {fmt(summary['fog_min'], 1)} min of FoG-labeled data.

**Main results.** PFCI v2 increased in the planned late pre-FoG window relative to normal walking (mean difference {fmt(primary['mean_diff'])}, 95% CI {ci(primary)}, FDR p={ptxt(primary['fdr_p'])}, direction {primary['direction_consistency']}). The effect remained present in the onset-contamination control window from -2 to -0.5 s (mean difference {fmt(precontrol['mean_diff'])}, 95% CI {ci(precontrol)}, FDR p={ptxt(precontrol['fdr_p'])}) and was weaker in the early pre-FoG window from -5 to -2 s (mean difference {fmt(preearly['mean_diff'])}, FDR p={ptxt(preearly['fdr_p'])}). Channel-pair validation, strict event eligibility, subject-level analysis, artifact matching, artifact-adjusted mixed models, and alternative connectivity metrics supported the main effect.

**Significance.** PFCI is a candidate EEG connectivity-based physiological measurement of a FoG-associated pre/event-proximal brain state. Further validation in independent datasets and real-time settings is required before clinical deployment.

## Results Draft

### Dataset audit and event extraction

The reproducible pipeline identified {summary['tasks']} filtered walking task files from {summary['participants']} participants and {summary['recordings']} recordings. Subject 008 was treated as two recordings because the dataset contains two OFF sessions. Across recordings, the pipeline extracted {summary['events']} FoG events and {fmt(summary['fog_min'], 1)} min of FoG-labeled data. All event and epoch definitions were generated from the final FoG label column in the filtered task files.

### PFCI construction

PFCI v2 was defined a priori from five alpha/low-beta wPLI components: low-beta global connectivity, low-beta frontal-fronto-central connectivity, low-beta fronto-central-motor connectivity, alpha frontal-fronto-central connectivity, and alpha parieto-occipital connectivity. Each component was standardized within recording relative to normal-walking epochs using a robust median/MAD baseline and clipped z scores. PFCI v2 was the mean of the five standardized components.

### Primary PFCI effect

In the planned primary comparison, PFCI v2 was higher during the late pre-FoG window (-2 to 0 s) than during normal walking (mean difference {fmt(primary['mean_diff'])}, 95% CI {ci(primary)}, Wilcoxon p={ptxt(primary['wilcoxon_p'])}, FDR p={ptxt(primary['fdr_p'])}, direction {primary['direction_consistency']}). A subject-level analysis that merged the two 008 recordings also supported the effect (mean difference {fmt(subject['mean_diff'])}, 95% CI {ci(subject)}, FDR p={ptxt(subject['fdr_p'])}, direction {subject['direction_consistency']}).

### Temporal profile and pseudo-onset controls

The late pre-FoG effect remained present when the window ended 0.5 s before the annotated onset (mean difference {fmt(precontrol['mean_diff'])}, 95% CI {ci(precontrol)}, FDR p={ptxt(precontrol['fdr_p'])}). By contrast, the early pre-FoG window from -5 to -2 s showed weaker and non-significant evidence (mean difference {fmt(preearly['mean_diff'])}, 95% CI {ci(preearly)}, FDR p={ptxt(preearly['fdr_p'])}). In the artifact-matched pseudo-onset permutation analysis, the observed late pre-FoG mean difference ({fmt(pseudo['observed_mean_diff'])}) exceeded the pseudo-onset null distribution (null mean {fmt(pseudo['pseudo_null_mean'])}, 95% null interval [{fmt(pseudo['pseudo_null_ci_low'])}, {fmt(pseudo['pseudo_null_ci_high'])}], permutation p={ptxt(pseudo['permutation_p'])}). Under the strictest event eligibility analysis, requiring at least 15 s of clean pre-event data and FoG duration of at least 2 s, the effect remained positive (mean difference {fmt(strict15['mean_diff'])}, 95% CI {ci(strict15)}, FDR p={ptxt(strict15['fdr_p'])}).

### Connectivity validation and artifact controls

The channel-pair validation, which computed connectivity across all channel pairs before averaging within ROI pairs, supported the ROI-average result (mean difference {fmt(channel['mean_diff'])}, 95% CI {ci(channel)}, FDR p={ptxt(channel['fdr_p'])}, direction {channel['direction_consistency']}). The effect also remained after artifact matching on EMG and accelerometry/gyroscope RMS (mean difference {fmt(artifact['mean_diff'])}, 95% CI {ci(artifact)}, FDR p={ptxt(artifact['fdr_p'])}). In a mixed-effects model including log(EMG) and log(ACC/Gyro) covariates, the late pre-FoG state effect remained positive (estimate {fmt(mixed_primary['state_estimate'])}, 95% Wald interval [{fmt(mixed_primary['state_estimate'] - 1.96 * mixed_primary['state_se'])}, {fmt(mixed_primary['state_estimate'] + 1.96 * mixed_primary['state_se'])}], p={ptxt(mixed_primary['state_p'])}).

### Method sensitivity and measurement reliability

The connectivity effect was not limited to the primary wPLI implementation. PLI produced a positive late pre-FoG difference (mean difference {fmt(pli['mean_diff'])}, FDR p={ptxt(pli['fdr_p'])}), and imaginary coherence also remained positive (mean difference {fmt(imcoh['mean_diff'])}, FDR p={ptxt(imcoh['fdr_p'])}). Split-half recording-level effects showed moderate reliability (Pearson r={fmt(reliability['pearson_r'])}, p={ptxt(reliability['pearson_p'])}; Spearman-Brown corrected reliability={fmt(reliability['spearman_brown_pearson'])}; ICC consistency={fmt(reliability['icc_consistency_2_half'])}).

### Comparison with spectral power and EEG-only decoding

Single spectral power markers showed weaker and less consistent evidence than PFCI. The strongest prespecified power marker was {strongest_power['label']} (mean difference {fmt(strongest_power['mean_diff'])}, 95% CI [{fmt(strongest_power['ci_low'])}, {fmt(strongest_power['ci_high'])}], FDR p={ptxt(strongest_power['fdr_p'])}, direction {strongest_power['direction_consistency']}). EEG-only power decoding was modest: PreLate vs NW decoding was near chance (balanced accuracy {fmt(pre_decode['balanced_accuracy'])}, AUROC {fmt(pre_decode['auroc'])}), whereas FoG vs NW decoding was statistically supported but still limited in magnitude (balanced accuracy {fmt(fog_decode['balanced_accuracy'])}, AUROC {fmt(fog_decode['auroc'])}, permutation p={ptxt(fog_decode['p_balanced_accuracy'])}).

## Discussion Positioning

The present findings support PFCI as a candidate physiological measurement of a FoG-associated pre/event-proximal EEG connectivity state rather than as a clinical prediction algorithm. The evidence is strongest for planned late pre-FoG windows and is supported by channel-pair validation, artifact controls, subject-level analyses, and alternative connectivity metrics. However, the sliding-window and pseudo-onset analyses indicate that the effect should not be framed as perfectly confined to the final two seconds before FoG. Independent validation and real-time testing are needed before clinical use.

## Recommended Claim Language

Use:

- PFCI is a candidate EEG connectivity-based physiological measurement of a FoG-associated late pre-freezing brain state.
- PFCI increased in the planned late pre-FoG window and remained robust across validation analyses.
- EEG-only power decoding showed statistically supported but modest performance for FoG vs NW and near-chance performance for PreLate vs NW.

Avoid:

- PFCI clinically predicts FoG.
- EEG accurately predicts FoG.
- PFCI is a deployable biomarker.
- The effect is perfectly specific to the final two seconds before onset.
"""
    draft = draft.replace("p=<", "p<")
    (out / "PFCI_manuscript_draft.md").write_text(draft, encoding="utf-8")


def write_figure_legends(raw: Path, v2: Path, out: Path) -> None:
    legends = """# Draft Figure Legends

## Figure 1. PFCI v2 definition and primary measurement result.

Dataset summary, predefined alpha/low-beta wPLI components, robust within-recording normal-walking standardization, and recording-level late pre-FoG PFCI differences. All numerical values are generated from audit and primary statistics CSV files.

## Figure 2. Temporal profile of PFCI v2.

PFCI v2 differences for event-aligned windows relative to normal walking. The planned -2 to 0 s window and the -2 to -0.5 s onset-contamination control remain elevated, whereas early pre-FoG, FoG, and post-FoG windows show weaker support.

## Figure 3. Robustness validation.

Validation matrix summarizing primary effect, onset-contamination control, channel-pair validation, sampling sensitivity, artifact controls, leave-one-recording-out diagnostics, and channel-pair recording-level effects.

## Figure 4. PFCI versus spectral power and EEG-only decoding.

Comparison between connectivity-based PFCI and prespecified spectral power markers, plus supplemental EEG-only power decoding. The decoding results should be interpreted as modest and not as clinical prediction.

## Figure S5. Pseudo-onset and sliding-window analyses.

Single pseudo-onset control and sliding event-aligned trajectory. This figure is useful for transparent discussion of temporal breadth and should be paired with the stronger matched pseudo-onset permutation in Figure S8.

## Figure S6. Component ablation and band/network controls.

Component ablation and negative-control connectivity families. These analyses show that the composite is not dependent on one arbitrary component, while also clarifying that some broader connectivity changes exist.

## Figure S7. Artifact controls and channel jackknife.

Artifact-matched PFCI controls, ECG controls, and leave-one-channel-out sensitivity. The main effect remains positive after dropping each EEG channel.

## Figure S8. Matched pseudo-onset permutation and strict event eligibility.

Artifact-matched pseudo-onset null distribution compared with the observed late pre-FoG effect, plus strict event eligibility analyses requiring longer clean pre-event intervals and minimum FoG duration.

## Figure S9. Baseline and subject sensitivity.

NW baseline margin/scope/scaler sensitivity and leave-one-subject-out diagnostics. The 20 s task-level baseline should be interpreted cautiously because it reduces available recordings.

## Figure S10. Artifact-adjusted models, alternative connectivity metrics, and reliability.

Artifact-adjusted state effect estimates, PLI and imaginary-coherence sensitivity, and split-half reliability statistics.

## Figure S11. ROI-pair wPLI maps.

Descriptive ROI-pair maps for alpha and low-beta PreLate-NW wPLI differences. These maps are descriptive and should not be used for post hoc selection of the primary PFCI components.
"""
    (out / "figure_legends_draft.md").write_text(legends, encoding="utf-8")


def write_submission_plan(out: Path, key: pd.DataFrame, claims: pd.DataFrame) -> None:
    table = key.copy()
    table["effect"] = table["effect"].apply(lambda x: fmt(x))
    table["p_value"] = table["p_value"].apply(ptxt)
    table["ci"] = table.apply(
        lambda r: "NA"
        if pd.isna(r["ci_low"])
        else (
            f"null [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
            if r.get("interval_type", "effect_95_ci") == "pseudo_null_95_interval"
            else f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
        ),
        axis=1,
    )
    text = f"""# Manuscript Submission Plan

## Recommended Main-Figure Story

1. **Figure 1:** Dataset, PFCI definition, and primary recording-level effect.
2. **Figure 2:** Temporal profile, emphasizing planned late pre-FoG and -2 to -0.5 s control.
3. **Figure 3:** Robustness matrix: channel-pair, sampling, artifact controls, leave-one-recording diagnostics.
4. **Figure 4:** Discriminant validity: PFCI versus spectral power and modest EEG-only power decoding.

## Highest-Value Supplementary Figures

- **Figure S8** should be prioritized because it resolves the pseudo-onset concern with a matched permutation null.
- **Figure S9** should be included to address subject independence and baseline sensitivity.
- **Figure S10** supports artifact-adjusted modeling, method sensitivity, and measurement reliability.
- **Figure S11** is useful as a descriptive connectivity map, but should not be overinterpreted.

## Results to Mention in the Abstract

{markdown_table(table.head(9), ["result", "comparison", "n", "effect", "ci", "p_value", "direction"])}

## Claims and Evidence Guardrails

{markdown_table(claims, ["claim", "strength", "recommended_location"])}

## Writing Decision

The safest article framing is not a classifier paper and not a clinical biomarker paper. The strongest framing is:

> PFCI is a reproducible EEG connectivity-based physiological measurement candidate for a FoG-associated pre/event-proximal brain state, with strongest planned evidence in the late pre-FoG window.
"""
    (out / "submission_plan.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = Path(args.raw_results)
    v2 = Path(args.v2_results)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    key = make_key_results(raw, v2, out)
    claims = make_claim_matrix(out)
    write_manuscript(raw, v2, out, key)
    write_figure_legends(raw, v2, out)
    write_submission_plan(out, key, claims)
    print(f"manuscript package generated: {out}", flush=True)


if __name__ == "__main__":
    main()
