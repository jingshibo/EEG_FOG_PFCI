# PFCI Reproducibility Package

This workspace contains an end-to-end reproduction pipeline for the PFCI
analysis from the public filtered FoG EEG dataset.

Pipeline:

```text
filtered task files -> audit -> FoG events -> epochs -> EEG wPLI/power features
-> PFCI -> statistics/permutation tests -> source-data CSVs -> figures
```

No manuscript result is hand-entered into a figure. Figures are generated from
CSV outputs under `results_pfci/`.

## Data

The expected layout is:

```text
data/filtered/001/task_1.txt
data/filtered/008/OFF_1/task_1.txt
data/filtered/008/OFF_2/task_1.txt
...
```

The code recursively finds all `task_*.txt` files and handles both observed
60-column and 61-column formats. In the 61-column format, EEG columns are
Python indices 2-26 and the FoG label is the final column.

## One-command run

```bash
bash scripts/run_all_reproducible.sh "data/filtered" results_pfci 1000
```

If Python is not on `PATH`, set `PFCI_PYTHON`:

```bash
PFCI_PYTHON=/path/to/python bash scripts/run_all_reproducible.sh "data/filtered" results_pfci 1000
```

On Windows/PowerShell, the equivalent local helper is:

```powershell
.\scripts\run_all_reproducible.ps1 "data\filtered" results_pfci 1000
```

Required Python packages:

```text
numpy pandas scipy scikit-learn statsmodels matplotlib
```

## Outputs

```text
results_pfci/
  audit/
  events/
  epochs/
  features/
  statistics/
  source_data/
  figures/main/
  figures/supplementary/
  logs/
```

Primary files include:

```text
audit/task_audit.csv
audit/recording_audit.csv
events/fog_events_from_raw.csv
epochs/epoch_index_from_raw.csv
features/pfci_epoch_main_roi_average_cap10.csv
features/pfci_epoch_channel_pair_cap10.csv
statistics/pfci_main_and_channel_pair_stats.csv
statistics/pfci_window_sensitivity_stats.csv
statistics/pfci_sampling_sensitivity_stats.csv
statistics/pfci_artifact_exclusion_stats.csv
statistics/spectral_power_primary_stats.csv
statistics/classification_fixed_score_permutation.csv
```

Every main and supplementary figure is saved as PNG, PDF, and SVG, and each has
a corresponding `source_data/Figure*_source_data.csv` file.

`scripts/figures/make_final_figures.py` first rebuilds the full figure/source-data
tables and then applies `scripts/figures/make_manuscript_figures.py`, a presentation
layer that redraws Figures 2-5 from the same CSVs for cleaner manuscript
communication. It does not change experimental values or statistics.

## Analysis notes

- PFCI uses alpha 8-12 Hz and low-beta 13-30 Hz wPLI.
- Capped epoch analyses use deterministic centered sampling within each
  recording/state after sorting by task and start sample. This avoids dependence
  on Python hash seeds or favorable random draws.
- EEG-only power decoding uses all available epochs for the two supplemental
  LOSO tasks and reports fixed-score permutation p values.

## PFCI v2 measurement-validation layer

For a manuscript framed as a physiological measurement paper, use:

```bash
bash scripts/run_all_reproducible_v2.sh "data/filtered" results_pfci results_pfci_v2 1000
```

or on Windows/PowerShell:

```powershell
.\scripts\run_all_reproducible_v2.ps1 "data\filtered" results_pfci results_pfci_v2 1000
```

This reruns the raw feature pipeline, channel-pair validation, and then creates
`results_pfci_v2/`. It also runs the reviewer-facing validation experiments in
`scripts/validation/run_pfci_additional_validations.py`: pseudo-onset controls, sliding
event-aligned trajectories, mixed-effects corroboration, component ablation,
band/network specificity controls, low-beta boundary sensitivity, artifact
matching, ECG/IO controls, channel jackknife, recording influence diagnostics,
and split-half reliability. The v2 command then runs
`scripts/validation/run_pfci_second_wave_validations.py`, which adds artifact-matched
pseudo-onset permutation tests, strict event eligibility sensitivity, NW
baseline sensitivity, subject-level/leave-one-subject-out analyses,
artifact-adjusted mixed models, PLI/imaginary-coherence sensitivity, ROI-pair
wPLI maps, and extended split-half reliability. Finally,
`scripts/manuscript/generate_manuscript_package.py` reads the generated CSV files and
creates a manuscript-facing writing package under `manuscript/`.

PFCI v2 uses a robust within-recording NW baseline:

```text
z = clip((epoch_value - median_NW) / (1.4826 * MAD_NW), -5, 5)
PFCI v2 = mean(z1, z2, z3, z4, z5)
```

The robust scoring rule reduces sensitivity to small NW variance while keeping
the same five predefined alpha/low-beta wPLI components.

Additional validation outputs include:

```text
results_pfci_v2/statistics/pfci_v2_pseudo_onset_negative_control.csv
results_pfci_v2/statistics/pfci_v2_sliding_window_stats.csv
results_pfci_v2/statistics/pfci_v2_mixed_effects_stats.csv
results_pfci_v2/statistics/pfci_v2_component_ablation_stats.csv
results_pfci_v2/statistics/pfci_v2_band_network_specificity_stats.csv
results_pfci_v2/statistics/pfci_v2_low_beta_sensitivity_stats.csv
results_pfci_v2/statistics/pfci_v2_artifact_matching_stats.csv
results_pfci_v2/statistics/pfci_v2_ecg_io_control_stats.csv
results_pfci_v2/statistics/pfci_v2_channel_jackknife_stats.csv
results_pfci_v2/statistics/pfci_v2_recording_influence_diagnostics.csv
results_pfci_v2/statistics/pfci_v2_reliability_stats.csv
results_pfci_v2/figures/supplementary/FigureV2_S5_*
results_pfci_v2/figures/supplementary/FigureV2_S6_*
results_pfci_v2/figures/supplementary/FigureV2_S7_*
results_pfci_v2/statistics/pfci_v2_matched_pseudo_permutation.csv
results_pfci_v2/statistics/pfci_v2_strict_event_sensitivity_stats.csv
results_pfci_v2/statistics/pfci_v2_nw_baseline_sensitivity_stats.csv
results_pfci_v2/statistics/pfci_v2_subject_level_stats.csv
results_pfci_v2/statistics/pfci_v2_mixed_models_with_artifacts.csv
results_pfci_v2/statistics/pfci_v2_connectivity_metric_sensitivity_stats.csv
results_pfci_v2/statistics/pfci_v2_roi_pair_wpli_map_stats.csv
results_pfci_v2/statistics/pfci_v2_reliability_extended_stats.csv
results_pfci_v2/figures/supplementary/FigureV2_S8_*
results_pfci_v2/figures/supplementary/FigureV2_S9_*
results_pfci_v2/figures/supplementary/FigureV2_S10_*
results_pfci_v2/figures/supplementary/FigureV2_S11_*
manuscript/PFCI_manuscript_draft.md
manuscript/figure_legends_draft.md
manuscript/submission_plan.md
manuscript/key_results_table.csv
manuscript/claims_evidence_matrix.csv
```

## Raw EEG validation layer

When the raw BrainVision dataset zip is available, run:

```bash
PYTHON_BIN=/path/to/python bash scripts/run_raw_validation.sh "C:/Users/yongk/Desktop/t8j8v4hnm4-1.zip" "data/filtered" results_pfci results_pfci_raw 5000
```

or on Windows/PowerShell:

```powershell
.\scripts\run_raw_validation.ps1 -RawZip "C:\Users\yongk\Desktop\t8j8v4hnm4-1.zip" -FilteredDir "data\filtered" -FilteredResults results_pfci -RawResults results_pfci_raw -Bootstrap 5000
```

The raw validation does not replace the main filtered-file pipeline. It maps the
public filtered-task labels back to the 1000 Hz raw BrainVision EEG using the
absolute clock column in each task file, then recomputes ROI-average alpha/
low-beta wPLI under raw EEG as stored, TP9/TP10 mastoid re-referencing, and
IO+EMG nuisance residualization.

Primary raw-validation outputs include:

```text
results_pfci_raw/audit/raw_recording_audit.csv
results_pfci_raw/audit/raw_sensor_csv_audit.csv
results_pfci_raw/audit/raw_filtered_alignment_audit.csv
results_pfci_raw/features/raw_epoch_alignment_index.csv
results_pfci_raw/features/pfci_raw_epoch_roi_average.csv
results_pfci_raw/statistics/pfci_raw_preprocessing_sensitivity_stats.csv
results_pfci_raw/source_data/FigureS15_raw_validation_source_data.csv
results_pfci_raw/figures/FigureS15_raw_preprocessing_validation.*
manuscript/tables/Table_9_raw_eeg_validation.csv
```

The same helper also generates JNE-oriented validation summaries under
`results_pfci_jne/`, including artifact dose-response, artifact stratification,
raw-filtered concordance, latency summaries, reduced-component scores, raw
channel-pair validation, pseudo-alert threshold summaries, subject/recording
generalization, event-level engineering proxy analyses, raw compute-runtime
benchmarks, final traceability audit, Figures S16-S18, and
`manuscript/JNE_revision_plan.md`.

Final JNE closure outputs include:

```text
results_pfci_jne/statistics/jne_event_level_pseudo_alert_stats.csv
results_pfci_jne/statistics/jne_event_level_sliding_lead_time_stats.csv
results_pfci_jne/statistics/jne_runtime_benchmark.csv
results_pfci_jne/statistics/jne_final_reproducibility_audit.csv
results_pfci_jne/source_data/FigureS18_jne_final_closure_source_data.csv
results_pfci_jne/figures/FigureS18_jne_final_closure.*
manuscript/tables/Table_12_jne_event_level_engineering.csv
manuscript/tables/Table_13_jne_runtime_reproducibility_audit.csv
```

The same raw/JNE helper now also generates a JNE-focused main-figure package:

```text
results_pfci_jne/figures/main/JNE_Figure1_study_design_and_primary_pfci.*
results_pfci_jne/figures/main/JNE_Figure2_temporal_specificity.*
results_pfci_jne/figures/main/JNE_Figure3_robustness_and_independence.*
results_pfci_jne/figures/main/JNE_Figure4_artifact_and_raw_validation.*
results_pfci_jne/figures/main/JNE_Figure5_discriminant_validity_and_engineering.*
results_pfci_jne/source_data/jne_main/JNE_Figure*_source_data.csv
results_pfci_jne/source_data/jne_main_figure_manifest.csv
manuscript/tables/Table_14_jne_main_figure_map.csv
manuscript/jne_main_figure_legends.md
```

Additional JNE defensive-validation outputs include:

```text
results_pfci_jne/statistics/jne_alternative_index_subset_benchmark.csv
results_pfci_jne/statistics/jne_alternative_index_family_benchmark.csv
results_pfci_jne/statistics/jne_cross_baseline_generalization_stats.csv
results_pfci_jne/statistics/jne_hierarchical_event_model_coefficients.csv
results_pfci_jne/statistics/jne_frequency_resolved_wpli_stats.csv
results_pfci_jne/features/jne_frequency_resolved_wpli_epoch_features.csv
results_pfci_jne/source_data/FigureS19_jne_defensive_validations_source_data.csv
results_pfci_jne/figures/FigureS19_jne_defensive_validations.*
manuscript/tables/Table_15_jne_defensive_validations.csv
```
