# PFCI JNE Code and Results Package

This package contains the reproducible code, generated experimental results,
figure source data, manuscript tables, and Markdown documentation for the
current Journal of Neural Engineering version of the PFCI project.

The package is intended for manuscript handoff and internal reproducibility
review. It does not contain the public raw or filtered dataset itself. To rerun
the pipeline end to end, download the public dataset separately and place the
filtered task files under the expected input directory, for example
`data/filtered/`.

## Main contents

| Path | Contents |
| --- | --- |
| `scripts/` | Main reproducible shell/PowerShell runner scripts plus organized Python/Node implementation subdirectories. |
| `Code/` | Original dataset-related code/materials present in the workspace. Included for provenance. |
| `pfci_reproducible_from_raw/` | Earlier reproducible code/workspace material retained for provenance. |
| `results_pfci/` | Primary filtered-task pipeline outputs: audit tables, FoG events, epoch index, EEG wPLI and power features, primary statistics, classification outputs, source data, figures, and logs. |
| `results_pfci_v2/` | Robust PFCI v2 measurement-validation outputs: robust within-recording scaling features, primary/temporal/sampling/artifact/channel-pair statistics, pseudo-onset controls, mixed models, reliability, and supplementary source data. |
| `results_pfci_raw/` | Raw EEG validation outputs: raw-to-filtered alignment audits, raw EEG PFCI feature tables, preprocessing sensitivity statistics, figures, and source data. |
| `results_pfci_jne/` | JNE-level validation outputs and final figure package: main and supplementary figures, source-data CSVs, artifact dose-response, raw channel-pair validation, engineering analyses, defensive validations, runtime benchmarks, and figure/reproducibility audits. |
| `manuscript/` | Manuscript-facing Markdown drafts, JNE Methods draft, figure legends, reproducibility audit notes, claims/evidence tables, manuscript result tables, and generated CSV/Markdown tables. |
| `README_reproducibility.md` | Reproducibility overview and one-command run instructions. |
| `PACKAGE_README_PFCI_JNE.md` | This package manifest. |

## Key manuscript files

| File | Purpose |
| --- | --- |
| `manuscript/JNE_Methods_draft.md` | Current Methods draft for the JNE manuscript. |
| `manuscript/jne_main_figure_legends.md` | Main figure legends for the six-figure JNE structure. |
| `manuscript/jne_supplementary_figure_legends.md` | Supplementary figure legends. |
| `manuscript/JNE_final_reproducibility_audit.md` | Reproducibility audit summary. |
| `manuscript/PFCI_manuscript_result_tables.md` | Manuscript-facing result tables in Markdown. |
| `manuscript/tables/Table_index.csv` | Index of manuscript tables and their CSV/Markdown paths. |
| `manuscript/tables/Table_14_jne_main_figure_map.csv` | Main figure-to-source-data map. |
| `manuscript/tables/Table_16_jne_supplementary_figure_map.csv` | Supplementary figure-to-source-data map. |

## Key result files

| File | Purpose |
| --- | --- |
| `results_pfci/audit/task_audit.csv` | Task-level audit generated from filtered task files. |
| `results_pfci/audit/recording_audit.csv` | Recording-level audit. |
| `results_pfci/events/fog_events_from_raw.csv` | FoG event table extracted from label transitions. |
| `results_pfci/epochs/epoch_index_from_raw.csv` | Event-aligned epoch index. |
| `results_pfci_v2/features/pfci_v2_epoch_roi_cap10.csv` | Primary robust ROI-average PFCI feature table. |
| `results_pfci_v2/features/pfci_v2_epoch_channel_pair_cap10.csv` | Robust channel-pair PFCI validation feature table. |
| `results_pfci_v2/statistics/pfci_v2_primary_stats.csv` | Primary PreLate vs NW PFCI statistics. |
| `results_pfci_v2/statistics/pfci_v2_state_specificity_stats.csv` | Temporal specificity statistics. |
| `results_pfci_jne/statistics/jne_unified_figure_audit.csv` | Unified audit for main and supplementary figures. |
| `results_pfci_jne/statistics/jne_final_reproducibility_audit.csv` | Final reproducibility audit. |

## Final figure outputs

The final JNE main figures are in:

```text
results_pfci_jne/figures/main/
```

Each figure is saved as PNG, PDF, and SVG. The corresponding source-data CSVs
are in:

```text
results_pfci_jne/source_data/jne_main/
```

Supplementary figures and source-data files are under:

```text
results_pfci_jne/figures/supplementary/
results_pfci_jne/source_data/jne_supplementary/
```

## Reproduction commands

Filtered-file PFCI v2 pipeline:

```bash
bash scripts/run_all_reproducible_v2.sh "data/filtered" results_pfci results_pfci_v2 1000
```

Raw EEG validation, when the raw public archive is available:

```bash
bash scripts/run_raw_validation.sh "<raw_dataset_zip>" "data/filtered" results_pfci results_pfci_raw 5000
```

Final JNE figure generation:

```bash
python scripts/jne/make_jne_nature_grade_figures.py
python scripts/jne/make_jne_supplementary_figures.py
```

## Important interpretation constraints

The current evidence supports PFCI as a candidate EEG connectivity-based
measurement of an event-proximal late pre-FoG brain state. It should not be
described as an artifact-free signal, a clinically deployable biomarker, or a
high-accuracy FoG prediction algorithm. Artifact-control analyses support the
more cautious statement that the PFCI effect was not fully explained by the
measured EMG, inertial, ECG, preprocessing, and pseudo-onset controls tested in
this pipeline.
