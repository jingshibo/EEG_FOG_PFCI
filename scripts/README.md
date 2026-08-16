# Scripts Directory Guide

The top-level files in this folder are the user-facing pipeline runners:

- `run_all_reproducible.ps1` / `run_all_reproducible.sh`: main filtered-task PFCI pipeline.
- `run_all_reproducible_v2.ps1` / `run_all_reproducible_v2.sh`: main pipeline plus PFCI v2 validation package.
- `run_raw_validation.ps1` / `run_raw_validation.sh`: raw EEG and final JNE validation package.

Implementation scripts are grouped by role:

| Folder | Purpose |
| --- | --- |
| `pipeline/` | Core filtered-task PFCI pipeline split into focused modules: configuration, data loading, epoching, EEG features, scoring, statistics, outputs, figures, and runner orchestration. |
| `validation/` | PFCI v2 measurement scoring and reviewer-facing validation analyses. |
| `raw/` | Raw BrainVision EEG alignment and raw EEG PFCI validation. |
| `jne/` | Journal of Neural Engineering validation layers and final JNE main/supplementary figures. |
| `figures/` | Non-JNE figure builders and reliability/supplementary visualization helpers. |
| `manuscript/` | Manuscript package, result table, and workbook generation helpers. |

For more detail on the core filtered-task pipeline modules, see `pipeline/README.md`.

For most reading, start with:

1. `run_all_reproducible_v2.ps1`
2. `pipeline/runner.py`
3. `pipeline/run_pfci_end_to_end_fast.py`
4. `pipeline/config.py`
5. `pipeline/data_io.py`
6. `pipeline/epochs.py`
7. `pipeline/features.py`
8. `pipeline/scoring.py`
9. `pipeline/analysis_stats.py`
10. `validation/measurement_validation_v2/runner.py`
11. `validation/additional_validation/runner.py`
12. `validation/second_wave_validation/runner.py`
