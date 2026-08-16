# PFCI Pipeline Guide

This folder contains the core filtered-task PFCI analysis. `runner.py` is the
direct PyCharm-friendly script. `run_pfci_end_to_end_fast.py` is now an
import-only compatibility bridge for other scripts.

## Relationship Between Files

```text
runner.py
        |
        +-- config.py
        +-- data_io.py
        +-- epochs.py
        +-- features.py
        +-- scoring.py
        +-- analysis_stats.py
        +-- outputs.py
        +-- figures.py
run_pfci_end_to_end_fast.py
        +-- re-exports helpers/constants from the same modules for imports
```

`run_pfci_end_to_end_fast.py`
: Import-only compatibility bridge. Other scripts can still import old names
from here without accidentally running the full pipeline.

`runner.py`
: Main orchestration and direct script. Read this first to understand the full
pipeline order.

`config.py`
: Scientific constants: sampling rate, EEG channels, ROIs, frequency bands,
PFCI components, analysis windows, and plot colors.

`data_io.py`
: Finds `task_*.txt` files, detects 60-column vs 61-column formats, and loads
EEG, labels, EMG, and motion channels.

`epochs.py`
: Converts binary FoG labels into FoG events and event-aligned epochs such as
`PreLate`, `FoG`, `Post`, and `NW`.

`features.py`
: Computes EEG features: alpha/low-beta wPLI components, spectral power, and
EMG/ACC artifact summaries.

`scoring.py`
: Balances epochs with deterministic caps and computes the PFCI score from
NW-standardized connectivity components.

`analysis_stats.py`
: Runs paired recording-level statistics, p-value adjustment, bootstrap
confidence intervals, and optional EEG power decoding.

`outputs.py`
: Creates result folders, writes CSV aliases, builds source-data tables, and
writes the generated results README.

`figures.py`
: Turns generated CSV outputs into PNG/PDF/SVG figures. This is a presentation
layer; it should not change scientific values.

`compute_channel_pair_posthoc.py`
: Optional post-hoc channel-pair validation runner. It uses the stable
`run_pfci_end_to_end_fast.py` facade.

## Reading Order

1. `runner.py`
2. `config.py`
3. `data_io.py`
4. `epochs.py`
5. `features.py`
6. `scoring.py`
7. `analysis_stats.py`
8. `outputs.py`
9. `figures.py`

If you only want the pipeline story, read `runner.py`. If you want the EEG math,
read `features.py`, `scoring.py`, and `analysis_stats.py`.

## Data Flow

```text
data_io.py
  finds and loads filtered task files

epochs.py
  extracts FoG events and creates analysis windows

features.py
  computes wPLI, power, and artifact features per epoch

scoring.py
  computes recording-normalized PFCI scores

analysis_stats.py
  compares PreLate against NW and runs validation statistics

outputs.py
  writes reusable CSV outputs and source-data tables

figures.py
  builds manuscript-facing figures from generated CSVs
```

## Main Script

For normal PyCharm use, edit the fixed parameters near the top of `runner.py`,
then run:

```powershell
python scripts\pipeline\runner.py
```

The top-level reproducibility scripts also call `runner.py`. They pass settings
through environment variables, so this file can stay simple and avoid
`parse_args()`.

```powershell
.\scripts\run_all_reproducible_v2.ps1 -InputRoots "D:\Data\EEG_FoG\r8gmbtv7w2-3\Filtered Data" -RawResults results_pfci -V2Results results_pfci_v2
```

## PyCharm Console

If you use PyCharm's Python Console, run `runner.py` directly. Change
`INPUT_ROOTS`, `OUTPUT`, `N_PERM`, `MAX_NW_PER_TASK`, `CHANNELPAIR_CAP`,
`SKIP_CHANNEL_PAIR`, and `SKIP_DECODING` near the top of the file before
running.
