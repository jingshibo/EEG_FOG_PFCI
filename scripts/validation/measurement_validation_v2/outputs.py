"""Output helpers for PFCI v2 measurement validation."""
from __future__ import annotations

from pathlib import Path


def ensure_output_dirs(out: Path) -> None:
    """Create the output folders used by the validation runner."""
    for rel in ["features", "statistics", "source_data", "figures/main", "figures/supplementary", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


def write_results_readme(out: Path) -> None:
    """Write the reproducibility README into the PFCI v2 results folder."""
    readme = """# PFCI v2 measurement-validation outputs

PFCI v2 uses robust within-recording NW standardization:

`z = clip((epoch_value - median_NW) / (1.4826 * MAD_NW), -5, 5)`

The score is the mean of five predefined alpha/low-beta wPLI components. For
the primary cap-10 analysis, epochs are capped before PFCI v2 scoring, so
`pfci_v2_nw_baseline_parameters_cap10.csv` records the baseline used for the
primary comparison. An all-available scored table and baseline table are also
saved as reference outputs. This folder is generated from raw-derived feature
CSVs in the source results folder; no values are hand-entered into figures.

Key files:

- `features/pfci_v2_epoch_roi_all_available.csv`
- `features/pfci_v2_epoch_roi_cap10.csv`
- `features/pfci_v2_nw_baseline_parameters_cap10.csv`
- `features/pfci_v2_nw_baseline_parameters_all_available.csv`
- `features/pfci_v2_epoch_channel_pair_cap10.csv`
- `statistics/pfci_v2_primary_stats.csv`
- `statistics/pfci_v2_state_specificity_stats.csv`
- `statistics/pfci_v2_validation_matrix.csv`
- `figures/main/FigureV2_*.png|pdf|svg`
"""
    (out / "README_reproducibility.md").write_text(readme, encoding="utf-8")
