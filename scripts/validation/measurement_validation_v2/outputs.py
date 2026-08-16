"""Output helpers for PFCI v2 measurement validation."""
from __future__ import annotations

from pathlib import Path


def write_results_readme(out: Path) -> None:
    """Write the reproducibility README into the PFCI v2 results folder."""
    readme = """# PFCI v2 measurement-validation outputs

PFCI v2 uses robust within-recording NW standardization:

`z = clip((epoch_value - median_NW) / (1.4826 * MAD_NW), -5, 5)`

The score is the mean of five predefined alpha/low-beta wPLI components. This
folder is generated from raw-derived feature CSVs in the source results folder;
no values are hand-entered into figures.

Key files:

- `features/pfci_v2_epoch_roi_all_available.csv`
- `features/pfci_v2_epoch_roi_cap10.csv`
- `features/pfci_v2_epoch_channel_pair_cap10.csv`
- `statistics/pfci_v2_primary_stats.csv`
- `statistics/pfci_v2_state_specificity_stats.csv`
- `statistics/pfci_v2_validation_matrix.csv`
- `figures/main/FigureV2_*.png|pdf|svg`
- `figures/nature_style/main/Nature_Figure*.png|pdf|svg`
- `source_data/nature_style/Nature_Figure*_source_data.csv`
"""
    (out / "README_reproducibility.md").write_text(readme, encoding="utf-8")
