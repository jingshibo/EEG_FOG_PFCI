"""Result directory and CSV/source-data writers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import PFCI_COMPONENTS


def ensure_dirs(out: Path) -> None:
    """Create the result subdirectories expected by the pipeline."""
    for rel in [
        "audit",
        "events",
        "epochs",
        "features",
        "statistics",
        "source_data",
        "figures/main",
        "figures/supplementary",
        "logs",
    ]:
        (out / rel).mkdir(parents=True, exist_ok=True)
def save_csv_aliases(df: pd.DataFrame, *paths: Path) -> None:
    """Write the same DataFrame to multiple legacy/current CSV names."""
    for path in paths:
        df.to_csv(path, index=False)
def write_results_readme(out: Path) -> None:
    """Write a short README into the generated results directory."""
    text = """# PFCI results reproducibility

These outputs were generated from recursive raw filtered task files by
`scripts/pipeline/runner.py` followed by
`scripts/pipeline/compute_channel_pair_posthoc.py`.

Key safeguards:

- Raw inputs are `task_*.txt` filtered files; statistics are not hand-entered.
- 60-column and 61-column task formats are detected automatically.
- Subject 008 OFF_1 and OFF_2 are treated as recordings 008-1 and 008-2.
- PFCI uses alpha 8-12 Hz and low-beta 13-30 Hz wPLI.
- Capped epoch analyses use deterministic centered sampling by recording/state.
- Figures are regenerated from result CSVs and saved as PNG, PDF, and SVG.
- Per-figure source data CSVs are in `source_data/`.

Main output folders:

`audit/`, `events/`, `epochs/`, `features/`, `statistics/`, `source_data/`,
`figures/`, and `logs/`.
"""
    (out / "README_reproducibility.md").write_text(text, encoding="utf-8")

def source_tables(out: Path) -> None:
    """Collects existing output files and saves cleaner summary tables as sources for producing paper figures/tables."""
    source = out / "source_data"
    audit = pd.read_csv(out / "audit" / "recording_audit.csv")
    overall = {
        "participants": int(audit["subject_id"].nunique()),
        "recordings": int(audit["recording_id"].nunique()),
        "tasks": int(audit["n_tasks"].sum()),
        "duration_min": float(audit["duration_sec"].sum() / 60),
        "fog_events": int(audit["n_fog_events"].sum()),
        "fog_duration_min": float(audit["fog_duration_sec"].sum() / 60),
        "mean_fog_ratio": float(audit["fog_ratio"].mean()),
    }
    pd.DataFrame([overall]).to_csv(source / "Table0_overall_dataset_summary.csv", index=False)
    audit.to_csv(source / "Table1_recording_level_summary.csv", index=False)
    pd.DataFrame(PFCI_COMPONENTS).to_csv(source / "Table2_PFCI_components.csv", index=False)
    main_path = out / "statistics" / "pfci_main_and_channel_pair_stats.csv"
    if main_path.exists():
        pd.read_csv(main_path).to_csv(source / "Table3_main_PFCI_statistics.csv", index=False)
    validation_frames = []
    for rel in [
        "statistics/pfci_sampling_sensitivity_stats.csv",
        "statistics/pfci_artifact_exclusion_stats.csv",
        "statistics/pfci_window_sensitivity_stats.csv",
    ]:
        path = out / rel
        if path.exists():
            df = pd.read_csv(path)
            df["source_file"] = rel
            validation_frames.append(df)
    if validation_frames:
        pd.concat(validation_frames, ignore_index=True).to_csv(
            source / "Table4_all_PFCI_validation_statistics.csv", index=False
        )
