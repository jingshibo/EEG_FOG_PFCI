"""PFCI v2 measurement-validation package."""
from .config import *
from .figures import figure1, figure2, figure3, figure4, savefig, style
from .outputs import ensure_output_dirs, write_results_readme
from .scoring import add_pfci_v2, residualize_artifacts, pfci_score_v2
from .stats import (
    adjust_family,
    bootstrap_ci,
    capdf,
    fmt_p,
    keep_recordings_with_state_counts,
    make_validation_matrix,
    paired_stats,
    recording_diffs,
    signflip_p,
    support_score,
)
