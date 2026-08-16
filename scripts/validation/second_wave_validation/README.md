# Second-Wave Validation Modules

This folder contains the refactored second-wave reviewer-facing validation code.
Run `runner.py` directly in PyCharm after editing the fixed parameters near the
top of that file.

`run_pfci_second_wave_validations.py` in the parent `validation/` folder is kept
as a compatibility bridge. Older scripts can still import helper functions from
the old filename, and old command-line arguments are translated into the
environment variables used by this plain runner.

## Reading Order

1. `runner.py`: the execution order and output files.
2. `config.py`: imported pipeline/v2/additional modules, paths, constants, and ROIs.
3. `stats.py`: shared paired statistics, p-value adjustment, loading helpers,
   baseline scoring, and small utility functions.
4. `analyses.py`: pseudo-onset permutation, strict-event, NW-baseline,
   subject-level, artifact-adjusted model, metric-sensitivity, ROI-map, and
   reliability analyses.
5. `figures.py`: second-wave supplementary figure generation from saved CSVs.
