# Additional Validation Modules

This folder contains the refactored first-wave reviewer-facing validation code.
Run `runner.py` directly in PyCharm after editing the fixed parameters near the
top of that file.

`run_pfci_additional_validations.py` in the parent `validation/` folder is kept
as a compatibility bridge. Older scripts, including
`second_wave_validation/runner.py`, can still import helper functions from the
old filename through the compatibility bridge without running the validation
workflow.

## Reading Order

1. `runner.py`: the execution order and output files.
2. `config.py`: paths, imported pipeline/v2 modules, constants, bands, and ROIs.
3. `stats.py`: p-value adjustment, bootstrap CIs, paired recording summaries,
   and PFCI scoring from saved v2 baselines.
4. `features.py`: EEG filtering, ROI analytic signals, wPLI components, and
   epoch-level feature recomputation.
5. `analyses.py`: pseudo-onset, sliding-window, ablation, artifact, jackknife,
   influence, and split-half validation analyses.
6. `figures.py`: supplementary figure generation from saved validation CSVs.
