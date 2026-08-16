# Measurement Validation V2 Modules

This folder contains the refactored PFCI v2 measurement-validation code.
Run `runner.py` directly in PyCharm after editing the fixed parameters near the
top of that file.

`run_pfci_measurement_validation_v2.py` in the parent `validation/` folder is
kept as a compatibility bridge. Older scripts can still import helper functions
from the old filename, and old command-line arguments are translated into the
environment variables used by this plain runner.

## Reading Order

1. `runner.py`: the execution order and output files.
2. `config.py`: default paths, constants, component names, labels, and colors.
3. `scoring.py`: robust median/MAD PFCI v2 scoring and artifact residualization.
4. `stats.py`: paired statistics, bootstrap CIs, sign-flip tests, and p-value
   adjustment by validation family.
5. `figures.py`: main and supplementary PFCI v2 figure generation.
6. `outputs.py`: generated README writing for the v2 results folder.
