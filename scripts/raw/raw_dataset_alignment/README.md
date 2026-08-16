# Raw Dataset Alignment Modules

This folder contains the refactored raw BrainVision-to-filtered-task alignment
audit. It does not compute PFCI; it checks whether filtered task timestamps can
be mapped back into the matching raw EEG recordings.

Run `runner.py` directly in PyCharm after editing the fixed parameters near the
top of that file. The parent `audit_raw_dataset_alignment.py` file is kept as a
compatibility bridge for old imports and command-line usage.

## Reading Order

1. `runner.py`: execution order and output files.
2. `config.py`: default paths and expected EEG channel names.
3. `parsing.py`: BrainVision metadata, marker time, CSV time, and task-clock parsers.
4. `audit.py`: raw zip audit and filtered-task alignment audit.
5. `outputs.py`: generated README summary for the audit output folder.
6. `models.py`: the `RawRec` container retained for compatibility/documentation.
