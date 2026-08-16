# Raw PFCI Validation Code

Start with `runner.py`. It is the direct PyCharm-friendly script that runs the
raw EEG validation from fixed parameters near the top of the file.

The other files separate the old monolithic script by purpose:

- `config.py`: paths, sampling rates, EEG channel names, ROIs, bands, colors.
- `raw_signal.py`: raw BrainVision EEG loading, downsampling, referencing,
  nuisance regression, ROI time series, band filtering, Hilbert transforms, and
  wPLI component calculation.
- `features.py`: loops through raw recordings and epochs to compute raw PFCI
  component features.
- `scoring.py`: maps filtered epochs to raw sample indices, applies NW baseline
  scaling, caps epochs, and computes paired recording-level statistics.
- `outputs.py`: output folders, source-data CSV, figure, and README report.

The parent `../run_pfci_raw_validation.py` file is kept only as a compatibility
bridge for older command-line calls and for JNE scripts that import helper
functions from the old module name.
