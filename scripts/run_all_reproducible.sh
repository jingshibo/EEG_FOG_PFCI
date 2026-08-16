#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOTS=${1:?"Usage: bash scripts/run_all_reproducible.sh <comma_separated_filtered_data_roots> <output_dir> [n_perm]"}
OUTPUT_DIR=${2:?"Usage: bash scripts/run_all_reproducible.sh <comma_separated_filtered_data_roots> <output_dir> [n_perm]"}
N_PERM=${3:-1000}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${PFCI_PYTHON:-}" ]]; then
  PYTHON_BIN="$PFCI_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
elif [[ -x "$HOME/anaconda3/python.exe" ]]; then
  PYTHON_BIN="$HOME/anaconda3/python.exe"
elif [[ -x "$HOME/miniconda3/python.exe" ]]; then
  PYTHON_BIN="$HOME/miniconda3/python.exe"
else
  echo "No Python executable found. Install Python with numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, or set PFCI_PYTHON=/path/to/python." >&2
  exit 127
fi

PFCI_INPUT_ROOTS="$INPUT_ROOTS" \
PFCI_OUTPUT="$OUTPUT_DIR" \
PFCI_N_PERM="$N_PERM" \
PFCI_MAX_NW_PER_TASK=10 \
PFCI_SKIP_CHANNEL_PAIR=true \
"$PYTHON_BIN" -u "$SCRIPT_DIR/pipeline/runner.py"

"$PYTHON_BIN" -u "$SCRIPT_DIR/pipeline/compute_channel_pair_posthoc.py" \
  --results "$OUTPUT_DIR" \
  --cap 10

"$PYTHON_BIN" -u "$SCRIPT_DIR/figures/make_final_figures.py" \
  --results "$OUTPUT_DIR"
