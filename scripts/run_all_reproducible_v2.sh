#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOTS=${1:?"Usage: bash scripts/run_all_reproducible_v2.sh <filtered_data_roots> <raw_results_dir> <v2_results_dir> [n_perm]"}
RAW_RESULTS=${2:?"Usage: bash scripts/run_all_reproducible_v2.sh <filtered_data_roots> <raw_results_dir> <v2_results_dir> [n_perm]"}
V2_RESULTS=${3:?"Usage: bash scripts/run_all_reproducible_v2.sh <filtered_data_roots> <raw_results_dir> <v2_results_dir> [n_perm]"}
N_PERM=${4:-1000}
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
  echo "No Python executable found. Install dependencies or set PFCI_PYTHON=/path/to/python." >&2
  exit 127
fi

PFCI_INPUT_ROOTS="$INPUT_ROOTS" \
PFCI_OUTPUT="$RAW_RESULTS" \
PFCI_N_PERM="$N_PERM" \
PFCI_MAX_NW_PER_TASK=10 \
PFCI_SKIP_CHANNEL_PAIR=true \
"$PYTHON_BIN" -u "$SCRIPT_DIR/pipeline/runner.py"

"$PYTHON_BIN" -u "$SCRIPT_DIR/pipeline/compute_channel_pair_posthoc.py" \
  --results "$RAW_RESULTS" \
  --cap 10

PFCI_V2_SOURCE_RESULTS="$RAW_RESULTS" \
PFCI_V2_OUTPUT="$V2_RESULTS" \
PFCI_V2_CLIP=5 \
"$PYTHON_BIN" -u "$SCRIPT_DIR/validation/measurement_validation_v2/runner.py"

PFCI_ADDITIONAL_RAW_RESULTS="$RAW_RESULTS" \
PFCI_ADDITIONAL_V2_RESULTS="$V2_RESULTS" \
PFCI_ADDITIONAL_CLIP=5 \
"$PYTHON_BIN" -u "$SCRIPT_DIR/validation/additional_validation/runner.py"

PFCI_SECOND_WAVE_RAW_RESULTS="$RAW_RESULTS" \
PFCI_SECOND_WAVE_V2_RESULTS="$V2_RESULTS" \
PFCI_SECOND_WAVE_CLIP=5 \
PFCI_SECOND_WAVE_N_PSEUDO=2000 \
"$PYTHON_BIN" -u "$SCRIPT_DIR/validation/second_wave_validation/runner.py"

"$PYTHON_BIN" -u "$SCRIPT_DIR/figures/make_nature_style_figures.py" \
  --raw-results "$RAW_RESULTS" \
  --v2-results "$V2_RESULTS"

"$PYTHON_BIN" -u "$SCRIPT_DIR/manuscript/generate_manuscript_package.py" \
  --raw-results "$RAW_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --output manuscript

"$PYTHON_BIN" -u "$SCRIPT_DIR/manuscript/make_manuscript_tables.py" \
  --raw-results "$RAW_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --manuscript-dir manuscript

"$PYTHON_BIN" -u "$SCRIPT_DIR/figures/make_reliability_audit_and_supplementary_figures.py" \
  --raw-results "$RAW_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --manuscript-dir manuscript
