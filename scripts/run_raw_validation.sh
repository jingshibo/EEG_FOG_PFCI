#!/usr/bin/env bash
set -euo pipefail

RAW_ZIP="${1:-}"
FILTERED_DIR="${2:-data/filtered}"
FILTERED_RESULTS="${3:-results_pfci}"
RAW_RESULTS="${4:-results_pfci_raw}"
BOOTSTRAP="${5:-5000}"
V2_RESULTS="${6:-results_pfci_v2}"
JNE_RESULTS="${7:-results_pfci_jne}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ -z "$RAW_ZIP" ]]; then
  echo "Please pass the raw dataset .zip path as the first argument." >&2
  exit 1
fi

PFCI_RAW_ZIP="$RAW_ZIP" \
PFCI_FILTERED_DIR="$FILTERED_DIR" \
PFCI_RAW_ALIGNMENT_OUTPUT="$RAW_RESULTS" \
"$PYTHON_BIN" -u "$SCRIPT_DIR/raw/raw_dataset_alignment/runner.py"

PFCI_RAW_ZIP="$RAW_ZIP" \
PFCI_FILTERED_DIR="$FILTERED_DIR" \
PFCI_FILTERED_RESULTS="$FILTERED_RESULTS" \
PFCI_RAW_VALIDATION_OUTPUT="$RAW_RESULTS" \
PFCI_RAW_BOOTSTRAP="$BOOTSTRAP" \
PFCI_RAW_CAP="10" \
PFCI_RAW_REUSE_FEATURES="0" \
"$PYTHON_BIN" -u "$SCRIPT_DIR/raw/raw_pfci_validation/runner.py"

"$PYTHON_BIN" -u "$SCRIPT_DIR/jne/run_jne_neural_engineering_validations.py" \
  --v2-results "$V2_RESULTS" \
  --raw-eeg-results "$RAW_RESULTS" \
  --output "$JNE_RESULTS" \
  --bootstrap "$BOOTSTRAP" \
  --cap 10

"$PYTHON_BIN" -u "$SCRIPT_DIR/jne/run_jne_hard_experiments.py" \
  --raw-zip "$RAW_ZIP" \
  --filtered-dir "$FILTERED_DIR" \
  --filtered-results "$FILTERED_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --raw-eeg-results "$RAW_RESULTS" \
  --output "$JNE_RESULTS" \
  --bootstrap "$BOOTSTRAP" \
  --cap 10 \
  --reuse-channel-pair

"$PYTHON_BIN" -u "$SCRIPT_DIR/jne/run_jne_defensive_validations.py" \
  --filtered-results "$FILTERED_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --jne-results "$JNE_RESULTS" \
  --manuscript-dir manuscript \
  --cap 10 \
  --bootstrap "$BOOTSTRAP" \
  --reuse-frequency

"$PYTHON_BIN" -u "$SCRIPT_DIR/jne/run_jne_final_closure_experiments.py" \
  --raw-zip "$RAW_ZIP" \
  --filtered-dir "$FILTERED_DIR" \
  --filtered-results "$FILTERED_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --raw-eeg-results "$RAW_RESULTS" \
  --jne-results "$JNE_RESULTS" \
  --manuscript-dir manuscript \
  --benchmark-windows 80

"$PYTHON_BIN" -u "$SCRIPT_DIR/jne/make_jne_main_figures.py" \
  --filtered-results "$FILTERED_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --raw-eeg-results "$RAW_RESULTS" \
  --jne-results "$JNE_RESULTS" \
  --manuscript-dir manuscript

"$PYTHON_BIN" -u "$SCRIPT_DIR/jne/make_jne_supplementary_figures.py" \
  --filtered-results "$FILTERED_RESULTS" \
  --v2-results "$V2_RESULTS" \
  --raw-eeg-results "$RAW_RESULTS" \
  --jne-results "$JNE_RESULTS" \
  --manuscript-dir manuscript
