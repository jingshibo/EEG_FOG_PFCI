param(
  # Folder or comma-separated folders containing filtered task_*.txt files.
  [Parameter(Mandatory=$true)][string]$InputRoots,
  # Output folder for the first-stage filtered-task results, usually results_pfci.
  [Parameter(Mandatory=$true)][string]$RawResults,
  # Output folder for the robust PFCI v2 validation results, usually results_pfci_v2.
  [Parameter(Mandatory=$true)][string]$V2Results,
  # Number of permutations used by the statistical tests.
  [int]$NPerm = 1000,
  # Optional explicit path to python.exe. If blank, the script tries to find Python.
  [string]$Python = ""
)

# Stop the whole pipeline as soon as any command fails.
$ErrorActionPreference = "Stop"

# Resolve the folder that contains this .ps1 file, so Python scripts can be
# called correctly no matter where PowerShell is launched from.
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Locate a Python executable if the user did not pass -Python explicitly.
if (-not $Python) {
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd) {
    $Python = $cmd.Source
  } elseif (Test-Path "$HOME\anaconda3\python.exe") {
    $Python = "$HOME\anaconda3\python.exe"
  } elseif (Test-Path "$HOME\miniconda3\python.exe") {
    $Python = "$HOME\miniconda3\python.exe"
  } else {
    throw "No Python executable found. Pass -Python C:\path\to\python.exe."
  }
}

# Stage 1: run the main filtered-task PFCI pipeline.
# This creates audit, event, epoch, feature, statistic, source-data, and figure
# outputs in $RawResults.
$env:PFCI_INPUT_ROOTS = $InputRoots
$env:PFCI_OUTPUT = $RawResults
$env:PFCI_N_PERM = [string]$NPerm
$env:PFCI_MAX_NW_PER_TASK = "10"
$env:PFCI_SKIP_CHANNEL_PAIR = "true"
& $Python -u "$ScriptDir\pipeline\runner.py"

# Stage 2: compute channel-pair wPLI validation features after the main run.
& $Python -u "$ScriptDir\pipeline\compute_channel_pair_posthoc.py" --results $RawResults --cap 10

# Stage 3: build the robust PFCI v2 measurement-validation layer.
$env:PFCI_V2_SOURCE_RESULTS = $RawResults
$env:PFCI_V2_OUTPUT = $V2Results
$env:PFCI_V2_CLIP = "5"
& $Python -u "$ScriptDir\validation\measurement_validation_v2\runner.py"

# Stage 4: add first-wave reviewer-facing validation analyses.
$env:PFCI_ADDITIONAL_RAW_RESULTS = $RawResults
$env:PFCI_ADDITIONAL_V2_RESULTS = $V2Results
$env:PFCI_ADDITIONAL_CLIP = "5"
& $Python -u "$ScriptDir\validation\additional_validation\runner.py"

# Stage 5: add stricter second-wave validation analyses.
$env:PFCI_SECOND_WAVE_RAW_RESULTS = $RawResults
$env:PFCI_SECOND_WAVE_V2_RESULTS = $V2Results
$env:PFCI_SECOND_WAVE_CLIP = "5"
$env:PFCI_SECOND_WAVE_N_PSEUDO = "2000"
& $Python -u "$ScriptDir\validation\second_wave_validation\runner.py"

# Stage 6: redraw journal-style figures from generated CSV outputs.
& $Python -u "$ScriptDir\figures\make_nature_style_figures.py" --raw-results $RawResults --v2-results $V2Results

# Stage 7: generate manuscript-facing Markdown drafts and evidence tables.
& $Python -u "$ScriptDir\manuscript\generate_manuscript_package.py" --raw-results $RawResults --v2-results $V2Results --output manuscript

# Stage 8: create manuscript-ready result tables from generated CSV outputs.
& $Python -u "$ScriptDir\manuscript\make_manuscript_tables.py" --raw-results $RawResults --v2-results $V2Results --manuscript-dir manuscript

# Stage 9: create reliability audit outputs and supplementary figures.
& $Python -u "$ScriptDir\figures\make_reliability_audit_and_supplementary_figures.py" --raw-results $RawResults --v2-results $V2Results --manuscript-dir manuscript
