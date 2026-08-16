param(
    [string]$RawZip = "",
    [string]$FilteredDir = "data\filtered",
    [string]$FilteredResults = "results_pfci",
    [string]$V2Results = "results_pfci_v2",
    [string]$RawResults = "results_pfci_raw",
    [string]$JneResults = "results_pfci_jne",
    [int]$Bootstrap = 5000,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $RawZip) {
    throw "Please pass -RawZip with the raw dataset .zip path."
}

$env:PFCI_RAW_ZIP = $RawZip
$env:PFCI_FILTERED_DIR = $FilteredDir
$env:PFCI_RAW_ALIGNMENT_OUTPUT = $RawResults
& $Python -u "$ScriptDir\raw\raw_dataset_alignment\runner.py"

$env:PFCI_FILTERED_RESULTS = $FilteredResults
$env:PFCI_RAW_VALIDATION_OUTPUT = $RawResults
$env:PFCI_RAW_BOOTSTRAP = $Bootstrap
$env:PFCI_RAW_CAP = 10
$env:PFCI_RAW_REUSE_FEATURES = "0"
& $Python -u "$ScriptDir\raw\raw_pfci_validation\runner.py"

& $Python -u "$ScriptDir\jne\run_jne_neural_engineering_validations.py" `
    --v2-results $V2Results `
    --raw-eeg-results $RawResults `
    --output $JneResults `
    --bootstrap $Bootstrap `
    --cap 10

& $Python -u "$ScriptDir\jne\run_jne_hard_experiments.py" `
    --raw-zip $RawZip `
    --filtered-dir $FilteredDir `
    --filtered-results $FilteredResults `
    --v2-results $V2Results `
    --raw-eeg-results $RawResults `
    --output $JneResults `
    --bootstrap $Bootstrap `
    --cap 10 `
    --reuse-channel-pair

& $Python -u "$ScriptDir\jne\run_jne_defensive_validations.py" `
    --filtered-results $FilteredResults `
    --v2-results $V2Results `
    --jne-results $JneResults `
    --manuscript-dir manuscript `
    --cap 10 `
    --bootstrap $Bootstrap `
    --reuse-frequency

& $Python -u "$ScriptDir\jne\run_jne_final_closure_experiments.py" `
    --raw-zip $RawZip `
    --filtered-dir $FilteredDir `
    --filtered-results $FilteredResults `
    --v2-results $V2Results `
    --raw-eeg-results $RawResults `
    --jne-results $JneResults `
    --manuscript-dir manuscript `
    --benchmark-windows 80

& $Python -u "$ScriptDir\jne\make_jne_main_figures.py" `
    --filtered-results $FilteredResults `
    --v2-results $V2Results `
    --raw-eeg-results $RawResults `
    --jne-results $JneResults `
    --manuscript-dir manuscript

& $Python -u "$ScriptDir\jne\make_jne_supplementary_figures.py" `
    --filtered-results $FilteredResults `
    --v2-results $V2Results `
    --raw-eeg-results $RawResults `
    --jne-results $JneResults `
    --manuscript-dir manuscript
