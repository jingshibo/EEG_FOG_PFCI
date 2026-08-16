param(
  [Parameter(Mandatory=$true)][string]$InputRoots,
  [Parameter(Mandatory=$true)][string]$OutputDir,
  [int]$NPerm = 1000,
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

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

$env:PFCI_INPUT_ROOTS = $InputRoots
$env:PFCI_OUTPUT = $OutputDir
$env:PFCI_N_PERM = [string]$NPerm
$env:PFCI_MAX_NW_PER_TASK = "10"
$env:PFCI_SKIP_CHANNEL_PAIR = "true"
& $Python -u "$ScriptDir\pipeline\runner.py"
& $Python -u "$ScriptDir\pipeline\compute_channel_pair_posthoc.py" --results $OutputDir --cap 10
& $Python -u "$ScriptDir\figures\make_final_figures.py" --results $OutputDir
