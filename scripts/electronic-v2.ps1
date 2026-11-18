param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = if ($env:OVIS_PYTHON) { $env:OVIS_PYTHON } else { 'python' }
& $python -m simulation.electronic_v2 @Arguments
exit $LASTEXITCODE
