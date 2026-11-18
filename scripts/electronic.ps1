param(
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$Arguments
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
$candidates = @($env:OVIS_PYTHON)
$pointer = Join-Path $projectRoot '.digital-organism-py'
if (Test-Path -LiteralPath $pointer) {
    $candidates += Get-Content -LiteralPath $pointer | Where-Object { $_ -and $_ -notmatch '^\s*#' } | Select-Object -First 1
}
$candidates += 'python'
foreach ($candidate in $candidates) {
    if (-not $candidate) { continue }
    if (-not (Get-Command $candidate -ErrorAction SilentlyContinue)) { continue }
    & $candidate -c 'import sys,psutil; assert sys.version_info >= (3,10)' 2>$null
    if ($LASTEXITCODE -eq 0) {
        & $candidate -m simulation.electronic @Arguments
        exit $LASTEXITCODE
    }
}
throw 'Python >=3.10 with psutil is required; set OVIS_PYTHON.'
