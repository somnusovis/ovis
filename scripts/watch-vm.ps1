# Interactive SSH TUI. Uses SSH's password prompt; no credential is stored here.
[CmdletBinding()]
param(
    [ValidateSet('A', 'B', 'baseline', 'seed7', 'seed19')]
    [string]$World = 'A'
)

$ErrorActionPreference = 'Stop'
$worlds = @{
    A        = 'runs/electronic/vm-ecosystem-zh'
    B        = 'runs/electronic/vm-ecosystem-zh-b'
    baseline = 'runs/electronic/vm-first'
    seed7    = 'runs/electronic/vm-seed-7'
    seed19   = 'runs/electronic/vm-seed-19'
}

$remoteCommand = "cd /home/<vm-user>/ovis-electronic-v1 && bash scripts/electronic.sh watch --world $($worlds[$World])"
& ssh -t <vm-user>@<vm-host> $remoteCommand
exit $LASTEXITCODE
