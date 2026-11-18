# Interactive SSH viewer for the isolated v2 canary. No credential is stored.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$remoteCommand = 'cd /home/<vm-user>/ovis-electronic-v2 && bash scripts/electronic-v2.sh watch --world runs/electronic-v2/vm-canary'
& ssh -t <vm-user>@<vm-host> $remoteCommand
exit $LASTEXITCODE
