<#
.SYNOPSIS
  Make the physical NVIDIA runner host recover unattended after a restart.

.DESCRIPTION
  Measured cause (docs/release-process.md, "Runner restarts"): the runner's
  scheduled task starts only inside an interactive logon (the GPU and the
  M-06 viewer need the user's desktop session). After overnight Windows
  Update restarts no logon happened, and the host then slept after its
  5-hour AC idle timeout, so the runner stayed offline for 3 to 17 hours.

  Without -Apply this only reports (scripts/runner_readiness.py host).
  With -Apply it always exports the current task XML first, then:
    * sets the AC sleep timeout to never, so a host waiting for a logon
      stays reachable;
    * with -EnableSignInAfterUpdate, opts the runner account in to
      "Use my sign-in info to automatically finish setting up after an
      update" (Winlogon UserARSO OptOut = 0). Whether this restores the
      logon after an update restart is unproven until a controlled restart
      shows the listener online within five minutes.
  The task itself is left unchanged: it already uses IgnoreNew, so its
  logon trigger and 5-minute repeat cannot start a second listener.

  -Restore <xml> re-registers a previously exported task definition.

.EXAMPLE
  pwsh scripts/runner_recovery.ps1
  pwsh scripts/runner_recovery.ps1 -Apply -EnableSignInAfterUpdate -BackupDir D:\runner-backup
  pwsh scripts/runner_recovery.ps1 -Restore D:\runner-backup\runner-task-20261213T180000Z.xml
#>
[CmdletBinding()]
param(
  [string]$TaskName = 'GitHub Actions Runner (forge3d-rtx3070)',
  [string]$BackupDir = (Join-Path $env:USERPROFILE 'forge3d-runner-backup'),
  [string]$RunnerAccount = $env:USERNAME,
  [switch]$Apply,
  [switch]$EnableSignInAfterUpdate,
  [string]$Restore
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

if ($Restore) {
  if (-not (Test-Path $Restore)) { throw "No exported task at $Restore" }
  Register-ScheduledTask -TaskName $TaskName -Xml (Get-Content -Raw $Restore) -Force | Out-Null
  Write-Host "Restored '$TaskName' from $Restore"
  exit 0
}

if (-not $Apply) {
  Write-Host 'Report only; nothing is changed. Re-run with -Apply to make changes.'
  & python (Join-Path $repo 'scripts/runner_readiness.py') host --task $TaskName
  exit $LASTEXITCODE
}

New-Item -ItemType Directory -Force $BackupDir | Out-Null
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$backup = Join-Path $BackupDir "runner-task-$stamp.xml"
Export-ScheduledTask -TaskName $TaskName | Set-Content -Encoding Unicode $backup
$power = Join-Path $BackupDir "power-sleep-$stamp.txt"
powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE | Set-Content $power
Write-Host "Exported task to $backup and sleep settings to $power"

powercfg /change standby-timeout-ac 0
Write-Host 'AC sleep timeout set to never.'

if ($EnableSignInAfterUpdate) {
  $sid = (New-Object System.Security.Principal.NTAccount($RunnerAccount)).Translate(
    [System.Security.Principal.SecurityIdentifier]).Value
  $key = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\UserARSO\$sid"
  if (-not (Test-Path $key)) { New-Item -Path $key -Force | Out-Null }
  New-ItemProperty -Path $key -Name OptOut -PropertyType DWord -Value 0 -Force | Out-Null
  Write-Host "Sign-in after update enabled for $RunnerAccount (unproven until a controlled restart)."
}

Write-Host 'Next: schedule a maintenance restart outside any release window, then run'
Write-Host '  python scripts/runner_readiness.py status'
Write-Host 'and require READY or BUSY within five minutes, plus a real NVIDIA job and the M-06 viewer check.'
