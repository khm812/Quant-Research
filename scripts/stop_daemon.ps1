# Stop running Gravity 24/7 Autonomous Supervisor cleanly using PID from artifacts/daemon_status.json
$Root = Split-Path -Parent $PSScriptRoot
$StatusFile = Join-Path $Root "artifacts\daemon_status.json"

if (-not (Test-Path $StatusFile)) {
    Write-Host "No daemon_status.json found." -ForegroundColor Yellow
    exit 0
}

$Status = Get-Content $StatusFile -Raw | ConvertFrom-Json
if ($Status.pid) {
    $TargetPid = [int]$Status.pid
    $Proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if ($Proc) {
        Stop-Process -Id $TargetPid -Force
        Write-Host "Stopped Gravity Supervisor (PID: $TargetPid)." -ForegroundColor Green
    } else {
        Write-Host "Process PID $TargetPid is already not running." -ForegroundColor Yellow
    }
}
