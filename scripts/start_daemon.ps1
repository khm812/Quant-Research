# Start Gravity 24/7 Autonomous Supervisor in Paper Mode (with embedded Web Dashboard on :8000)
param(
    [string]$Config = "configs/upbit_4h_ensemble.yaml",
    [string]$Mode = "paper"
)

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LogDir = Join-Path $Root "artifacts\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$StdOut = Join-Path $LogDir "daemon_stdout.log"
$StdErr = Join-Path $LogDir "daemon_stderr.log"

$GravityExe = Join-Path $Root ".venv\Scripts\gravity.exe"
$Proc = Start-Process -FilePath $GravityExe `
    -ArgumentList @("up", $Config, "--mode", $Mode) `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $StdOut `
    -RedirectStandardError $StdErr `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Gravity 24/7 Supervisor started (PID: $($Proc.Id), Mode: $Mode)" -ForegroundColor Green
Write-Host "Dashboard : http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "Logs      : $StdOut" -ForegroundColor Gray
