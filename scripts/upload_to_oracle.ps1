<#
.SYNOPSIS
  내 윈도우 PC에 있는 Gravity 코드를 오라클 클라우드 서버로 전송하고 24/7 무인 가동을 시작합니다.

.EXAMPLE
  .\scripts\upload_to_oracle.ps1 -ServerIp "152.67.xxx.xxx" -KeyPath "C:\Users\ADMIN\Downloads\ssh-key.key"
  (오라클 리눅스 이미지인 경우 -SshUser "opc" 를 추가하세요. 우분투 기본값은 "ubuntu" 입니다.)
#>
param(
    [Parameter(Mandatory = $true, HelpMessage = "오라클 클라우드 서버의 공인 IP 주소")]
    [string]$ServerIp,

    [Parameter(Mandatory = $true, HelpMessage = "오라클 서버 생성 시 다운로드한 SSH 개인키(.key) 파일 경로")]
    [string]$KeyPath,

    [string]$SshUser = "ubuntu"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path $KeyPath)) {
    throw "SSH 키 파일을 찾을 수 없습니다: $KeyPath"
}

$Archive = Join-Path $env:TEMP "gravity_oracle_bundle.tar.gz"
if (Test-Path $Archive) { Remove-Item -Force $Archive }

Write-Host "[1/3] Gravity 소스코드 압축 중..." -ForegroundColor Cyan
tar -czf $Archive `
    pyproject.toml `
    README.md `
    Dockerfile `
    .dockerignore `
    docker-compose.yml `
    .env.example `
    configs `
    src `
    scripts

$Target = "${SshUser}@${ServerIp}"
$SshOpts = @("-i", $KeyPath, "-o", "StrictHostKeyChecking=accept-new")

Write-Host "[2/3] 오라클 서버($Target)로 파일 업로드 중..." -ForegroundColor Cyan
ssh @SshOpts $Target "mkdir -p ~/gravity"
scp @SshOpts $Archive "${Target}:~/gravity/bundle.tar.gz"

Write-Host "[3/3] 오라클 서버에서 Docker 빌드 및 24/7 무인 봇 가동 중 (최초 1회 약 2~4분 소요)..." -ForegroundColor Cyan
ssh @SshOpts $Target "cd ~/gravity && tar -xzf bundle.tar.gz && rm -f bundle.tar.gz && sed -i 's/\r$//' scripts/deploy_oracle.sh && chmod +x scripts/deploy_oracle.sh && bash scripts/deploy_oracle.sh"

Remove-Item -Force $Archive -ErrorAction SilentlyContinue
Write-Host "`n이제 내 윈도우 컴퓨터를 완전히 종료하셔도 오라클 서버에서 24시간 자동 운행됩니다!" -ForegroundColor Green
