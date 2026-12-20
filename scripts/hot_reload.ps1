# Hot-reload the installed P-Tater.exe from the local repository without rebuilding.
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$AppDataDir = Join-Path $env:APPDATA "P-Tater"
$OverrideDir = Join-Path $AppDataDir "app_override"
$TmpDir = Join-Path $AppDataDir ".tmp_app_override"
$BootStatePath = Join-Path $AppDataDir "updates\boot_state.json"
$InstalledExe = Join-Path $env:LOCALAPPDATA "Programs\P-Tater\P-Tater.exe"

if (-not (Test-Path $InstalledExe)) {
    throw "Installed executable not found at $InstalledExe"
}

Write-Host "Stopping running P-Tater processes..."
$Existing = Get-Process -Name "P-Tater" -ErrorAction SilentlyContinue
if ($Existing) {
    $Existing | Stop-Process -Force -ErrorAction SilentlyContinue
    $Deadline = (Get-Date).AddSeconds(5)
    while ((Get-Process -Name "P-Tater" -ErrorAction SilentlyContinue) -and (Get-Date) -lt $Deadline) {
        Start-Sleep -Milliseconds 150
    }
}
Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

if (Test-Path $TmpDir) {
    Remove-Item -Path $TmpDir -Recurse -Force
}
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

foreach ($Folder in @("ptater", "assets")) {
    $Src = Join-Path $RepoRoot $Folder
    $Dst = Join-Path $TmpDir $Folder
    if (-not (Test-Path $Src)) {
        throw "Source folder missing: $Src"
    }
    robocopy $Src $Dst /E /XD "__pycache__" /XF "*.pyc" "*.pyo" /NFL /NDL /NJH /NJS /NC /NS | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed for $Folder with exit code $LASTEXITCODE"
    }
}

if (Test-Path $OverrideDir) {
    Remove-Item -Path $OverrideDir -Recurse -Force
}
Rename-Item -Path $TmpDir -NewName "app_override"

if (Test-Path $BootStatePath) {
    Remove-Item -Path $BootStatePath -Force -ErrorAction SilentlyContinue
}

$Marker = Join-Path $OverrideDir "ptater\cleanup\pipeline.py"
if (-not (Test-Path $Marker)) {
    throw "Override staging failed: missing $Marker"
}

Write-Host "Relaunching $InstalledExe..."
# WHY: Bare Start-Process gets killed by Windows Job Object teardown when run from an agent shell.
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "`"$InstalledExe`""
    CurrentDirectory = (Split-Path -Parent $InstalledExe)
} | Out-Null
Start-Sleep -Seconds 2

$Proc = Get-Process -Name "P-Tater" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $Proc) {
    throw "P-Tater.exe failed to stay running after hot reload. Check $AppDataDir\ptater.log"
}
Write-Host "Hot reload complete. P-Tater.exe running (PID=$($Proc.Id)) from $OverrideDir"
