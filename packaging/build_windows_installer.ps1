param(
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONNOUSERSITE = "1"

$PythonExe = Join-Path $env:USERPROFILE ".conda\envs\p-tater\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { throw "Python not found. Activate p-tater environment first." }
    $PythonExe = $cmd.Source
}

function Find-ISCC {
    $candidates = @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

Write-Host "Building standalone PyInstaller bundle..."
Push-Location $RepoRoot
try {
    & $PythonExe -m PyInstaller --noconfirm --clean (Join-Path $RepoRoot "packaging\ptater.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
}
finally {
    Pop-Location
}

$BundleDir = Join-Path $RepoRoot "dist\P-Tater"
$ConsoleExe = Join-Path $BundleDir "P-TaterConsole.exe"
if (-not (Test-Path -LiteralPath $ConsoleExe)) {
    throw "Missing frozen console exe at $ConsoleExe"
}

Write-Host "Verifying frozen bundle with isolated PATH..."
$origPath = $env:PATH
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
try {
    & $ConsoleExe --check-env
    if ($LASTEXITCODE -ne 0) { throw "Frozen --check-env failed." }

    & $ConsoleExe --test-pipeline
    if ($LASTEXITCODE -ne 0) { throw "Frozen --test-pipeline failed." }
}
finally {
    $env:PATH = $origPath
}

if ($SkipInstaller) {
    Write-Host "Standalone bundle verified cleanly at $BundleDir"
    exit 0
}

$iscc = Find-ISCC
if (-not $iscc) {
    throw "Inno Setup 6 ISCC.exe not found. Install JRSoftware.InnoSetup."
}

Write-Host "Compiling Windows Setup wizard via $iscc..."
& $iscc (Join-Path $RepoRoot "packaging\ptater.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC failed." }

$SetupExe = Join-Path $RepoRoot "dist\installer\P-Tater-Setup-v0.1.0.exe"
if (-not (Test-Path -LiteralPath $SetupExe)) {
    throw "Expected installer not found at $SetupExe"
}

$mb = [math]::Round((Get-Item $SetupExe).Length / 1MB, 1)
Write-Host "Built native Windows installer: $SetupExe ($mb MB)"
