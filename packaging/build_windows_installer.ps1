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

function Invoke-FrozenExe {
    param(
        [string]$ExePath,
        [string]$ArgString
    )
    $outFile = [System.IO.Path]::GetTempFileName()
    $errFile = [System.IO.Path]::GetTempFileName()
    try {
        $proc = Start-Process -FilePath $ExePath -ArgumentList $ArgString -Wait -PassThru -NoNewWindow -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        $stdout = if (Test-Path $outFile) { Get-Content -LiteralPath $outFile -Raw } else { "" }
        $stderr = if (Test-Path $errFile) { Get-Content -LiteralPath $errFile -Raw } else { "" }
        if ($stdout) { Write-Host $stdout.TrimEnd() }
        if ($stderr) { Write-Host $stderr.TrimEnd() }
        if ($proc.ExitCode -ne 0) {
            throw "$ExePath $ArgString failed with exit code $($proc.ExitCode)"
        }
        return "$stdout`n$stderr"
    }
    finally {
        Remove-Item -LiteralPath $outFile, $errFile -Force -ErrorAction SilentlyContinue
    }
}

$Version = "1.3.2"
$InitFile = Join-Path $RepoRoot "ptater\__init__.py"
if (Test-Path -LiteralPath $InitFile) {
    $initText = Get-Content -LiteralPath $InitFile -Raw
    if ($initText -match '__version__\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    }
}

Write-Host "Building standalone lean PyInstaller bundle for v$Version..."
Push-Location $RepoRoot
try {
    & $PythonExe -m PyInstaller --noconfirm --clean (Join-Path $RepoRoot "packaging\ptater.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
}
finally {
    Pop-Location
}

$BundleDir = Join-Path $RepoRoot "dist\P-Tater"
$MainExe = Join-Path $BundleDir "P-Tater.exe"
if (-not (Test-Path -LiteralPath $MainExe)) {
    throw "Missing frozen executable at $MainExe"
}

$unpackedMB = [math]::Round(((Get-ChildItem $BundleDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "`nUnpacked bundle size: $unpackedMB MB"
Write-Host "Top 10 largest files:"
Get-ChildItem $BundleDir -Recurse -File | Sort-Object Length -Descending | Select-Object -First 10 | ForEach-Object {
    $rel = $_.FullName.Substring($BundleDir.Length + 1)
    Write-Host ("{0,8:N1} MB  {1}" -f ($_.Length / 1MB), $rel)
}
Write-Host "`nTop 10 largest folders in _internal:"
Get-ChildItem (Join-Path $BundleDir "_internal") -Directory | ForEach-Object {
    $sum = (Get-ChildItem $_.FullName -Recurse -File | Measure-Object Length -Sum).Sum
    [PSCustomObject]@{ Name = $_.Name; MB = [math]::Round($sum / 1MB, 1) }
} | Sort-Object MB -Descending | Select-Object -First 10 | Format-Table -AutoSize

if ($unpackedMB -gt 720) {
    throw "Unpacked bundle exceeds 720 MB limit ($unpackedMB MB)."
}

Write-Host "Verifying frozen bundle with isolated PATH..."
$origPath = $env:PATH
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
try {
    $envOut = Invoke-FrozenExe -ExePath $MainExe -ArgString "--check-env"
    if ($envOut -notmatch "Environment check OK\.") {
        throw "Frozen --check-env did not confirm Environment check OK."
    }

    $pipeOut = Invoke-FrozenExe -ExePath $MainExe -ArgString "--test-pipeline"
    if ($pipeOut -notmatch "Loaded nemo-parakeet-tdt-0\.6b-v2 on (cuda|cpu)|Loaded large-v3-turbo on (cuda|cpu)") {
        throw "Frozen --test-pipeline did not load the default speech engine cleanly."
    }
    if ($pipeOut -notmatch "Pipeline test finished cleanly\.") {
        throw "Frozen --test-pipeline did not finish cleanly."
    }
}
finally {
    $env:PATH = $origPath
}

if ($SkipInstaller) {
    Write-Host "Standalone lean bundle verified cleanly at $BundleDir ($unpackedMB MB)"
    exit 0
}

$iscc = Find-ISCC
if (-not $iscc) {
    throw "Inno Setup 6 ISCC.exe not found. Install JRSoftware.InnoSetup."
}

Write-Host "Compiling Windows Setup wizard via $iscc..."
& $iscc "/DAppVersion=$Version" (Join-Path $RepoRoot "packaging\ptater.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC failed." }

$SetupExe = Join-Path $RepoRoot "dist\installer\P-Tater-Setup-v$Version.exe"
if (-not (Test-Path -LiteralPath $SetupExe)) {
    throw "Expected installer not found at $SetupExe"
}

$mb = [math]::Round((Get-Item $SetupExe).Length / 1MB, 1)
Write-Host "Built native Windows installer: $SetupExe ($mb MB)"
if ($mb -gt 300) {
    throw "Installer exceeds 300 MB limit ($mb MB)."
}
