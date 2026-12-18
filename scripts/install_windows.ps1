param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\P-Tater"),
    [string]$PythonExe = "",
    [switch]$ReusePythonEnv,
    [switch]$SkipModels,
    [switch]$CreateDesktopShortcut,
    [switch]$StartWithWindows,
    [switch]$NoShortcuts,
    [switch]$NoRegistry
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedInstallDir = [System.IO.Path]::GetFullPath($InstallDir)
$env:PYTHONNOUSERSITE = "1"

function Stop-PTaterProcesses {
    $names = @("P-Tater", "P-TaterConsole")
    foreach ($name in $names) {
        Get-Process -Name $name -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 350
}

function Find-SystemPython {
    param([string]$ExplicitPath)

    if ($ExplicitPath -and (Test-Path -LiteralPath $ExplicitPath)) {
        return (Resolve-Path -LiteralPath $ExplicitPath).Path
    }

    $candidates = @(
        @("py", "-3.12"),
        @("py", "-3.11"),
        @("py", "-3.10"),
        @("python"),
        @("python3")
    )

    foreach ($cand in $candidates) {
        $cmdName = $cand[0]
        $extraArgs = if ($cand.Count -gt 1) { $cand[1..($cand.Count - 1)] } else { @() }
        $found = Get-Command $cmdName -ErrorAction SilentlyContinue
        if (-not $found) { continue }
        try {
            $exePath = & $cmdName @extraArgs -c "import sys; print(sys.executable if sys.version_info >= (3, 10) else '')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exePath -and (Test-Path -LiteralPath $exePath.Trim())) {
                return $exePath.Trim()
            }
        }
        catch {
            continue
        }
    }

    throw "Python 3.10 or newer was not found. Install Python 3.12 from python.org or pass -PythonExe."
}

function New-Shortcut {
    param(
        [string]$ShortcutPath,
        [string]$TargetPath,
        [string]$Arguments,
        [string]$WorkingDirectory,
        [string]$IconLocation
    )
    $parent = Split-Path -Parent $ShortcutPath
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $shell = New-Object -ComObject WScript.Shell
    $sc = $shell.CreateShortcut($ShortcutPath)
    $sc.TargetPath = $TargetPath
    if ($Arguments) {
        $sc.Arguments = $Arguments
    }
    $sc.WorkingDirectory = $WorkingDirectory
    if ($IconLocation -and (Test-Path -LiteralPath $IconLocation)) {
        $sc.IconLocation = $IconLocation
    }
    $sc.Save()
}

Write-Host "Installing P-Tater to $ResolvedInstallDir..."
Stop-PTaterProcesses

New-Item -ItemType Directory -Path $ResolvedInstallDir -Force | Out-Null

$ResolvedRepoRoot = [System.IO.Path]::GetFullPath($RepoRoot).TrimEnd('\')
$SameDir = $ResolvedInstallDir.TrimEnd('\').Equals($ResolvedRepoRoot, [System.StringComparison]::OrdinalIgnoreCase)

# Copy application source, assets, launcher sources, metadata, and uninstaller
if (-not $SameDir) {
    foreach ($dirName in @("ptater", "assets", "launcher")) {
        $srcDir = Join-Path $RepoRoot $dirName
        $dstDir = Join-Path $ResolvedInstallDir $dirName
        if (Test-Path -LiteralPath $dstDir) {
            Remove-Item -LiteralPath $dstDir -Recurse -Force
        }
        Copy-Item -LiteralPath $srcDir -Destination $dstDir -Recurse -Force
    }

    foreach ($fileName in @("pyproject.toml", "README.md")) {
        $srcFile = Join-Path $RepoRoot $fileName
        if (Test-Path -LiteralPath $srcFile) {
            Copy-Item -LiteralPath $srcFile -Destination (Join-Path $ResolvedInstallDir $fileName) -Force
        }
    }

    Copy-Item -LiteralPath (Join-Path $RepoRoot "scripts\uninstall_windows.ps1") -Destination (Join-Path $ResolvedInstallDir "uninstall.ps1") -Force
    if (Test-Path -LiteralPath (Join-Path $RepoRoot "uninstall.bat")) {
        Copy-Item -LiteralPath (Join-Path $RepoRoot "uninstall.bat") -Destination (Join-Path $ResolvedInstallDir "uninstall.bat") -Force
    }
}

# Copy or build native .exe launchers
$guiExeSrc = Join-Path $RepoRoot "P-Tater.exe"
$conExeSrc = Join-Path $RepoRoot "P-TaterConsole.exe"
if (-not ((Test-Path -LiteralPath $guiExeSrc) -and (Test-Path -LiteralPath $conExeSrc))) {
    if ((Get-Command gcc -ErrorAction SilentlyContinue) -and (Get-Command windres -ErrorAction SilentlyContinue)) {
        Write-Host "Building native Windows launchers..."
        & (Join-Path $RepoRoot "scripts\build_launcher.ps1")
    }
}
if (-not $SameDir) {
    if (Test-Path -LiteralPath $guiExeSrc) {
        Copy-Item -LiteralPath $guiExeSrc -Destination (Join-Path $ResolvedInstallDir "P-Tater.exe") -Force
    }
    if (Test-Path -LiteralPath $conExeSrc) {
        Copy-Item -LiteralPath $conExeSrc -Destination (Join-Path $ResolvedInstallDir "P-TaterConsole.exe") -Force
    }
}

# Configure Python environment
$resolvedPython = ""
if ($ReusePythonEnv -and $PythonExe) {
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        throw "Specified Python executable does not exist: $PythonExe"
    }
    $resolvedPython = (Resolve-Path -LiteralPath $PythonExe).Path
    Write-Host "Reusing existing Python environment: $resolvedPython"
}
else {
    $basePython = Find-SystemPython -ExplicitPath $PythonExe
    $venvDir = Join-Path $ResolvedInstallDir ".venv"
    $venvPython = Join-Path $venvDir "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Write-Host "Creating isolated virtual environment in $venvDir..."
        & $basePython -m venv $venvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create Python virtual environment." }
    }

    $resolvedPython = $venvPython
    Write-Host "Installing dependencies into virtual environment..."
    & $resolvedPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

    $hasNvidiaGpu = $false
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi | Out-Null
        if ($LASTEXITCODE -eq 0) { $hasNvidiaGpu = $true }
    }

    if ($hasNvidiaGpu) {
        Write-Host "NVIDIA GPU detected. Installing PyTorch with CUDA 12.6..."
        & $resolvedPython -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    }
    else {
        Write-Host "No NVIDIA GPU detected via nvidia-smi. Installing CPU PyTorch..."
        & $resolvedPython -m pip install torch
    }
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }

    Push-Location $ResolvedInstallDir
    try {
        & $resolvedPython -m pip install -e .
        if ($LASTEXITCODE -ne 0) { throw "P-Tater package installation failed." }
    }
    finally {
        Pop-Location
    }

    Write-Host "Installing spaCy English language model..."
    & $resolvedPython -m spacy download en_core_web_sm
    if ($LASTEXITCODE -ne 0) { throw "spaCy model download failed." }
}

Set-Content -LiteralPath (Join-Path $ResolvedInstallDir "python_path.txt") -Value $resolvedPython -Encoding UTF8

if (-not $SkipModels) {
    Write-Host "Pre-downloading Whisper and DeepFilterNet3 models..."
    Push-Location $ResolvedInstallDir
    try {
        & $resolvedPython -m ptater --download-models
        if ($LASTEXITCODE -ne 0) { throw "Model verification failed." }
    }
    finally {
        Pop-Location
    }
}

$installedGuiExe = Join-Path $ResolvedInstallDir "P-Tater.exe"
$iconPath = Join-Path $ResolvedInstallDir "assets\potato.ico"
if (Test-Path -LiteralPath $installedGuiExe) {
    $launchTarget = $installedGuiExe
    $launchArgs = ""
}
else {
    $pyw = Join-Path (Split-Path -Parent $resolvedPython) "pythonw.exe"
    $launchTarget = if (Test-Path -LiteralPath $pyw) { $pyw } else { $resolvedPython }
    $launchArgs = "-m ptater"
}

if (-not $NoShortcuts) {
    $startMenuShortcut = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\P-Tater.lnk"
    New-Shortcut -ShortcutPath $startMenuShortcut -TargetPath $launchTarget -Arguments $launchArgs -WorkingDirectory $ResolvedInstallDir -IconLocation $iconPath
    if ($CreateDesktopShortcut) {
        $desktopDir = [Environment]::GetFolderPath("Desktop")
        $desktopShortcut = Join-Path $desktopDir "P-Tater.lnk"
        New-Shortcut -ShortcutPath $desktopShortcut -TargetPath $launchTarget -Arguments $launchArgs -WorkingDirectory $ResolvedInstallDir -IconLocation $iconPath
    }
}

if (-not $NoRegistry) {
    $uninstKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\P-Tater"
    New-Item -Path $uninstKey -Force | Out-Null
    $uninstScript = Join-Path $ResolvedInstallDir "uninstall.ps1"
    $uninstCmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$uninstScript`""
    Set-ItemProperty -Path $uninstKey -Name "DisplayName" -Value "P-Tater"
    Set-ItemProperty -Path $uninstKey -Name "DisplayVersion" -Value "0.1.0"
    Set-ItemProperty -Path $uninstKey -Name "Publisher" -Value "P-Tater"
    Set-ItemProperty -Path $uninstKey -Name "InstallLocation" -Value $ResolvedInstallDir
    Set-ItemProperty -Path $uninstKey -Name "DisplayIcon" -Value $iconPath
    Set-ItemProperty -Path $uninstKey -Name "UninstallString" -Value $uninstCmd
    Set-ItemProperty -Path $uninstKey -Name "NoModify" -Value 1 -Type DWord
    Set-ItemProperty -Path $uninstKey -Name "NoRepair" -Value 1 -Type DWord

    if ($StartWithWindows) {
        $runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
        $runValue = if ($launchArgs) { "`"$launchTarget`" $launchArgs" } else { "`"$launchTarget`"" }
        New-Item -Path $runKey -Force | Out-Null
        Set-ItemProperty -Path $runKey -Name "P-Tater" -Value $runValue
    }
}

Write-Host ""
Write-Host "P-Tater installed successfully."
Write-Host "  Location : $ResolvedInstallDir"
Write-Host "  Launch   : $launchTarget"
Write-Host "  Uninstall: powershell -ExecutionPolicy Bypass -File `"$ResolvedInstallDir\uninstall.ps1`""
