param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\P-Tater"),
    [switch]$PurgeData,
    [switch]$NoShortcuts,
    [switch]$NoRegistry,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$ResolvedInstallDir = [System.IO.Path]::GetFullPath($InstallDir)

foreach ($name in @("P-Tater", "P-TaterConsole")) {
    Get-Process -Name $name -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 350

if (-not $NoShortcuts) {
    $startMenuShortcut = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\P-Tater.lnk"
    $desktopShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "P-Tater.lnk"
    foreach ($lnk in @($startMenuShortcut, $desktopShortcut)) {
        if (Test-Path -LiteralPath $lnk) {
            Remove-Item -LiteralPath $lnk -Force -ErrorAction SilentlyContinue
        }
    }
}

if (-not $NoRegistry) {
    $runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
    if (Test-Path -LiteralPath $runKey) {
        Remove-ItemProperty -Path $runKey -Name "P-Tater" -ErrorAction SilentlyContinue
    }
    $uninstKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\P-Tater"
    if (Test-Path -LiteralPath $uninstKey) {
        Remove-Item -LiteralPath $uninstKey -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$scriptPath = if ($PSCommandPath) { [System.IO.Path]::GetFullPath($PSCommandPath) } else { "" }
$runningInsideTarget = $scriptPath -and $scriptPath.StartsWith($ResolvedInstallDir.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)

if (Test-Path -LiteralPath $ResolvedInstallDir) {
    if ($runningInsideTarget) {
        Get-ChildItem -LiteralPath $ResolvedInstallDir -Force | Where-Object {
            $_.FullName -ne $scriptPath
        } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        Start-Process -FilePath "cmd.exe" -ArgumentList "/c ping 127.0.0.1 -n 2 >nul & rmdir /s /q `"$ResolvedInstallDir`"" -WindowStyle Hidden
    }
    else {
        Remove-Item -LiteralPath $ResolvedInstallDir -Recurse -Force
    }
}

$dataDir = Join-Path $env:APPDATA "P-Tater"
if ($PurgeData -and (Test-Path -LiteralPath $dataDir)) {
    Remove-Item -LiteralPath $dataDir -Recurse -Force
}

if (-not $Quiet) {
    Write-Host "P-Tater uninstalled from $ResolvedInstallDir."
    if ($PurgeData) {
        Write-Host "Removed configuration and history at $dataDir."
    }
    elseif (Test-Path -LiteralPath $dataDir) {
        Write-Host "User config and history preserved at $dataDir (pass -PurgeData to delete)."
    }
}
