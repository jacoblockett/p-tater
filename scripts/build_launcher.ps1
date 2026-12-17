$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$RcFile = Join-Path $Root "launcher\ptater.rc"
$CFile = Join-Path $Root "launcher\ptater_launcher.c"
$ResObj = Join-Path $Root "launcher\ptater_res.o"
$GuiExe = Join-Path $Root "P-Tater.exe"
$ConsoleExe = Join-Path $Root "P-TaterConsole.exe"

Push-Location (Join-Path $Root "launcher")
try {
    & windres $RcFile -O coff -o $ResObj
    if ($LASTEXITCODE -ne 0) { throw "windres failed" }

    & gcc -O2 -Wall -Wextra -mwindows $CFile $ResObj -o $GuiExe -lshell32
    if ($LASTEXITCODE -ne 0) { throw "gcc GUI build failed" }

    & gcc -O2 -Wall -Wextra -DPTATER_CONSOLE $CFile $ResObj -o $ConsoleExe -lshell32
    if ($LASTEXITCODE -ne 0) { throw "gcc Console build failed" }
}
finally {
    if (Test-Path $ResObj) { Remove-Item -Force $ResObj }
    Pop-Location
}

Write-Host "Built $GuiExe and $ConsoleExe"
