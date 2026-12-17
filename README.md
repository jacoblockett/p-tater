# P-Tater

P-Tater is a 100% local Windows system tray dictation application designed to capture unlimited-length speech, show a live raw preview while you talk, preserve your exact intent and tone during cleanup, and paste directly back into the exact input field you started from.

## Core Features

- **Unlimited Local Dictation:** Uses `faster-whisper` (`large-v3-turbo`) on local CUDA with continuous silence and segment chunking so recordings never hit arbitrary 2-minute or 10-minute caps.
- **Double-Tap `Right Ctrl` Toggle:** A low-level Windows keyboard hook state machine triggers only on clean double-taps, avoiding false triggers during `Right Ctrl + C` or `Right Ctrl + V` shortcuts. Configurable in Settings.
- **Non-Focus-Stealing Floating Pill:** Displays a pulsing indicator, live mic meter, elapsed timer, a single-line rolling ticker of your last ~10 raw words, and a dropdown drawer containing the untouched raw transcript.
- **Verbatim-Preserving Stage 2 Cleanup:** Uses `Qwen/Qwen3-4B-Instruct-2507` natively in PyTorch CUDA behind a programmatic word-diff guardrail that blocks synonym swaps, invented words, and multi-word condensation while cutting pure fillers, fixing pause punctuation, marking trail-offs with `...`, and marking abrupt cut-offs with an em dash.
- **Smart Windows UI Automation Targeting:** Captures the active window and focused UI element on start, pastes directly if focus stays put, and asks with exact input labels if you clicked elsewhere or closed the target window.

## Setup

Run inside the `p-tater` Conda environment with `PYTHONNOUSERSITE=1` or launch `P-Tater.exe` directly after building the launcher:

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\jacob\.conda\envs\p-tater\python.exe -m ptater --download-models
C:\Users\jacob\.conda\envs\p-tater\python.exe -m ptater
```

Build the native Windows executables with `scripts/build_launcher.ps1`.
