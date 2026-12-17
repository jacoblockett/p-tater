# P-Tater

P-Tater is a 100% local Windows system tray dictation application designed to capture unlimited-length speech, show a live raw preview while you talk, preserve your exact intent and tone during cleanup, and paste directly back into the exact input field you started from.

## Core Features

- **Unlimited Local Dictation:** Uses `faster-whisper` (`large-v3-turbo`) on local CUDA with continuous silence and segment chunking so recordings never hit arbitrary 2-minute or 10-minute caps.
- **Double-Tap `Right Ctrl` Toggle:** A low-level Windows keyboard hook state machine triggers only on clean double-taps, avoiding false triggers during `Right Ctrl + C` or `Right Ctrl + V` shortcuts. Configurable in Settings.
- **Fluid Monochrome Pill:** Displays a smooth animated waveform, timer, a right-anchored fading ticker showing your newest raw words on the active window's monitor, and an expandable drawer containing the untouched raw transcript.
- **Sub-50ms Purpose-Built Cleanup:** Uses `spaCy` (`en_core_web_sm`) plus Whisper word timestamps on CPU with zero extra VRAM to strip pure fillers and accidental stutters, keep similes and intentional reiterations untouched, fix split hyphens, and mark trail-offs and abrupt pivots.
- **Smart Windows UI Automation Targeting:** Captures the active window and focused UI element on start, pastes directly if focus stays put, and prompts with exact input labels if you clicked elsewhere or closed the target window.

## Setup

Run inside the `p-tater` Conda environment with `PYTHONNOUSERSITE=1` or launch `P-Tater.exe` directly after building the launcher:

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\jacob\.conda\envs\p-tater\python.exe -m ptater --download-models
C:\Users\jacob\.conda\envs\p-tater\python.exe -m ptater
```

Build the native Windows executables with `scripts/build_launcher.ps1`.
