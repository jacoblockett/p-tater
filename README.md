# P-Tater

P-Tater is a 100% local system tray dictation application for Windows and Linux. It captures unlimited speech, displays a live raw preview while you talk, preserves your exact intent and tone during cleanup, and pastes cleanly back into your target input.

## Core Features

- **Unlimited Local Dictation:** Runs `faster-whisper` with `large-v3-turbo` on local CUDA or CPU using continuous silence and segment chunking with no arbitrary duration limits.
- **Flexible Global Hotkey:** Supports Double Tap, Single Key, and up to 3-key Chord modes using left or right modifier detection via a low-level Windows hook or Linux `evdev`. Default hotkey is double-tap `Right Ctrl`.
- **Fluid Monochrome Overlay:** Shows a live spinning voice-reactive waveform ring, duration timer, scrolling live preview on the active monitor, and an expandable drawer with the untouched raw transcript.
- **Sub-50ms Verbatim Cleanup:** Uses `spaCy` with `en_core_web_sm` and word timestamps on CPU with zero extra VRAM to remove pure fillers and stutters while preserving intentional repetition, similes, and tone.
- **Local Neural Noise Cancellation:** Includes CPU streaming DeepFilterNet3 denoiser levels for Off, Low, Medium, and High.
- **Smart Target Delivery:** Remembers your focused input field on Windows via UI Automation and supports Wayland and X11 clipboard-preserving paste on Linux.

## Standard Installation

### Windows

Double-click `install.bat` or run the PowerShell installer from a terminal:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```

This installs P-Tater to the standard per-user location `%LOCALAPPDATA%\Programs\P-Tater`, creates an isolated virtual environment, downloads required models, adds a Start Menu shortcut, and registers P-Tater in Windows Installed Apps.

To uninstall on Windows, use **Installed Apps** in Windows Settings, double-click `uninstall.bat`, or run:

```powershell
powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\Programs\P-Tater\uninstall.ps1"
```

Pass `-PurgeData` to also remove configuration and transcript history in `%APPDATA%\P-Tater`.

### Linux

First install the desktop audio, clipboard, and paste utilities for your distribution:

```bash
# Ubuntu / Debian
sudo apt install python3-venv libportaudio2 xclip xdotool wl-clipboard ydotool

# Fedora
sudo dnf install portaudio xclip xdotool wl-clipboard ydotool

# Arch Linux
sudo pacman -S portaudio xclip xdotool wl-clipboard ydotool
```

Then run the installer:

```bash
chmod +x ./scripts/install_linux.sh
./scripts/install_linux.sh --setup-udev
```

If you used `--setup-udev`, log out and back in once so `input` group permissions take effect for global hotkeys and `ydotool` paste. P-Tater installs into `~/.local/share/p-tater`, adds `~/.local/bin/p-tater`, and registers a desktop application entry and icon.

To uninstall on Linux:

```bash
~/.local/share/p-tater/uninstall.sh
```

Pass `--purge-data` to also delete configuration and history in `~/.config/p-tater`.

## Developer Setup

On Windows inside the `p-tater` Conda environment:

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\jacob\.conda\envs\p-tater\python.exe -m ptater --check-env
C:\Users\jacob\.conda\envs\p-tater\python.exe -m ptater
```

Run tests:

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\jacob\.conda\envs\p-tater\python.exe -m pytest -v
```

Rebuild `P-Tater.exe` and `P-TaterConsole.exe` with `scripts/build_launcher.ps1`.
