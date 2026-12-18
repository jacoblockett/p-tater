# P-Tater

P-Tater is a 100% local system tray dictation app for Windows and Linux. Speak as long as you want without arbitrary recording limits, watch a live preview as you talk, remove filler words without rewriting your tone or phrasing, and paste directly back into the input field where you started.

## What It Does

- **Unlimited Local Dictation:** Streams microphone audio into local `faster-whisper` (`large-v3-turbo`) on CUDA or CPU with continuous chunking and no 2-minute or 10-minute cutoffs.
- **Configurable Global Hotkey:** Double-tap `Right Ctrl` by default, or configure Double Tap, Single Key, or up to a 3-key Chord in Settings with accurate left and right modifier detection.
- **Floating Monochrome Overlay:** Displays a voice-reactive waveform ring around the potato icon, elapsed timer, live scrolling raw transcript on the active monitor, and an expandable raw transcript drawer.
- **Sub-50ms Verbatim Cleanup:** Uses `spaCy` (`en_core_web_sm`) and Whisper word timestamps on CPU with zero extra VRAM to strip pure fillers and accidental stutters while keeping intentional repetition and similes untouched.
- **Local Noise Cancellation:** Uses DeepFilterNet3 on CPU with selectable Off, Low, Medium, and High levels.
- **Smart Target Delivery:** Returns text cleanly to the original input via Windows UI Automation or X11/Wayland clipboard-preserving paste, and prompts with target cards if focus switched or the starting window closed.

## Installation

### Windows

Download `P-Tater-Setup-v0.1.0.exe` from the [GitHub Releases page](https://github.com/jacoblockett/p-tater/releases) and double-click to install. No Python or Conda setup is needed, and the installer is under 100 MB.

- Installs cleanly into `%LOCALAPPDATA%\Programs\P-Tater` with a Start Menu entry and optional desktop and startup tasks.
- If an NVIDIA GPU is present, P-Tater automatically fetches the verified CUDA runtime libraries on first run and falls back cleanly to CPU on machines without NVIDIA GPUs.
- Uninstall anytime from **Installed Apps** in Windows Settings or **Uninstall P-Tater** in the Start Menu.

### Linux (Debian / Ubuntu / Mint / Pop!_OS)

Download `p-tater_0.1.0_all.deb` from the [GitHub Releases page](https://github.com/jacoblockett/p-tater/releases) and open it in your Software app or install from a terminal:

```bash
sudo apt install ./p-tater_0.1.0_all.deb
```

Two one-time Linux notes:

1. Global hotkeys require membership in the `input` group so P-Tater can listen to keyboard events across X11 and Wayland:

```bash
sudo usermod -aG input "$USER"
```

Log out and back in once after running that command.

2. If your Wayland desktop does not start `ydotoold` automatically, enable it for automatic paste:

```bash
systemctl --user enable --now ydotool
```

Uninstall anytime from your Software app or with `sudo apt remove p-tater`.

### Other Linux Distributions

Use [packaging/build_linux_appimage.sh](packaging/build_linux_appimage.sh) on an x86_64 Linux machine with `appimagetool` to build a standalone `P-Tater-0.1.0-x86_64.AppImage`.

## Building From Source

### Windows Setup Installer

Requires PyInstaller and Inno Setup 6:

```powershell
powershell -ExecutionPolicy Bypass -File .\packaging\build_windows_installer.ps1
```

### Debian Package

```powershell
python .\packaging\build_linux_deb.py
```

### Development Tests

```powershell
$env:PYTHONNOUSERSITE = "1"
python -m pytest -v
```
