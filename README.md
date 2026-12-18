# P-Tater

P-Tater is a 100% local system tray dictation app for Windows and Linux. Speak for as long as you want, watch a live raw preview while you talk, clean up filler words without changing your phrasing or tone, and paste directly back into the text field where you started.

## What It Does

- **Unlimited Local Dictation:** Streams audio continuously to local `faster-whisper` (`large-v3-turbo`) on CUDA or CPU with no arbitrary time caps.
- **Custom Global Hotkey:** Default is double-tap `Right Ctrl`, configurable in Settings to Double Tap, Single Key, or up to a 3-key Chord with left and right modifier distinction.
- **Minimal Floating Overlay:** Displays a voice-reactive waveform ring, timer, live scrolling transcript on the active monitor, and an expandable raw text drawer.
- **Fast Verbatim Cleanup:** Uses `spaCy` (`en_core_web_sm`) and word timestamps on CPU in under 50ms to remove fillers and stutters while preserving your wording, similes, and intentional repetition.
- **Local Noise Cancellation:** Uses DeepFilterNet3 on CPU with selectable Off, Low, Medium, and High levels to suppress fan and background noise.
- **Smart Delivery:** Puts text back into your starting window via Windows UI Automation or X11/Wayland clipboard-preserving paste, and prompts clearly if focus moved or the target closed.

## Simple Installation

### Windows

1. Download `P-Tater-v0.1.0-windows-x64.zip` from the [GitHub Releases page](https://github.com/jacoblockett/p-tater/releases) and extract it, or clone this repository:

```powershell
git clone https://github.com/jacoblockett/p-tater.git
cd p-tater
```

2. Double-click `install.bat`, or run in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```

P-Tater installs per-user into `%LOCALAPPDATA%\Programs\P-Tater`, creates a Start Menu shortcut, downloads models, and registers in Windows Installed Apps.

To uninstall, use **Installed Apps** in Windows Settings, run `uninstall.bat`, or run:

```powershell
powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\Programs\P-Tater\uninstall.ps1"
```

Pass `-PurgeData` to also remove config and transcript history in `%APPDATA%\P-Tater`.

### Linux

1. Install desktop audio, clipboard, and paste packages for your distro:

```bash
# Ubuntu / Debian
sudo apt install python3-venv libportaudio2 xclip xdotool wl-clipboard ydotool

# Fedora
sudo dnf install portaudio xclip xdotool wl-clipboard ydotool

# Arch Linux
sudo pacman -S portaudio xclip xdotool wl-clipboard ydotool
```

2. Download `p-tater-v0.1.0-linux.tar.gz` from the [GitHub Releases page](https://github.com/jacoblockett/p-tater/releases) and extract it, or clone this repository:

```bash
git clone https://github.com/jacoblockett/p-tater.git
cd p-tater
```

3. Run the installer:

```bash
chmod +x ./scripts/install_linux.sh
./scripts/install_linux.sh --setup-udev
```

4. Log out and back in once so `input` group permissions take effect for global hotkeys. If your Wayland desktop does not start `ydotoold` automatically, enable it with:

```bash
systemctl --user enable --now ydotool
```

P-Tater installs into `~/.local/share/p-tater`, adds `~/.local/bin/p-tater`, and installs a desktop entry and icon.

To uninstall on Linux:

```bash
~/.local/share/p-tater/uninstall.sh
```

Pass `--purge-data` to also delete configuration and history in `~/.config/p-tater`.

## Developer Setup

On Windows inside the `p-tater` Conda environment:

```powershell
$env:PYTHONNOUSERSITE = "1"
python -m ptater --check-env
python -m ptater
python -m pytest -v
```

Rebuild `P-Tater.exe` and `P-TaterConsole.exe` with `scripts/build_launcher.ps1`.
