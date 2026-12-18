# P-Tater

P-Tater is a local dictation app for Windows and Linux. Everything runs on your machine with no cloud services and no recording time limits. It lives in your system tray, removes filler words without rewriting what you said, and pastes the text back into the field you were typing in.

Double-tap **Right Ctrl** to start or stop dictating. Right-click the tray icon for history and settings.

## Install

### Windows

Download the latest Windows installer from the [Releases](https://github.com/jacoblockett/p-tater/releases) page.

### Linux

- **Debian and Ubuntu:** Download the `.deb` package from the [Releases](https://github.com/jacoblockett/p-tater/releases) page and install it with `sudo apt install ./p-tater_*.deb`.
- **Arch, CachyOS, Fedora, and other distros:** Install PortAudio along with `wl-clipboard` and `ydotool` on Wayland, or `xclip` and `xdotool` on X11, then follow **Building From Source** below.

On any Linux distro, grant global hotkey access once and log out and back in. Skip the second line if you are on X11:

```bash
sudo usermod -aG input "$USER"
systemctl --user enable --now ydotool
```

## Building From Source

Requires Python 3.10 or newer:

```bash
git clone https://github.com/jacoblockett/p-tater.git
cd p-tater
python3 -m venv .venv
source .venv/bin/activate
pip install .
python -m spacy download en_core_web_sm
ptater
```

### Packaging

| Target | Requirements | Command |
| --- | --- | --- |
| Windows installer | PyInstaller, Inno Setup 6 | `powershell -ExecutionPolicy Bypass -File .\packaging\build_windows_installer.ps1` |
| Debian package | Python 3.10+ | `python3 ./packaging/build_linux_deb.py` |
| Linux AppImage | PyInstaller, `appimagetool` on x86_64 Linux | `./packaging/build_linux_appimage.sh` |
