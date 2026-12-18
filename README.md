# P-Tater

P-Tater is a local dictation app for Windows and Linux. Everything runs on your machine with no cloud services and no recording time limits. It lives in your system tray, removes filler words without rewriting what you said, and pastes the text back into the field you were typing in.

Double-tap **Right Ctrl** to start or stop dictating. Right-click the tray icon for history and settings.

## Install

### Windows

Download the latest Windows installer from the [Releases](https://github.com/jacoblockett/p-tater/releases) page.

### Linux

Download the `.deb` package from the [Releases](https://github.com/jacoblockett/p-tater/releases) page, then install it and grant global hotkey access:

```bash
sudo apt install ./p-tater_*.deb
sudo usermod -aG input "$USER"
```

Log out and back in once for global hotkeys to take effect. On Wayland, run `systemctl --user enable --now ydotool` if automatic paste is not already active.
