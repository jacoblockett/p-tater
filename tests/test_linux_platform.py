"""Tests for Linux cross-platform abstraction layer and installer script hygiene."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt

from ptater import config as config_mod
from ptater import platform_linux
from ptater.hotkey import (
    EVDEV_KEY_TO_VK,
    ChordDetector,
    DoubleTapDetector,
    evdev_code_to_key_name,
    evdev_code_to_vk,
    resolve_vk,
)
from ptater.ui import settings_dialog


def test_evdev_key_mapping_and_detector_integration():
    assert evdev_code_to_key_name(97) == "rctrl"
    assert evdev_code_to_key_name(29) == "lctrl"
    assert evdev_code_to_key_name(100) == "ralt"
    assert evdev_code_to_key_name(56) == "lalt"
    assert evdev_code_to_key_name(54) == "rshift"
    assert evdev_code_to_key_name(42) == "lshift"
    assert evdev_code_to_key_name(125) == "lwin"
    assert evdev_code_to_key_name(126) == "rwin"
    assert evdev_code_to_key_name(57) == "space"
    assert evdev_code_to_key_name(30) == "a"
    assert evdev_code_to_key_name(11) == "0"
    assert evdev_code_to_key_name(59) == "f1"
    assert evdev_code_to_key_name(194) == "f24"
    assert evdev_code_to_key_name(51) == "comma"
    assert 97 in EVDEV_KEY_TO_VK

    dt = DoubleTapDetector(resolve_vk("rctrl"), threshold_ms=380)
    rctrl_vk = evdev_code_to_vk(97)
    assert rctrl_vk is not None
    assert dt.process_event(rctrl_vk, True, 1.00) is False
    assert dt.process_event(rctrl_vk, False, 1.05) is False
    assert dt.process_event(rctrl_vk, True, 1.20) is False
    assert dt.process_event(rctrl_vk, False, 1.24) is True

    chord = ChordDetector("lctrl+lalt+space")
    assert chord.process_event(evdev_code_to_vk(29), True, 1.0) is False
    assert chord.process_event(evdev_code_to_vk(56), True, 1.1) is False
    assert chord.process_event(evdev_code_to_vk(57), True, 1.2) is True


def test_resolve_linux_qt_key_distinguishes_left_and_right_modifiers():
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Control), 105) == "rctrl"
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Control), 37) == "lctrl"
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Alt), 108) == "ralt"
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Alt), 64) == "lalt"
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Shift), 62) == "rshift"
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Shift), 50) == "lshift"
    # Fallback to Qt key when scan code is zero or unmapped
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_F9), 0) == "f9"
    assert settings_dialog.resolve_linux_qt_key(int(Qt.Key.Key_Space), 0) == "space"


def test_detect_display_server():
    assert platform_linux.detect_display_server({"XDG_SESSION_TYPE": "wayland"}) == "wayland"
    assert platform_linux.detect_display_server({"XDG_SESSION_TYPE": "x11"}) == "x11"
    assert platform_linux.detect_display_server({"WAYLAND_DISPLAY": "wayland-0"}) == "wayland"
    assert platform_linux.detect_display_server({"DISPLAY": ":0"}) == "x11"
    assert platform_linux.detect_display_server({}) == "unknown"


def test_linux_clipboard_and_paste_command_builders():
    wayland_tools = {"wl-paste", "wl-copy", "ydotool"}
    assert platform_linux.build_clipboard_read_cmd("wayland", which_fn=lambda n: n if n in wayland_tools else None) == [
        "wl-paste",
        "--no-newline",
    ]
    assert platform_linux.build_clipboard_write_cmd("wayland", which_fn=lambda n: n if n in wayland_tools else None) == [
        "wl-copy"
    ]
    assert platform_linux.build_paste_cmd("wayland", is_terminal=False, which_fn=lambda n: n if n in wayland_tools else None) == [
        "ydotool",
        "key",
        "29:1",
        "47:1",
        "47:0",
        "29:0",
    ]
    assert platform_linux.build_paste_cmd("wayland", is_terminal=True, which_fn=lambda n: n if n in wayland_tools else None) == [
        "ydotool",
        "key",
        "29:1",
        "42:1",
        "47:1",
        "47:0",
        "42:0",
        "29:0",
    ]

    wtype_only = {"wtype"}
    assert platform_linux.build_paste_cmd("wayland", is_terminal=False, which_fn=lambda n: n if n in wtype_only else None) == [
        "wtype",
        "-M",
        "ctrl",
        "-k",
        "v",
        "-m",
        "ctrl",
    ]
    assert platform_linux.build_paste_cmd("wayland", is_terminal=True, which_fn=lambda n: n if n in wtype_only else None) == [
        "wtype",
        "-M",
        "ctrl",
        "-M",
        "shift",
        "-k",
        "v",
        "-m",
        "shift",
        "-m",
        "ctrl",
    ]

    x11_xclip = {"xclip", "xdotool"}
    assert platform_linux.build_clipboard_read_cmd("x11", which_fn=lambda n: n if n in x11_xclip else None) == [
        "xclip",
        "-selection",
        "clipboard",
        "-o",
    ]
    assert platform_linux.build_clipboard_write_cmd("x11", which_fn=lambda n: n if n in x11_xclip else None) == [
        "xclip",
        "-selection",
        "clipboard",
        "-i",
    ]
    assert platform_linux.build_paste_cmd("x11", is_terminal=False, which_fn=lambda n: n if n in x11_xclip else None) == [
        "xdotool",
        "key",
        "--clearmodifiers",
        "ctrl+v",
    ]
    assert platform_linux.build_paste_cmd("x11", is_terminal=True, which_fn=lambda n: n if n in x11_xclip else None) == [
        "xdotool",
        "key",
        "--clearmodifiers",
        "ctrl+shift+v",
    ]

    x11_xsel = {"xsel"}
    assert platform_linux.build_clipboard_read_cmd("x11", which_fn=lambda n: n if n in x11_xsel else None) == [
        "xsel",
        "--clipboard",
        "--output",
    ]
    assert platform_linux.build_clipboard_write_cmd("x11", which_fn=lambda n: n if n in x11_xsel else None) == [
        "xsel",
        "--clipboard",
        "--input",
    ]


def test_paste_text_preserving_clipboard_sequence():
    writes: list[str] = []
    ran_cmds: list[list[str]] = []

    def fake_read() -> str:
        return "previous clipboard"

    def fake_write(val: str) -> bool:
        writes.append(val)
        return True

    def fake_run(cmd, **_kwargs):
        ran_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0)

    ok = platform_linux.paste_text_preserving_clipboard(
        "dictated text",
        is_terminal=False,
        read_clip_fn=fake_read,
        write_clip_fn=fake_write,
        run_fn=fake_run,
        which_fn=lambda n: n if n == "xdotool" else None,
        env={"XDG_SESSION_TYPE": "x11"},
        sleep_fn=lambda _s: None,
    )
    assert ok is True
    assert writes == ["dictated text", "previous clipboard"]
    assert ran_cmds == [["xdotool", "key", "--clearmodifiers", "ctrl+v"]]


def test_linux_xdg_config_and_autostart(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(config_mod.sys, "platform", "linux", raising=False)
    app_dir = config_mod.get_app_data_dir()
    assert app_dir == tmp_path / "p-tater"
    assert app_dir.is_dir()

    monkeypatch.setattr(settings_dialog.sys, "platform", "linux", raising=False)
    settings_dialog.set_autostart(True, tmp_path)
    desktop = tmp_path / "autostart" / "p-tater.desktop"
    assert desktop.is_file()
    content = desktop.read_text(encoding="utf-8")
    assert "Type=Application" in content
    assert "Name=P-Tater" in content
    assert "X-GNOME-Autostart-enabled=true" in content

    settings_dialog.set_autostart(False, tmp_path)
    assert not desktop.exists()


def test_linux_shell_scripts_use_lf_only():
    repo_root = Path(__file__).resolve().parent.parent
    for rel in ("scripts/install_linux.sh", "scripts/uninstall_linux.sh"):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.startswith(b"#!/usr/bin/env bash\n")
