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
        "--type",
        "text/plain",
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
    raw = (repo_root / "packaging" / "build_linux_appimage.sh").read_bytes()
    assert b"\r" not in raw, "CR byte found in packaging/build_linux_appimage.sh"
    assert raw.startswith(b"#!/usr/bin/env bash\n")


def test_deb_package_builder_produces_valid_archive(tmp_path):
    import importlib.util
    import io
    import tarfile

    repo_root = Path(__file__).resolve().parent.parent
    mod_path = repo_root / "packaging" / "build_linux_deb.py"
    spec = importlib.util.spec_from_file_location("ptater_build_linux_deb", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    deb_path = mod.build_deb(repo_root=repo_root, output_path=tmp_path / "p-tater_0.1.0_all.deb")
    raw = deb_path.read_bytes()
    assert raw.startswith(b"!<arch>\n")

    # Parse ar members
    pos = 8
    members: dict[str, bytes] = {}
    while pos < len(raw):
        hdr = raw[pos:pos + 60]
        assert len(hdr) == 60
        name = hdr[:16].decode("ascii").strip()
        size = int(hdr[48:58].decode("ascii").strip())
        pos += 60
        payload = raw[pos:pos + size]
        members[name] = payload
        pos += size + (size % 2)

    assert list(members.keys()) == ["debian-binary", "control.tar.gz", "data.tar.gz"]
    assert members["debian-binary"] == b"2.0\n"

    with tarfile.open(fileobj=io.BytesIO(members["control.tar.gz"]), mode="r:gz") as ctf:
        cnames = ctf.getnames()
        assert "./control" in cnames
        for script_name in ("./postinst", "./postrm"):
            assert script_name in cnames
            info = ctf.getmember(script_name)
            assert (info.mode & 0o777) == 0o755
            content = ctf.extractfile(info).read()
            assert b"\r" not in content

    with tarfile.open(fileobj=io.BytesIO(members["data.tar.gz"]), mode="r:gz") as dtf:
        dnames = set(dtf.getnames())
        assert "./usr/bin/p-tater" in dnames
        assert "./usr/share/applications/p-tater.desktop" in dnames
        assert "./usr/share/icons/hicolor/256x256/apps/p-tater.png" in dnames
        assert "./etc/udev/rules.d/80-p-tater-uinput.rules" in dnames
        assert "./opt/p-tater/pyproject.toml" in dnames
        assert "./opt/p-tater/ptater/__main__.py" in dnames


def test_frozen_assets_dir_and_autostart(monkeypatch, tmp_path):
    from ptater import app as app_mod

    frozen_assets = tmp_path / "bundle_assets"
    frozen_assets.mkdir()
    monkeypatch.setattr(app_mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(app_mod.sys, "_MEIPASS", str(tmp_path), raising=False)
    frozen_assets.rename(tmp_path / "assets")
    assert app_mod._assets_dir() == tmp_path / "assets"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(settings_dialog.sys, "platform", "linux", raising=False)
    monkeypatch.setattr(settings_dialog.sys, "frozen", True, raising=False)
    monkeypatch.setattr(settings_dialog.sys, "executable", "/opt/p-tater/P-Tater", raising=False)
    settings_dialog.set_autostart(True, tmp_path)
    desktop = (tmp_path / "autostart" / "p-tater.desktop").read_text(encoding="utf-8")
    assert "Exec=/opt/p-tater/P-Tater" in desktop
    settings_dialog.set_autostart(False, tmp_path)
    assert not (tmp_path / "autostart" / "p-tater.desktop").exists()


def test_wayland_paste_cmds_ordering_and_runtime_fallback():
    tools = {"ydotool", "wtype", "xdotool"}
    cmds = platform_linux.build_paste_cmds(
        "wayland",
        is_terminal=False,
        which_fn=lambda n: n if n in tools else None,
        env={"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0"},
    )
    assert [c[0] for c in cmds] == ["ydotool", "wtype", "xdotool"]

    ran: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        ran.append(list(cmd))
        return SimpleNamespace(returncode=1 if cmd[0] == "ydotool" else 0)

    ok = platform_linux.paste_text_preserving_clipboard(
        "hello",
        is_terminal=False,
        read_clip_fn=lambda: "old",
        write_clip_fn=lambda _val: True,
        run_fn=fake_run,
        which_fn=lambda n: n if n in tools else None,
        env={"XDG_SESSION_TYPE": "wayland"},
        sleep_fn=lambda _s: None,
    )
    assert ok is True
    assert [c[0] for c in ran] == ["ydotool", "wtype"]


def test_linux_cuda_preload_loads_bundled_shared_libs(monkeypatch, tmp_path):
    from ptater import cuda_env

    cublas_dir = tmp_path / "nvidia" / "cublas" / "lib"
    cublas_dir.mkdir(parents=True)
    lib_file = cublas_dir / "libcublas.so.12"
    lib_file.write_bytes(b"")

    loaded_calls: list[tuple[str, int]] = []

    def fake_cdll(path_str: str, mode: int = 0):
        loaded_calls.append((path_str, mode))
        return SimpleNamespace(path=path_str, mode=mode)

    monkeypatch.setattr(cuda_env, "_CONFIGURED", False)
    monkeypatch.setattr(cuda_env, "_DLL_HANDLES", [])
    monkeypatch.setattr(cuda_env, "_candidate_site_packages", lambda: [tmp_path])
    monkeypatch.setattr(cuda_env.sys, "platform", "linux", raising=False)
    monkeypatch.setattr(cuda_env.ctypes, "CDLL", fake_cdll)

    loaded = cuda_env.configure_cuda_dlls()
    assert loaded == [lib_file]
    assert len(loaded_calls) == 1
    assert loaded_calls[0][0] == str(lib_file)
    assert loaded_calls[0][1] == getattr(cuda_env.ctypes, "RTLD_GLOBAL", 0x100)


def test_linux_evdev_loop_survives_blocking_io_error(monkeypatch):
    import select
    import sys
    from ptater.hotkey import GlobalHotkeyListener

    triggered: list[int] = []
    listener = GlobalHotkeyListener("double_tap", "rctrl", 380, on_trigger=lambda: triggered.append(1))

    poll_step = {"count": 0}
    closed = {"flag": False}

    class FakeDev:
        name = "USB Keyboard"

        def capabilities(self, verbose=False):
            del verbose
            return {1: [29, 97, 30]}

        def read(self):
            poll_step["count"] += 1
            step = poll_step["count"]
            if step == 1:
                raise BlockingIOError("EAGAIN")
            if step == 2:
                return [
                    SimpleNamespace(type=1, code=97, value=1),
                    SimpleNamespace(type=1, code=97, value=0),
                ]
            if step == 3:
                return [
                    SimpleNamespace(type=1, code=97, value=1),
                    SimpleNamespace(type=1, code=97, value=0),
                ]
            listener._stop_event.set()
            return []

        def close(self):
            closed["flag"] = True

    fake_dev = FakeDev()
    fake_evdev = SimpleNamespace(
        list_devices=lambda: ["/dev/input/event0"],
        InputDevice=lambda _p: fake_dev,
    )
    monkeypatch.setitem(sys.modules, "evdev", fake_evdev)
    monkeypatch.setattr(select, "select", lambda r, w, x, _t: (list(r), [], []))

    listener._run_linux_evdev_loop()
    assert listener.last_error is None
    assert len(triggered) == 1
    assert closed["flag"] is True


def test_select_wheel_from_pypi_meta_picks_platform_and_skips_yanked():
    from ptater.cuda_env import select_wheel_from_pypi_meta

    meta = {
        "urls": [
            {
                "packagetype": "bdist_wheel",
                "filename": "nvidia_cublas_cu12-12.9-py3-none-win_amd64.whl",
                "yanked": True,
                "url": "https://example.invalid/yanked.whl",
                "digests": {"sha256": "0" * 64},
            },
            {
                "packagetype": "bdist_wheel",
                "filename": "nvidia_cublas_cu12-12.8-py3-none-win_amd64.whl",
                "yanked": False,
                "url": "https://example.invalid/win.whl",
                "digests": {"sha256": "a" * 64},
            },
            {
                "packagetype": "bdist_wheel",
                "filename": "nvidia_cublas_cu12-12.8-py3-none-manylinux_2_27_x86_64.whl",
                "yanked": False,
                "url": "https://example.invalid/linux.whl",
                "digests": {"sha256": "b" * 64},
            },
        ]
    }
    assert select_wheel_from_pypi_meta(meta, platform_tag="win_amd64") == (
        "https://example.invalid/win.whl",
        "a" * 64,
    )
    assert select_wheel_from_pypi_meta(meta, platform_tag="manylinux_x86_64") == (
        "https://example.invalid/linux.whl",
        "b" * 64,
    )


def test_download_and_extract_cuda_wheel_verifies_sha256(tmp_path):
    import hashlib
    import io
    import zipfile
    import pytest
    from ptater.cuda_env import download_and_extract_cuda_wheel

    wheel_buf = io.BytesIO()
    with zipfile.ZipFile(wheel_buf, "w") as zf:
        zf.writestr("nvidia/cublas/bin/cublas64_12.dll", b"cublas-bytes")
        zf.writestr("nvidia/cublas/bin/unrelated.txt", b"ignore-me")
    wheel_bytes = wheel_buf.getvalue()
    valid_sha = hashlib.sha256(wheel_bytes).hexdigest()

    meta = {
        "urls": [
            {
                "packagetype": "bdist_wheel",
                "filename": "nvidia_cublas_cu12-12.8-py3-none-win_amd64.whl",
                "yanked": False,
                "url": "https://example.invalid/cublas.whl",
                "digests": {"sha256": valid_sha},
            }
        ]
    }

    dest = tmp_path / "cuda"
    extracted = download_and_extract_cuda_wheel(
        "nvidia-cublas-cu12",
        ("cublas64_12.dll",),
        dest,
        platform_tag="win_amd64",
        fetch_json_fn=lambda _u: meta,
        download_fn=lambda _u, p: p.write_bytes(wheel_bytes),
    )
    assert extracted == [dest / "cublas64_12.dll"]
    assert (dest / "cublas64_12.dll").read_bytes() == b"cublas-bytes"
    assert not (dest / "unrelated.txt").exists()

    bad_meta = {
        "urls": [
            {
                "packagetype": "bdist_wheel",
                "filename": "nvidia_cublas_cu12-12.8-py3-none-win_amd64.whl",
                "yanked": False,
                "url": "https://example.invalid/cublas.whl",
                "digests": {"sha256": "f" * 64},
            }
        ]
    }
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download_and_extract_cuda_wheel(
            "nvidia-cublas-cu12",
            ("cublas64_12.dll",),
            dest,
            platform_tag="win_amd64",
            fetch_json_fn=lambda _u: bad_meta,
            download_fn=lambda _u, p: p.write_bytes(wheel_bytes),
        )


def test_ensure_cuda_runtime_returns_false_without_nvidia_gpu(monkeypatch):
    from ptater import cuda_env

    monkeypatch.setattr(cuda_env, "configure_cuda_dlls", lambda **_kw: [])
    monkeypatch.setattr(cuda_env, "_has_cuda_device", lambda: False)
    called = {"dl": False}
    monkeypatch.setattr(
        cuda_env,
        "download_and_extract_cuda_wheel",
        lambda *_a, **_kw: called.update(dl=True) or [],
    )
    assert cuda_env.ensure_cuda_runtime() is False
    assert called["dl"] is False


def test_ydotoold_stale_file_ignored_and_wayland_compositor_probe(monkeypatch, tmp_path):
    stale_sock = tmp_path / ".ydotool_socket"
    stale_sock.write_text("stale", encoding="utf-8")
    monkeypatch.setattr(platform_linux.shutil, "which", lambda _n: None)
    assert platform_linux.is_ydotoold_running(env={"YDOTOOL_SOCKET": str(stale_sock)}) is False

    # Wayland Hyprland probe extracts terminal process name
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "test-sig")
    monkeypatch.setattr(platform_linux.shutil, "which", lambda n: "/usr/bin/hyprctl" if n == "hyprctl" else None)
    monkeypatch.setattr(
        platform_linux.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout='{"class": "kitty", "title": "bash"}'),
    )
    from ptater.targeting import TERMINAL_PROCESSES, TargetSnapshot, friendly_app_name

    snap = platform_linux.capture_focused_target(TargetSnapshot, friendly_app_name, TERMINAL_PROCESSES)
    assert snap.process_name == "kitty"
    assert snap.process_name.lower() in TERMINAL_PROCESSES

    # X11 get_monitor_work_rect uses window rect monitor instead of cursor when available
    monkeypatch.setattr(platform_linux, "detect_display_server", lambda _e=None: "x11")
    monkeypatch.setattr(platform_linux, "get_window_rect", lambda _h: (2600, 100, 3000, 500))
    monkeypatch.setattr(platform_linux, "get_monitor_work_rect_for_window_rect", lambda r: (2560, 0, 5120, 1400) if r else None)
    assert platform_linux.get_monitor_work_rect(12345) == (2560, 0, 5120, 1400)


def test_cuda_env_disk_probe_and_user_agent(monkeypatch, tmp_path):
    import sys
    from ptater import __version__, cuda_env

    assert cuda_env._user_agent() == f"P-Tater/{__version__}"
    if sys.platform == "win32":
        d = tmp_path / "cuda"
        d.mkdir()
        (d / "cublas64_12.dll").write_bytes(b"1")
        (d / "cublasLt64_12.dll").write_bytes(b"2")
        monkeypatch.setattr(cuda_env, "_candidate_win_cuda_dirs", lambda: [d])
        assert cuda_env.has_cuda_files_on_disk(include_cudnn=False) is True
        assert cuda_env.has_cuda_files_on_disk(include_cudnn=True) is False
        (d / "cudnn64_9.dll").write_bytes(b"3")
        assert cuda_env.has_cuda_files_on_disk(include_cudnn=True) is False
        for fname in cuda_env.WIN_CUDNN_REQUIRED_FILES:
            (d / fname).write_bytes(b"3")
        assert cuda_env.has_cuda_files_on_disk(include_cudnn=True) is True


def test_packaging_scripts_and_deb_notices(tmp_path):
    import importlib.util
    import io
    import pathlib
    import tarfile

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    appimage_bytes = (repo_root / "packaging" / "build_linux_appimage.sh").read_bytes()
    assert b"\r\n" not in appimage_bytes
    appimage_text = appimage_bytes.decode("utf-8")
    assert "0.1.0" not in appimage_text
    assert "ptater/__init__.py" in appimage_text

    spec_text = (repo_root / "packaging" / "ptater.spec").read_text(encoding="utf-8")
    assert "ptater.guardrail" not in spec_text
    assert "assets/generate_icons.py" in spec_text
    assert "ctranslate2/converters/" in spec_text

    mod_path = repo_root / "packaging" / "build_linux_deb.py"
    spec = importlib.util.spec_from_file_location("ptater_build_linux_deb_notices", mod_path)
    assert spec is not None and spec.loader is not None
    deb_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deb_mod)

    deb_path = deb_mod.build_deb(repo_root=repo_root, output_path=tmp_path / "p-tater_test.deb")
    raw = deb_path.read_bytes()
    assert raw.startswith(b"!<arch>\n")

    # Parse ar entries to verify control.tar.gz and data.tar.gz contents
    pos = 8
    entries = {}
    while pos < len(raw):
        hdr = raw[pos : pos + 60]
        pos += 60
        name = hdr[:16].decode("ascii").strip()
        size = int(hdr[48:58].decode("ascii").strip())
        payload = raw[pos : pos + size]
        pos += size + (size % 2)
        entries[name] = payload

    with tarfile.open(fileobj=io.BytesIO(entries["control.tar.gz"]), mode="r:gz") as ctf:
        postinst = ctf.extractfile("./postinst").read().decode("utf-8")
        assert "onnxruntime-gpu" in postinst

    with tarfile.open(fileobj=io.BytesIO(entries["data.tar.gz"]), mode="r:gz") as dtf:
        names = set(dtf.getnames())
        assert "./opt/p-tater/THIRD_PARTY_NOTICES.txt" in names


