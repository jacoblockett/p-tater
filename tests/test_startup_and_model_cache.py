"""Regression tests for non-symlinked model cache, Windows CUDA DLL priority, and startup readiness."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import pytest

from ptater import cuda_env, transcriber


def _write_dummy_model_files(target_dir: Path, *, model_bytes: int = 128) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "model.bin").write_bytes(b"M" * model_bytes)
    (target_dir / "config.json").write_text("{}", encoding="utf-8")
    (target_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (target_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (target_dir / "vocabulary.txt").write_text("a\nb\n", encoding="utf-8")


def test_is_valid_local_model_dir_checks_required_files_and_size(tmp_path: Path) -> None:
    model_dir = tmp_path / "large-v3-turbo"
    assert not transcriber._is_valid_local_model_dir(model_dir, min_model_bytes=16)

    _write_dummy_model_files(model_dir, model_bytes=8)
    assert not transcriber._is_valid_local_model_dir(model_dir, min_model_bytes=16)

    _write_dummy_model_files(model_dir, model_bytes=64)
    assert transcriber._is_valid_local_model_dir(model_dir, min_model_bytes=16)

    (model_dir / "tokenizer.json").unlink()
    assert not transcriber._is_valid_local_model_dir(model_dir, min_model_bytes=16)


def test_ensure_local_model_creates_plain_files_and_skips_valid_cache(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_download(repo_id: str, dest: Path) -> None:
        calls.append(repo_id)
        _write_dummy_model_files(dest, model_bytes=128)

    with patch.object(transcriber, "_try_materialize_from_hf_cache", return_value=False):
        out = transcriber.ensure_local_whisper_model(
            "large-v3-turbo",
            download_fn=fake_download,
            models_root=tmp_path,
            min_model_bytes=32,
            retry_delays=(0.0, 0.0),
        )
        assert out == tmp_path / "large-v3-turbo"
        assert (out / "model.bin").is_file()
        assert not (out / "model.bin").is_symlink()
        assert len(calls) == 1

        out_cached = transcriber.ensure_local_whisper_model(
            "large-v3-turbo",
            download_fn=fake_download,
            models_root=tmp_path,
            min_model_bytes=32,
            retry_delays=(0.0, 0.0),
        )
        assert out_cached == out
        assert len(calls) == 1


def test_ensure_local_model_retries_transient_failure_then_succeeds(tmp_path: Path) -> None:
    attempts = {"count": 0}
    statuses: list[str] = []

    def flaky_download(_repo_id: str, dest: Path) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise OSError("temporary network reset")
        _write_dummy_model_files(dest, model_bytes=128)

    with patch.object(transcriber, "_try_materialize_from_hf_cache", return_value=False):
        out = transcriber.ensure_local_whisper_model(
            "small",
            on_status=statuses.append,
            download_fn=flaky_download,
            models_root=tmp_path,
            min_model_bytes=32,
            max_attempts=3,
            retry_delays=(0.0, 0.0),
        )
        assert out == tmp_path / "small"
        assert attempts["count"] == 2
        assert any("Retrying Whisper small download" in s for s in statuses)


def test_ensure_local_model_raises_after_exhausted_attempts(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def broken_download(_repo_id: str, _dest: Path) -> None:
        attempts["count"] += 1
        raise OSError("offline")

    with patch.object(transcriber, "_try_materialize_from_hf_cache", return_value=False):
        with pytest.raises(RuntimeError, match="Failed to prepare Whisper model"):
            transcriber.ensure_local_whisper_model(
                "tiny",
                download_fn=broken_download,
                models_root=tmp_path,
                min_model_bytes=32,
                max_attempts=3,
                retry_delays=(0.0, 0.0),
            )
    assert attempts["count"] == 3


def test_candidate_win_cuda_dirs_order_unfrozen_and_frozen(tmp_path: Path) -> None:
    sp = tmp_path / "site-packages"
    nv_cublas = sp / "nvidia" / "cublas" / "bin"
    torch_lib = sp / "torch" / "lib"
    cuda_bin = tmp_path / "cuda_toolkit" / "bin"
    managed = tmp_path / "managed_cuda"
    meipass = tmp_path / "meipass"
    exe_dir = tmp_path / "app_dir"
    for folder in (nv_cublas, torch_lib, cuda_bin, managed, meipass, exe_dir):
        folder.mkdir(parents=True)

    with (
        patch.object(cuda_env, "_candidate_site_packages", return_value=[sp]),
        patch.object(cuda_env, "get_managed_cuda_dir", return_value=managed),
        patch.dict(os.environ, {"CUDA_PATH": str(tmp_path / "cuda_toolkit")}, clear=False),
        patch.object(sys, "executable", str(exe_dir / "python.exe")),
    ):
        with patch.object(sys, "frozen", False, create=True):
            assert cuda_env._candidate_win_cuda_dirs() == [nv_cublas, torch_lib, cuda_bin, managed]

        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "_MEIPASS", str(meipass), create=True),
        ):
            assert cuda_env._candidate_win_cuda_dirs() == [meipass, exe_dir, cuda_bin, managed]


def test_configure_cuda_dlls_preserves_priority_and_isolates_cublas_pair(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows PATH DLL configuration test")

    dir_first = tmp_path / "first"
    dir_second = tmp_path / "second"
    dir_first.mkdir()
    dir_second.mkdir()

    with (
        patch.object(cuda_env, "_candidate_win_cuda_dirs", return_value=[dir_first, dir_second]),
        patch.dict(os.environ, {"PATH": r"C:\Windows\System32"}, clear=False),
        patch.object(os, "add_dll_directory", side_effect=OSError("skip"), create=True),
    ):
        selected = cuda_env.configure_cuda_dlls(force=True)
        assert selected == [dir_first, dir_second]
        parts = os.environ["PATH"].split(os.pathsep)
        assert parts[0] == str(dir_first)
        assert parts[1] == str(dir_second)

    for folder in (dir_first, dir_second):
        (folder / "cublas64_12.dll").write_bytes(b"stub")
        (folder / "cublasLt64_12.dll").write_bytes(b"stub")

    with (
        patch.object(cuda_env, "_candidate_win_cuda_dirs", return_value=[dir_first, dir_second]),
        patch.dict(os.environ, {"PATH": r"C:\Windows\System32"}, clear=False),
        patch.object(os, "add_dll_directory", side_effect=OSError("skip"), create=True),
    ):
        selected = cuda_env.configure_cuda_dlls(force=True)
        assert selected == [dir_first]
        parts = os.environ["PATH"].split(os.pathsep)
        assert parts[0] == str(dir_first)
        assert str(dir_second) not in parts


def test_load_win_cublas_pair_loads_lt_before_cublas(tmp_path: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows WinDLL load order test")

    dll_dir = tmp_path / "cuda_pair"
    dll_dir.mkdir()
    (dll_dir / "cublasLt64_12.dll").write_bytes(b"lt")
    (dll_dir / "cublas64_12.dll").write_bytes(b"bl")

    loaded_paths: list[str] = []

    def fake_windll(path: str, **_kwargs):
        loaded_paths.append(path)
        return MagicMock()

    with patch.object(cuda_env.ctypes, "WinDLL", side_effect=fake_windll):
        assert cuda_env._load_win_cublas_pair_from_dir(dll_dir) is True

    dll_loads = [Path(p).name for p in loaded_paths if p != "kernel32"]
    assert dll_loads == ["cublasLt64_12.dll", "cublas64_12.dll"]


def test_ptater_app_readiness_gate_and_retry_state() -> None:
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    import ptater.app as app_mod

    qt_app = QApplication.instance() or QApplication([])

    with (
        patch.object(app_mod.GlobalHotkeyListener, "start", lambda self: None),
        patch.object(app_mod.GlobalHotkeyListener, "stop", lambda self: None),
        patch.object(QSystemTrayIcon, "show", lambda self: None),
        patch.object(QSystemTrayIcon, "showMessage", lambda *args, **kwargs: None),
    ):
        ctrl = app_mod.PTaterApp(qt_app)
        try:
            ctrl._overlay.show_status_flash = MagicMock()
            ctrl._start_dictation = MagicMock()
            ctrl._start_preload = MagicMock()

            ctrl._startup_state = "loading"
            ctrl._on_hotkey_triggered()
            assert ctrl._state == "idle"
            ctrl._start_dictation.assert_not_called()
            ctrl._overlay.show_status_flash.assert_called()

            ctrl._on_startup_error("disk error")
            assert ctrl._startup_state == "error"
            assert ctrl._retry_load_action.isVisible() is True

            ctrl._on_hotkey_triggered()
            assert ctrl._state == "idle"
            ctrl._start_dictation.assert_not_called()
            ctrl._start_preload.assert_called_once_with(initial=False)

            ctrl._on_models_ready()
            assert ctrl._startup_state == "ready"
            assert ctrl._retry_load_action.isVisible() is False

            ctrl._on_hotkey_triggered()
            ctrl._start_dictation.assert_called_once()

            from ptater import __version__

            tray_actions = ctrl._tray_menu.actions()
            assert tray_actions[-1].text() == f"v{__version__}"
            assert tray_actions[-1].isEnabled() is False
        finally:
            ctrl._idle_timer.stop()
            ctrl._overlay.close()
