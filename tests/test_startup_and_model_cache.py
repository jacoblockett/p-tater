"""Regression tests for non-symlinked model cache, Windows CUDA DLL priority, and startup readiness."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import pytest

from ptater import cuda_env, transcriber
from ptater.config import AppConfig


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

    show_msg = MagicMock()
    with (
        patch.object(app_mod.GlobalHotkeyListener, "start", lambda self: None),
        patch.object(app_mod.GlobalHotkeyListener, "stop", lambda self: None),
        patch.object(QSystemTrayIcon, "show", lambda self: None),
        patch.object(QSystemTrayIcon, "showMessage", show_msg),
    ):
        ctrl = app_mod.PTaterApp(qt_app)
        try:
            ctrl._overlay.show_status_flash = MagicMock()
            ctrl._start_dictation = MagicMock()
            ctrl._start_preload = MagicMock()

            # Unload action accurately reflects unloaded state when no GPU models are loaded
            ctrl._refresh_unload_action()
            assert ctrl._unload_action.isEnabled() is False
            assert ctrl._unload_action.text() == "AI Models Unloaded"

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
            ctrl._start_preload.assert_called_once_with()

            ctrl._on_models_ready()
            assert ctrl._startup_state == "ready"
            assert ctrl._retry_load_action.isVisible() is False

            # Simulate loaded AI model -> menu becomes enabled with clear wording
            with patch.object(ctrl, "_any_gpu_loaded", return_value=True):
                ctrl._refresh_unload_action()
                assert ctrl._unload_action.isEnabled() is True
                assert "AI Models" in ctrl._unload_action.text()

            ctrl._on_hotkey_triggered()
            ctrl._start_dictation.assert_called_once()

            # Zero Windows toast notifications emitted
            show_msg.assert_not_called()

            from ptater import __version__

            tray_actions = ctrl._tray_menu.actions()
            assert tray_actions[-1].text() == f"v{__version__}"
            assert tray_actions[-1].isEnabled() is False
        finally:
            ctrl._idle_timer.stop()
            ctrl._overlay.close()


def test_ptater_app_tray_cache_vram_thresholds_deferred_asr_and_recorder_cleanup(monkeypatch, tmp_path) -> None:
    import threading
    import time
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    import ptater.app as app_mod

    qt_app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app_mod, "query_nvidia_vram_mb", lambda: (16376.0, 2000.0, 14376.0))
    monkeypatch.setattr(app_mod, "save_config", lambda _cfg: None)
    monkeypatch.setattr("ptater.ui.settings_dialog.list_input_devices", lambda: [])

    with (
        patch.object(app_mod.GlobalHotkeyListener, "start", lambda self: None),
        patch.object(app_mod.GlobalHotkeyListener, "stop", lambda self: None),
        patch.object(QSystemTrayIcon, "show", lambda self: None),
        patch.object(QSystemTrayIcon, "showMessage", lambda *args, **kwargs: None),
    ):
        ctrl = app_mod.PTaterApp(qt_app)
        try:
            # 16 GB GPU uses tighter adaptive VRAM pressure thresholds
            assert ctrl._vram_monitor._min_free_mb == 1536.0
            assert ctrl._vram_monitor._external_spike_mb == 1536.0

            # Tray icon cache reuses QIcon objects per badge color
            i1 = ctrl._get_tray_icon(None)
            i2 = ctrl._get_tray_icon(None)
            i_red = ctrl._get_tray_icon("#EF4444")
            assert i1 is i2
            assert i_red is not i1

            # Deferred ASR engine reload while recording is active
            ctrl._state = "listening"
            ctrl._recorder = MagicMock()
            ctrl._session = MagicMock()
            new_cfg = AppConfig(asr_engine="whisper", whisper_model="base", preload_whisper=False)
            ctrl._on_config_saved(new_cfg)
            assert ctrl._pending_asr_reload is True
            # Still the original Parakeet engine until session stops/cancels
            assert not isinstance(ctrl._whisper, app_mod.WhisperEngine)

            ctrl._cancel_dictation()
            assert ctrl._recorder is None
            assert ctrl._pending_asr_reload is False
            assert ctrl._whisper.engine_kind == "whisper"
            assert ctrl._whisper.model_name == "base"

            # Non-blocking async GPU unload runs on a background thread and updates monitor
            unload_threads: list[int] = []
            monkeypatch.setattr(
                ctrl._whisper,
                "unload",
                lambda: unload_threads.append(threading.get_ident()),
            )
            monkeypatch.setattr(
                ctrl._two_stage,
                "unload",
                lambda: unload_threads.append(threading.get_ident()),
            )
            ctrl._unload_all_gpu_models("manual", blocking=False)
            deadline = time.monotonic() + 2.0
            while len(unload_threads) < 2 and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert len(unload_threads) == 2
            assert all(tid != threading.get_ident() for tid in unload_threads)

            # SettingsDialog is reused across repeated opens via reload_from_config
            ctrl._open_settings()
            dlg1 = ctrl._settings_dialog
            assert dlg1 is not None
            dlg1.hide()
            ctrl._config.double_tap_ms = 500
            ctrl._open_settings()
            assert ctrl._settings_dialog is dlg1
            assert dlg1._double_tap_ms.value() == 500
            dlg1.close()

            # Async delivery emits completion flash and releases snapshots
            released: list[int] = []
            monkeypatch.setattr(app_mod, "release_target_snapshot", lambda s: released.append(id(s)) if s else None)
            monkeypatch.setattr(ctrl, "_paste_into_target", lambda *_a, **_kw: True)
            snap = MagicMock()
            snap.display_label = "Notepad"
            ctrl._deliver_async(
                target=snap,
                text="hello",
                need_refocus=False,
                success_msg="Pasted to Notepad",
                release_targets=(snap,),
            )
            deadline = time.monotonic() + 2.0
            while len(released) < 1 and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert len(released) == 1
        finally:
            ctrl._idle_timer.stop()
            ctrl._vram_monitor.stop()
            ctrl._overlay.close()


def test_app_user_model_id_helper_exists() -> None:
    import ptater.app as app_mod
    from ptater import win32_api

    assert app_mod.APP_USER_MODEL_ID == "P-Tater.Dictation"
    assert callable(win32_api.set_app_user_model_id)


def test_has_and_load_cudnn_requires_adv_sublibrary(tmp_path: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows cuDNN DLL completeness test")

    cudnn_dir = tmp_path / "cudnn_partial"
    cudnn_dir.mkdir()
    for fname in ("cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"):
        (cudnn_dir / fname).write_bytes(b"dll")

    assert cuda_env._has_cudnn_files(cudnn_dir) is False
    assert cuda_env._load_win_cudnn_from_dir(cudnn_dir) is False

    (cudnn_dir / "cudnn_adv64_9.dll").write_bytes(b"dll")
    assert cuda_env._has_cudnn_files(cudnn_dir) is True

    loaded_names: list[str] = []

    def fake_windll(path: str, **_kwargs):
        loaded_names.append(Path(path).name)
        return MagicMock()

    with patch.object(cuda_env.ctypes, "WinDLL", side_effect=fake_windll):
        assert cuda_env._load_win_cudnn_from_dir(cudnn_dir) is True

    assert "cudnn_adv64_9.dll" in loaded_names
    assert all(req in loaded_names for req in cuda_env.WIN_CUDNN_REQUIRED_FILES)


def test_deliver_async_failure_copies_and_opens_recovery_card(monkeypatch, tmp_path: Path) -> None:
    import time
    import ptater.app as app_mod
    from ptater.targeting import TargetSnapshot
    from PySide6.QtWidgets import QApplication

    qt_app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app_mod, "load_config", lambda: app_mod.AppConfig())
    monkeypatch.setattr(app_mod, "HistoryStore", lambda: MagicMock())
    monkeypatch.setattr(app_mod, "ContextualGlossaryStore", lambda: MagicMock())
    monkeypatch.setattr(app_mod, "create_asr_engine", lambda *_a, **_kw: MagicMock(is_loaded=False, model_name="m"))
    monkeypatch.setattr(app_mod, "TwoStageCleanupPipeline", lambda *_a, **_kw: MagicMock(is_loaded=False, is_hardware_eligible=lambda: False))
    monkeypatch.setattr(app_mod, "NoiseSuppressor", lambda: MagicMock(is_loaded=False))
    monkeypatch.setattr(app_mod, "GlobalHotkeyListener", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(app_mod, "VramPressureMonitor", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(app_mod, "query_nvidia_vram_mb", lambda: None)

    copied: list[str] = []
    confirm_calls: list[dict] = []
    monkeypatch.setattr(app_mod, "write_clipboard_text", lambda txt: copied.append(txt) or True)
    monkeypatch.setattr(app_mod, "capture_focused_target", lambda: None)

    ctrl = app_mod.PTaterApp(qt_app)
    try:
        monkeypatch.setattr(ctrl, "_paste_into_target", lambda *_a, **_kw: False)
        monkeypatch.setattr(
            ctrl._overlay,
            "show_confirm_delivery",
            lambda **kw: confirm_calls.append(kw),
        )
        dead_target = TargetSnapshot(
            hwnd=12345,
            process_name="notepad.exe",
            app_name="Notepad",
            window_title="notes.txt",
            control_type="Edit",
            is_text_input=True,
        )
        ctrl._deliver_async(
            target=dead_target,
            text="Keep this dictated text safe.",
            need_refocus=False,
            success_msg="Pasted",
            release_targets=(dead_target,),
        )
        deadline = time.monotonic() + 2.0
        while not confirm_calls and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)

        assert copied == ["Keep this dictated text safe."]
        assert len(confirm_calls) == 1
        assert confirm_calls[0]["final_text"] == "Keep this dictated text safe."
        assert confirm_calls[0]["copied_to_clipboard"] is True
        assert confirm_calls[0]["can_paste_original"] is False
    finally:
        ctrl._idle_timer.stop()
        ctrl._vram_monitor.stop()
        ctrl._overlay.close()


def test_finalize_done_saves_history_on_capture_error_and_autocopies_closed_target(monkeypatch) -> None:
    import ptater.app as app_mod
    from ptater.targeting import TargetSnapshot
    from PySide6.QtWidgets import QApplication

    qt_app = QApplication.instance() or QApplication([])
    store = MagicMock()
    monkeypatch.setattr(app_mod, "load_config", lambda: app_mod.AppConfig())
    monkeypatch.setattr(app_mod, "HistoryStore", lambda: store)
    monkeypatch.setattr(app_mod, "ContextualGlossaryStore", lambda: MagicMock())
    monkeypatch.setattr(app_mod, "create_asr_engine", lambda *_a, **_kw: MagicMock(is_loaded=False, model_name="m"))
    monkeypatch.setattr(app_mod, "TwoStageCleanupPipeline", lambda *_a, **_kw: MagicMock(is_loaded=False, is_hardware_eligible=lambda: False))
    monkeypatch.setattr(app_mod, "NoiseSuppressor", lambda: MagicMock(is_loaded=False))
    monkeypatch.setattr(app_mod, "GlobalHotkeyListener", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(app_mod, "VramPressureMonitor", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(app_mod, "query_nvidia_vram_mb", lambda: None)

    copied: list[str] = []
    confirm_calls: list[dict] = []
    monkeypatch.setattr(app_mod, "write_clipboard_text", lambda txt: copied.append(txt) or True)
    monkeypatch.setattr(app_mod, "is_target_alive", lambda _s: False)

    def _boom():
        raise RuntimeError("window vanished during UIA query")

    monkeypatch.setattr(app_mod, "capture_focused_target", _boom)

    ctrl = app_mod.PTaterApp(qt_app)
    try:
        monkeypatch.setattr(
            ctrl._overlay,
            "show_confirm_delivery",
            lambda **kw: confirm_calls.append(kw),
        )
        ctrl._start_target = TargetSnapshot(
            hwnd=555,
            process_name="notepad.exe",
            app_name="Notepad",
            window_title="vanished.txt",
            control_type="Edit",
            is_text_input=True,
        )
        ctrl._on_finalize_done("raw words", "Clean words.", 5.0, "cleaned", "tier:high")
        assert store.add_entry.call_count == 1
        assert store.add_entry.call_args.kwargs["cleaned_text"] == "Clean words."
        assert copied == ["Clean words."]
        assert len(confirm_calls) == 1
        assert confirm_calls[0]["copied_to_clipboard"] is True
        assert confirm_calls[0]["can_paste_original"] is False
        assert confirm_calls[0]["can_paste_current"] is False
    finally:
        ctrl._idle_timer.stop()
        ctrl._vram_monitor.stop()
        ctrl._overlay.close()
    assert cuda_env._matches_target_binary(
        "cudnn_engines_tensor_ir64_9.dll", cuda_env.WIN_CUDNN_WHEEL_PATTERNS
    ) is True
