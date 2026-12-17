"""Main P-Tater system tray application and dictation workflow orchestrator."""

from __future__ import annotations

import os
from pathlib import Path
import queue
import sys
import threading
import time

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from ptater.audio import AudioRecorder
from ptater.cleaner import Stage2Cleaner
from ptater.config import AppConfig, load_config, save_config
from ptater.hotkey import GlobalHotkeyListener
from ptater.storage import HistoryStore
from ptater.targeting import (
    TargetSnapshot,
    capture_focused_target,
    is_same_target,
    is_target_alive,
    paste_text_preserving_clipboard,
    refocus_target,
    write_clipboard_text,
)
from ptater.transcriber import StreamingSession, WhisperEngine, WordSpan, words_to_plain_text
from ptater.ui.history_dialog import HistoryDialog
from ptater.ui.overlay import FloatingOverlay
from ptater.ui.settings_dialog import SettingsDialog


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _assets_dir() -> Path:
    return _project_root() / "assets"


def _make_tray_icon(base_png: Path, badge_color: str | None = None) -> QIcon:
    if base_png.is_file():
        pix = QPixmap(str(base_png)).scaled(
            64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    else:
        pix = QPixmap(64, 64)
        pix.fill(QColor("#000000"))

    if badge_color:
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor("#000000"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(40, 40, 22, 22)
        painter.setBrush(QColor(badge_color))
        painter.drawEllipse(43, 43, 16, 16)
        painter.end()

    return QIcon(pix)


class PTaterApp(QObject):
    """Coordinates global hotkey, audio stream, Whisper, Qwen3 Stage 2, UIA targeting, and UI."""

    _sig_hotkey = Signal()
    _sig_audio_level = Signal(float, float)
    _sig_partial_text = Signal(str, str)
    _sig_models_ready = Signal()
    _sig_finalize_done = Signal(str, str, float, str, str)
    _sig_finalize_error = Signal(str)

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self._qt_app = app
        self._project_root = _project_root()
        self._assets = _assets_dir()
        self._app_icon_path = self._assets / "potato.ico"
        self._pill_logo_path = self._assets / "potato.png"
        self._tray_base_png = self._assets / "potato_tray.png"

        self._config: AppConfig = load_config()
        self._store = HistoryStore()
        self._whisper = WhisperEngine(self._config.whisper_model)
        self._cleaner = Stage2Cleaner(self._config.cleanup_model)

        self._state = "idle"  # idle | listening | processing
        self._models_loading = False
        self._recorder: AudioRecorder | None = None
        self._session: StreamingSession | None = None
        self._start_target: TargetSnapshot | None = None
        self._pending_delivery: tuple[str, TargetSnapshot | None, TargetSnapshot | None] | None = None
        self._preclean_queue: queue.Queue[list[WordSpan] | None] | None = None
        self._preclean_thread: threading.Thread | None = None
        self._preclean_cancelled = False

        self._overlay = FloatingOverlay(icon_path=self._pill_logo_path)
        self._history_dialog: HistoryDialog | None = None
        self._settings_dialog: SettingsDialog | None = None

        self._tray = QSystemTrayIcon(self)
        self._tray_menu = QMenu()
        self._toggle_action = QAction("Start Dictation", self)
        self._cleanup_action = QAction("Stage 2 Verbatim Cleanup", self)
        self._unload_action = QAction("Unload GPU Memory Now", self)

        self._hotkey = GlobalHotkeyListener(
            self._config.hotkey_mode,
            self._config.hotkey_key,
            self._config.double_tap_ms,
            on_trigger=self._sig_hotkey.emit,
        )

        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(30_000)
        self._idle_timer.timeout.connect(self._check_idle_unload)

        self._wire_signals()
        self._setup_tray()

    def _wire_signals(self) -> None:
        self._sig_hotkey.connect(self._on_hotkey_triggered)
        self._sig_audio_level.connect(self._overlay.update_live_audio)
        self._sig_partial_text.connect(self._overlay.update_live_transcript)
        self._sig_models_ready.connect(self._on_models_ready)
        self._sig_finalize_done.connect(self._on_finalize_done)
        self._sig_finalize_error.connect(self._on_finalize_error)

        self._overlay.stop_requested.connect(self._stop_dictation)
        self._overlay.cancel_requested.connect(self._cancel_dictation)
        self._overlay.paste_original_requested.connect(self._deliver_to_original)
        self._overlay.paste_current_requested.connect(self._deliver_to_current)
        self._overlay.copy_requested.connect(self._copy_pending)
        self._overlay.dismiss_requested.connect(self._dismiss_pending)
        self._overlay.position_changed.connect(self._on_overlay_moved)

    def _setup_tray(self) -> None:
        if self._app_icon_path.is_file():
            self._qt_app.setWindowIcon(QIcon(str(self._app_icon_path)))
        self._update_tray_visuals()

        self._toggle_action.triggered.connect(self._on_hotkey_triggered)
        self._tray_menu.addAction(self._toggle_action)

        self._cleanup_action.setCheckable(True)
        self._cleanup_action.setChecked(self._config.cleanup_enabled)
        self._cleanup_action.triggered.connect(self._toggle_cleanup_mode)
        self._tray_menu.addAction(self._cleanup_action)

        self._tray_menu.addSeparator()

        history_action = QAction("History...", self)
        history_action.triggered.connect(self._open_history)
        self._tray_menu.addAction(history_action)

        settings_action = QAction("Settings...", self)
        settings_action.triggered.connect(self._open_settings)
        self._tray_menu.addAction(settings_action)

        self._unload_action.triggered.connect(self._unload_models_now)
        self._tray_menu.addAction(self._unload_action)

        self._tray_menu.addSeparator()

        quit_action = QAction("Quit P-Tater", self)
        quit_action.triggered.connect(self.shutdown)
        self._tray_menu.addAction(quit_action)

        self._tray.setContextMenu(self._tray_menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _update_tray_visuals(self) -> None:
        if self._state == "listening":
            self._tray.setIcon(_make_tray_icon(self._tray_base_png, "#EF4444"))
            self._tray.setToolTip("P-Tater - Listening")
            self._toggle_action.setText("Stop Dictation")
        elif self._state == "processing":
            self._tray.setIcon(_make_tray_icon(self._tray_base_png, "#F59E0B"))
            self._tray.setToolTip("P-Tater - Processing")
            self._toggle_action.setText("Processing...")
        else:
            self._tray.setIcon(_make_tray_icon(self._tray_base_png, None))
            hotkey_label = (
                f"Double-tap {self._config.hotkey_key.upper()}"
                if self._config.hotkey_mode == "double_tap"
                else self._config.hotkey_key.upper()
            )
            if self._models_loading:
                self._tray.setToolTip("P-Tater Loading models...")
            else:
                self._tray.setToolTip(f"P-Tater Ready ({hotkey_label})")
            self._toggle_action.setText(f"Start Dictation ({hotkey_label})")

    def _on_models_ready(self) -> None:
        self._models_loading = False
        self._update_tray_visuals()

    def start(self) -> None:
        self._hotkey.start()
        self._idle_timer.start()
        need_whisper = self._config.preload_whisper
        need_cleaner = self._config.preload_cleaner and self._config.cleanup_enabled
        if need_whisper or need_cleaner:
            self._models_loading = True
            self._update_tray_visuals()

            def preload_worker() -> None:
                try:
                    if need_whisper:
                        self._whisper.load()
                    if need_cleaner:
                        self._cleaner.load()
                finally:
                    self._sig_models_ready.emit()

            threading.Thread(target=preload_worker, name="PTaterPreloadModels", daemon=True).start()

    def shutdown(self) -> None:
        self._idle_timer.stop()
        self._hotkey.stop()
        if self._recorder and self._recorder.is_running:
            self._recorder.stop()
        self._overlay.hide()
        self._cleaner.unload()
        self._whisper.unload()
        self._tray.hide()
        self._qt_app.quit()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._open_history()

    def _on_hotkey_triggered(self) -> None:
        if self._state == "idle":
            self._start_dictation()
        elif self._state == "listening":
            self._stop_dictation()

    def _start_dictation(self) -> None:
        self._pending_delivery = None
        self._start_target = capture_focused_target()

        preclean_q: queue.Queue[list[WordSpan] | None] = queue.Queue()
        preclean_blocks: list[str] = []
        preclean_notes: list[str] = []
        committed_all: list[WordSpan] = []
        dispatched_count = 0
        self._preclean_cancelled = False
        self._preclean_queue = preclean_q
        self._preclean_blocks = preclean_blocks
        self._preclean_notes = preclean_notes
        self._preclean_dispatched_ref = [0]

        pause_s = self._config.pause_threshold_s
        long_pause_s = self._config.long_pause_threshold_s

        def preclean_worker() -> None:
            while True:
                batch = preclean_q.get()
                if batch is None or self._preclean_cancelled:
                    break
                raw_batch = words_to_plain_text(batch)
                if not raw_batch.strip():
                    continue
                res = self._cleaner.clean(
                    raw_batch,
                    words=batch,
                    pause_s=pause_s,
                    long_pause_s=long_pause_s,
                )
                if res.text:
                    preclean_blocks.append(res.text)
                if res.guardrail_notes:
                    preclean_notes.append(res.guardrail_notes)

        if self._config.cleanup_enabled:
            self._preclean_thread = threading.Thread(
                target=preclean_worker, name="PTaterPreclean", daemon=True
            )
            self._preclean_thread.start()
        else:
            self._preclean_thread = None

        def on_committed_words(new_words: list[WordSpan]) -> None:
            nonlocal dispatched_count
            committed_all.extend(new_words)
            if not self._config.cleanup_enabled or self._preclean_cancelled:
                return
            if (len(committed_all) - dispatched_count) >= 360:
                batch = committed_all[dispatched_count:]
                dispatched_count = len(committed_all)
                self._preclean_dispatched_ref[0] = dispatched_count
                preclean_q.put(batch)

        self._recorder = AudioRecorder(
            device=self._config.input_device,
            on_level=self._sig_audio_level.emit,
        )
        self._session = StreamingSession(
            recorder=self._recorder,
            engine=self._whisper,
            on_partial=self._sig_partial_text.emit,
            on_committed_words=on_committed_words,
        )
        try:
            self._recorder.start()
        except Exception as exc:
            self._preclean_cancelled = True
            preclean_q.put(None)
            self._state = "idle"
            self._update_tray_visuals()
            self._overlay.show_status_flash(f"Mic error: {exc}", duration_ms=2200)
            return

        self._session.start()
        self._state = "listening"
        self._update_tray_visuals()
        self._overlay.show_listening(self._config.overlay_pos)

    def _stop_dictation(self) -> None:
        if self._state != "listening" or self._session is None:
            return
        self._state = "processing"
        self._update_tray_visuals()
        label = "Cleaning verbatim..." if self._config.cleanup_enabled else "Finalizing..."
        self._overlay.show_processing(label)

        session = self._session
        self._session = None
        cleanup_enabled = self._config.cleanup_enabled
        pause_s = self._config.pause_threshold_s
        long_pause_s = self._config.long_pause_threshold_s
        preclean_q = self._preclean_queue
        preclean_thread = self._preclean_thread
        preclean_blocks = getattr(self, "_preclean_blocks", [])
        preclean_notes = getattr(self, "_preclean_notes", [])
        dispatched_ref = getattr(self, "_preclean_dispatched_ref", [0])

        def worker() -> None:
            try:
                raw_text, words, duration_s = session.finalize()
                if preclean_q is not None:
                    preclean_q.put(None)
                if preclean_thread is not None and preclean_thread.is_alive():
                    preclean_thread.join(timeout=30.0)

                if not raw_text.strip():
                    self._sig_finalize_done.emit("", "", duration_s, "empty", "")
                    return
                if cleanup_enabled:
                    dispatched = dispatched_ref[0]
                    tail_words = words[dispatched:]
                    all_blocks = list(preclean_blocks)
                    all_notes = list(preclean_notes)
                    if tail_words:
                        tail_raw = words_to_plain_text(tail_words)
                        clean_res = self._cleaner.clean(
                            tail_raw,
                            words=tail_words,
                            pause_s=pause_s,
                            long_pause_s=long_pause_s,
                        )
                        if clean_res.text:
                            all_blocks.append(clean_res.text)
                        if clean_res.guardrail_notes:
                            all_notes.append(clean_res.guardrail_notes)
                    final_cleaned = "\n\n".join(all_blocks).strip() or raw_text
                    self._sig_finalize_done.emit(
                        raw_text,
                        final_cleaned,
                        duration_s,
                        "cleaned",
                        "; ".join(all_notes),
                    )
                else:
                    self._sig_finalize_done.emit(raw_text, raw_text, duration_s, "raw", "")
            except Exception as exc:
                self._sig_finalize_error.emit(str(exc))

        threading.Thread(target=worker, name="PTaterFinalize", daemon=True).start()

    def _cancel_dictation(self) -> None:
        if self._state != "listening":
            return
        self._preclean_cancelled = True
        if self._preclean_queue is not None:
            self._preclean_queue.put(None)
        session = self._session
        self._session = None
        self._state = "idle"
        self._update_tray_visuals()
        self._overlay.hide()

        if session is not None:
            threading.Thread(target=session.finalize, name="PTaterCancel", daemon=True).start()

    def _on_finalize_error(self, error_msg: str) -> None:
        self._state = "idle"
        self._update_tray_visuals()
        self._overlay.show_status_flash(f"Error: {error_msg[:60]}", duration_ms=2600)

    def _on_finalize_done(
        self,
        raw_text: str,
        final_text: str,
        duration_s: float,
        mode: str,
        guardrail_notes: str,
    ) -> None:
        self._state = "idle"
        self._update_tray_visuals()

        if not final_text.strip():
            self._overlay.show_status_flash("No speech detected", duration_ms=1100)
            return

        current_target = capture_focused_target()
        start_target = self._start_target

        target_app = start_target.app_name if start_target else (current_target.app_name if current_target else "")
        target_label = start_target.display_label if start_target else (current_target.display_label if current_target else "Unknown")
        self._store.add_entry(
            duration_s=duration_s,
            target_app=target_app,
            target_label=target_label,
            mode=mode,
            raw_text=raw_text,
            cleaned_text=final_text,
            guardrail_notes=guardrail_notes,
        )
        if self._history_dialog and self._history_dialog.isVisible():
            self._history_dialog.reload()

        if start_target is None:
            if current_target is not None and paste_text_preserving_clipboard(final_text):
                self._overlay.show_status_flash(f"Pasted to {current_target.display_label}")
            else:
                write_clipboard_text(final_text)
                self._overlay.show_status_flash("Copied to clipboard")
            return

        if is_same_target(start_target, current_target):
            if paste_text_preserving_clipboard(final_text):
                self._overlay.show_status_flash(f"Pasted to {start_target.display_label}")
            else:
                write_clipboard_text(final_text)
                self._overlay.show_status_flash("Paste blocked; copied to clipboard", duration_ms=1800)
            return

        orig_alive = is_target_alive(start_target)
        curr_label = current_target.display_label if current_target else "Current Window"
        self._pending_delivery = (final_text, start_target, current_target)
        self._overlay.show_confirm_delivery(
            final_text=final_text,
            original_label=start_target.display_label,
            original_alive=orig_alive,
            current_label=curr_label,
        )

    def _deliver_to_original(self) -> None:
        if not self._pending_delivery:
            return
        text, orig_target, _ = self._pending_delivery
        self._pending_delivery = None
        if orig_target and refocus_target(orig_target) and paste_text_preserving_clipboard(text):
            self._overlay.show_status_flash(f"Pasted to {orig_target.display_label}")
        else:
            write_clipboard_text(text)
            self._overlay.show_status_flash("Original unavailable; copied to clipboard", duration_ms=1800)

    def _deliver_to_current(self) -> None:
        if not self._pending_delivery:
            return
        text, _, saved_curr = self._pending_delivery
        self._pending_delivery = None
        live_curr = capture_focused_target()
        # Avoid pasting into P-Tater itself if our own dialog became active.
        if live_curr and live_curr.process_name.lower() in ("python.exe", "pythonw.exe", "p-tater.exe"):
            if saved_curr and is_target_alive(saved_curr):
                refocus_target(saved_curr)
        if paste_text_preserving_clipboard(text):
            label = live_curr.display_label if live_curr else "active input"
            self._overlay.show_status_flash(f"Pasted to {label}")
        else:
            write_clipboard_text(text)
            self._overlay.show_status_flash("Copied to clipboard")

    def _copy_pending(self) -> None:
        if not self._pending_delivery:
            return
        text, _, _ = self._pending_delivery
        self._pending_delivery = None
        write_clipboard_text(text)
        self._overlay.show_status_flash("Copied to clipboard")

    def _dismiss_pending(self) -> None:
        self._pending_delivery = None
        self._overlay.hide()

    def _on_overlay_moved(self, x: int, y: int) -> None:
        self._config.overlay_pos = [int(x), int(y)]
        save_config(self._config)

    def _toggle_cleanup_mode(self, checked: bool) -> None:
        self._config.cleanup_enabled = bool(checked)
        save_config(self._config)

    def _open_history(self) -> None:
        if self._history_dialog is None:
            self._history_dialog = HistoryDialog(self._store, icon_path=self._app_icon_path)
        else:
            self._history_dialog.reload()
        self._history_dialog.show()
        self._history_dialog.raise_()
        self._history_dialog.activateWindow()

    def _open_settings(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        dlg = SettingsDialog(self._config, self._project_root, icon_path=self._app_icon_path)
        dlg.config_saved.connect(self._on_config_saved)
        self._settings_dialog = dlg
        dlg.exec()

    def _on_config_saved(self, new_cfg: AppConfig) -> None:
        self._config = new_cfg
        save_config(self._config)
        self._cleanup_action.setChecked(self._config.cleanup_enabled)
        self._hotkey.reconfigure(
            self._config.hotkey_mode,
            self._config.hotkey_key,
            self._config.double_tap_ms,
        )
        if self._whisper.model_name != self._config.whisper_model:
            self._whisper.unload()
            self._whisper = WhisperEngine(self._config.whisper_model)
        if self._cleaner.model_name != self._config.cleanup_model:
            self._cleaner.unload()
            self._cleaner = Stage2Cleaner(self._config.cleanup_model)
        self._update_tray_visuals()

    def _unload_models_now(self) -> None:
        if self._state != "idle":
            return
        self._cleaner.unload()
        self._tray.showMessage("P-Tater", "Stage 2 GPU memory unloaded.", QSystemTrayIcon.MessageIcon.Information, 1800)

    def _check_idle_unload(self) -> None:
        mins = self._config.idle_unload_minutes
        if mins <= 0 or self._state != "idle" or not self._cleaner.is_loaded:
            return
        if (time.monotonic() - self._cleaner.last_used_ts) >= (mins * 60):
            self._cleaner.unload()


def _acquire_single_instance_mutex() -> int | None:
    if os.name != "nt":
        return 1
    import ctypes

    ERROR_ALREADY_EXISTS = 183
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, True, "Local\\PTaterDictationSingleInstance")
    if handle and kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return int(handle) if handle else 1


def run_tray_app() -> int:
    os.environ["PYTHONNOUSERSITE"] = "1"
    mutex_handle = _acquire_single_instance_mutex()
    if mutex_handle is None:
        return 0
    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(False)
    controller = PTaterApp(qt_app)
    controller.start()
    return qt_app.exec()
