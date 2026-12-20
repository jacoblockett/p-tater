"""Main P-Tater system tray application and dictation workflow orchestrator."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import threading
import time

from PySide6.QtCore import QObject, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QCursor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from ptater import __version__, win32_api
from ptater.audio import AudioRecorder
from ptater.cleaner import PurposeBuiltCleaner
from ptater.config import (
    AppConfig,
    get_app_data_dir,
    get_runtime_dir,
    load_config,
    normalize_asr_engine,
    save_config,
)
from ptater.denoiser import NOISE_SUPPRESSION_LEVELS, NoiseSuppressor, normalize_suppression_level
from ptater.glossary import ContextualGlossaryStore
from ptater.hotkey import GlobalHotkeyListener, format_hotkey_display
from ptater.lookback import CleanupTelemetry, RollingCleanupSession, TwoStageCleanupPipeline
from ptater.metrics import DictationMetrics, record_dictation_metrics
from ptater.prosody import make_array_slice_fn, make_recorder_slice_fn
from ptater.storage import HistoryStore
from ptater.targeting import (
    TERMINAL_PROCESSES,
    WIN_CTRL_SHIFT_V_TERMINALS,
    DictationContext,
    TargetSnapshot,
    build_dictation_context,
    capture_focused_target,
    decide_delivery_action,
    get_cursor_monitor_work_rect,
    is_same_target,
    is_target_alive,
    is_target_foreground,
    paste_text_preserving_clipboard,
    read_char_before_caret,
    read_text_before_caret,
    refocus_target,
    release_target_snapshot,
    write_clipboard_text,
)
from ptater.transcriber import StreamingSession, WhisperEngine, create_asr_engine
from ptater.ui.history_dialog import HistoryDialog
from ptater.ui.overlay import FloatingOverlay
from ptater.ui.settings_dialog import SettingsDialog, reconcile_autostart
from ptater.updater import (
    StagedUpdate,
    check_for_update,
    load_staged_update,
    mark_boot_healthy,
    promote_staged_thin_update,
    spawn_relaunch_process,
    stage_update,
)
from ptater.vram_guard import VramPressureMonitor, query_nvidia_vram_mb

_LOG = logging.getLogger("ptater")
APP_USER_MODEL_ID = "P-Tater.Dictation"


def _configure_logging() -> None:
    if _LOG.handlers:
        return
    log_path = get_app_data_dir() / "ptater.log"
    handler = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    _LOG.addHandler(handler)
    _LOG.setLevel(logging.INFO)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _assets_dir() -> Path:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "assets")
        candidates.append(Path(sys.executable).resolve().parent / "assets")
    candidates.extend(
        [
            _project_root() / "assets",
            Path(__file__).resolve().parent / "assets",
            Path.cwd() / "assets",
        ]
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return _project_root() / "assets"


_TRAY_MENU_QSS = """
QMenu {
    background-color: #111111;
    color: #D5D5D5;
    border: 1px solid #262626;
    border-radius: 8px;
    padding: 5px;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 9.5pt;
}
QMenu::item {
    padding: 6px 26px 6px 10px;
    border-radius: 5px;
    background: transparent;
}
QMenu::item:selected {
    background-color: #1E1E1E;
    color: #FFFFFF;
}
QMenu::item:disabled {
    color: #6E6E6E;
    background: transparent;
}
QMenu::separator {
    height: 1px;
    background: #222222;
    margin: 4px 6px;
}
QMenu::icon {
    padding-left: 6px;
}
QMenu::indicator {
    width: 14px;
    height: 14px;
    margin-left: 4px;
}
"""


def compute_tray_menu_pos(
    cursor_x: int,
    cursor_y: int,
    menu_w: int,
    menu_h: int,
    avail_rect: tuple[int, int, int, int],
    screen_rect: tuple[int, int, int, int],
    margin: int = 6,
) -> tuple[int, int]:
    """Compute a screen- and taskbar-safe popup (x, y) strictly inside avail_rect."""
    a_left, a_top, a_w, a_h = avail_rect
    s_left, s_top, s_w, s_h = screen_rect
    a_right = a_left + a_w
    a_bottom = a_top + a_h
    s_right = s_left + s_w
    s_bottom = s_top + s_h

    taskbar_bottom = a_bottom < s_bottom
    taskbar_top = a_top > s_top
    taskbar_left = a_left > s_left
    taskbar_right = a_right < s_right

    if taskbar_bottom and cursor_y >= a_bottom - margin:
        y = a_bottom - menu_h - margin
    elif taskbar_top and cursor_y <= a_top + margin:
        y = a_top + margin
    elif cursor_y + menu_h > a_bottom - margin and (cursor_y - menu_h) >= a_top + margin:
        y = cursor_y - menu_h
    else:
        y = cursor_y

    if taskbar_right and cursor_x >= a_right - margin:
        x = a_right - menu_w - margin
    elif taskbar_left and cursor_x <= a_left + margin:
        x = a_left + margin
    else:
        x = cursor_x - (menu_w // 2) if (cursor_x + menu_w > a_right - margin) else cursor_x

    max_x = max(a_left + margin, a_right - menu_w - margin)
    max_y = max(a_top + margin, a_bottom - menu_h - margin)
    x = max(a_left + margin, min(max_x, x))
    y = max(a_top + margin, min(max_y, y))
    return int(x), int(y)


def _paint_up_arrow(painter: QPainter, cx: float, cy: float, radius: float, color: str) -> None:
    pen = QPen(QColor(color), max(1.8, radius * 0.28))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    top_y = cy - radius * 0.48
    bot_y = cy + radius * 0.48
    wing = radius * 0.44
    painter.drawLine(QPointF(cx, bot_y), QPointF(cx, top_y))
    path = QPainterPath()
    path.moveTo(cx - wing, top_y + wing * 0.92)
    path.lineTo(cx, top_y)
    path.lineTo(cx + wing, top_y + wing * 0.92)
    painter.drawPath(path)


def _make_update_menu_icon() -> QIcon:
    """Create a crisp sky-blue upward-arrow badge icon for the update menu item."""
    master = QPixmap(64, 64)
    master.fill(Qt.GlobalColor.transparent)
    p = QPainter(master)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#38BDF8"))
    p.drawEllipse(QRectF(4.0, 4.0, 56.0, 56.0))
    _paint_up_arrow(p, 32.0, 32.0, 26.0, "#0A0A0A")
    p.end()

    icon = QIcon()
    for sz in (16, 20, 24, 32):
        icon.addPixmap(
            master.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )
    return icon


def _make_tray_icon(
    base_png: Path,
    badge_color: str | None = None,
    badge_symbol: str | None = None,
) -> QIcon:
    canvas = 128
    if base_png.is_file():
        master = QPixmap(str(base_png)).scaled(
            canvas, canvas, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    else:
        master = QPixmap(canvas, canvas)
        master.fill(Qt.GlobalColor.transparent)
        bp = QPainter(master)
        bp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bp.setPen(Qt.PenStyle.NoPen)
        bp.setBrush(QColor("#FFFFFF"))
        bp.drawEllipse(QRectF(12.0, 12.0, 104.0, 104.0))
        bp.end()

    if badge_color:
        painter = QPainter(master)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # Outer dark cutout ring keeps the badge legible on both light and dark taskbars.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0A0A0A"))
        painter.drawEllipse(QRectF(62.0, 62.0, 64.0, 64.0))
        painter.setBrush(QColor(badge_color))
        painter.drawEllipse(QRectF(70.0, 70.0, 48.0, 48.0))
        if badge_symbol == "!":
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawRoundedRect(QRectF(90.0, 78.0, 8.0, 18.0), 4.0, 4.0)
            painter.drawEllipse(QRectF(90.0, 101.0, 8.0, 8.0))
        elif badge_symbol == "up":
            _paint_up_arrow(painter, 94.0, 94.0, 22.0, "#0A0A0A")
        painter.end()

    icon = QIcon()
    for sz in (16, 20, 24, 32, 48, 64):
        icon.addPixmap(
            master.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )
    return icon


def _is_whisper_engine(engine: object) -> bool:
    """Return True whether the active engine (direct or subprocess-wrapped) is Whisper."""
    return getattr(engine, "engine_kind", None) == "whisper" or isinstance(engine, WhisperEngine)


class PTaterApp(QObject):
    """Coordinates global hotkey, audio stream, Whisper, spaCy cleaner, UIA targeting, and UI."""

    _sig_hotkey = Signal()
    _sig_audio_level = Signal(float, float)
    _sig_audio_spectrum = Signal(object)
    _sig_partial_text = Signal(str, str, int)
    _sig_models_ready = Signal()
    _sig_startup_status = Signal(str)
    _sig_startup_error = Signal(str)
    _sig_finalize_done = Signal(str, str, float, str, str)
    _sig_finalize_error = Signal(str)
    _sig_vram_pressure = Signal(str)
    _sig_delivery_done = Signal(str, int)
    _sig_delivery_fallback = Signal(str, str, object)
    _sig_unload_done = Signal(str)
    _sig_update_state = Signal(str, bool, object)

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self._qt_app = app
        self._project_root = _project_root()
        self._assets = _assets_dir()
        self._app_icon_path = self._assets / ("potato.ico" if os.name == "nt" else "potato.png")
        self._pill_logo_path = self._assets / "potato.png"
        self._tray_base_png = self._assets / "potato_tray.png"

        self._config: AppConfig = load_config()
        self._store = HistoryStore()
        self._glossary = ContextualGlossaryStore()
        self._whisper = create_asr_engine(self._config, isolated=True)
        self._cleaner = PurposeBuiltCleaner()
        self._two_stage = TwoStageCleanupPipeline(self._cleaner)
        self._denoiser = NoiseSuppressor()

        self._state = "idle"
        self._startup_state = "loading"
        self._startup_status = "Warming models..."
        self._startup_error = ""
        self._preload_in_flight = False
        self._pending_asr_reload = False
        self._unload_lock = threading.Lock()
        self._recorder: AudioRecorder | None = None
        self._session: StreamingSession | None = None
        self._rolling_cleanup: RollingCleanupSession | None = None
        self._start_target: TargetSnapshot | None = None
        self._start_context: DictationContext | None = None
        self._last_finalize_context: DictationContext | None = None
        self._pending_metrics: dict[str, object] | None = None
        self._shutting_down = False
        self._pending_delivery: tuple[str, TargetSnapshot | None, TargetSnapshot | None] | None = None
        self._tray_icons: dict[tuple[str | None, str | None], QIcon] = {}
        self._staged_update: StagedUpdate | None = None
        self._update_check_in_flight = False
        self._update_status_text = f"Current version v{__version__}"
        self._pending_relaunch: StagedUpdate | None = None

        self._overlay = FloatingOverlay(
            icon_path=self._pill_logo_path,
            window_icon_path=self._app_icon_path,
        )
        self._history_dialog: HistoryDialog | None = None
        self._settings_dialog: SettingsDialog | None = None

        self._tray = QSystemTrayIcon(self)
        self._tray_menu = QMenu()
        self._toggle_action = QAction("Start Dictation", self)
        self._retry_load_action = QAction("Retry Model Load", self)
        self._update_action = QAction("Restart to Update", self)
        self._update_action.setIcon(_make_update_menu_icon())
        bold_font = self._update_action.font()
        bold_font.setBold(True)
        self._update_action.setFont(bold_font)
        self._update_action.setVisible(False)
        self._noise_actions: dict[str, QAction] = {}
        self._unload_action = QAction("AI Models Unloaded", self)
        self._unload_action.setEnabled(False)

        self._hotkey = GlobalHotkeyListener(
            self._config.hotkey_mode,
            self._config.hotkey_key,
            self._config.double_tap_ms,
            on_trigger=self._sig_hotkey.emit,
        )

        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(30_000)
        self._idle_timer.timeout.connect(self._check_idle_unload)

        self._update_timer = QTimer(self)
        self._update_timer.setInterval(6 * 60 * 60 * 1000)
        self._update_timer.timeout.connect(self._maybe_auto_check_updates)

        vram_info = query_nvidia_vram_mb()
        detected_vram = (
            vram_info[0]
            if vram_info is not None
            else float(getattr(self._two_stage.tier_info, "total_vram_mb", 0.0) or 0.0)
        )
        if detected_vram >= 19500.0:
            min_free_mb, external_spike_mb = 4096.0, 2048.0
        elif detected_vram >= 11000.0:
            min_free_mb, external_spike_mb = 1536.0, 1536.0
        else:
            min_free_mb, external_spike_mb = 768.0, 1024.0

        self._vram_monitor = VramPressureMonitor(
            is_loaded_fn=self._any_gpu_loaded,
            is_idle_fn=lambda: self._state == "idle",
            on_pressure_unload=self._sig_vram_pressure.emit,
            min_free_mb=min_free_mb,
            external_spike_mb=external_spike_mb,
        )

        self._wire_signals()
        self._setup_tray()

    def _wire_signals(self) -> None:
        self._sig_hotkey.connect(self._on_hotkey_triggered)
        self._sig_audio_level.connect(self._overlay.update_live_audio)
        self._sig_audio_spectrum.connect(self._overlay.update_live_spectrum)
        self._sig_partial_text.connect(self._overlay.update_live_transcript)
        self._sig_models_ready.connect(self._on_models_ready)
        self._sig_startup_status.connect(self._on_startup_status)
        self._sig_startup_error.connect(self._on_startup_error)
        self._sig_finalize_done.connect(self._on_finalize_done)
        self._sig_finalize_error.connect(self._on_finalize_error)
        self._sig_vram_pressure.connect(self._on_vram_pressure_unload)
        self._sig_delivery_done.connect(self._on_delivery_done)
        self._sig_delivery_fallback.connect(self._on_delivery_fallback)
        self._sig_unload_done.connect(self._on_unload_done)
        self._sig_update_state.connect(self._on_update_state)

        self._overlay.stop_requested.connect(self._stop_dictation)
        self._overlay.cancel_requested.connect(self._cancel_dictation)
        self._overlay.toggle_live_requested.connect(self._on_toggle_live_requested)
        self._overlay.paste_original_requested.connect(self._deliver_to_original)
        self._overlay.paste_current_requested.connect(self._deliver_to_current)
        self._overlay.copy_requested.connect(self._copy_pending)
        self._overlay.copy_raw_requested.connect(self._copy_raw_text)
        self._overlay.dismiss_requested.connect(self._dismiss_pending)

    def _setup_tray(self) -> None:
        if self._app_icon_path.is_file():
            self._qt_app.setWindowIcon(QIcon(str(self._app_icon_path)))
        self._update_tray_visuals()

        self._tray_menu.setStyleSheet(_TRAY_MENU_QSS)
        self._tray_menu.setWindowFlags(
            self._tray_menu.windowFlags()
            | Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self._tray_menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._update_action.triggered.connect(self._restart_to_update)
        self._update_action.setVisible(False)
        self._tray_menu.addAction(self._update_action)

        self._toggle_action.triggered.connect(self._on_hotkey_triggered)
        self._tray_menu.addAction(self._toggle_action)

        self._retry_load_action.triggered.connect(self._start_preload)
        self._retry_load_action.setVisible(False)
        self._tray_menu.addAction(self._retry_load_action)

        noise_menu = self._tray_menu.addMenu("Noise Cancellation")
        noise_menu.setStyleSheet(_TRAY_MENU_QSS)
        noise_group = QActionGroup(self)
        noise_group.setExclusive(True)
        current_noise = normalize_suppression_level(self._config.noise_suppression)
        for lvl in NOISE_SUPPRESSION_LEVELS:
            act = QAction(lvl.capitalize(), self)
            act.setCheckable(True)
            act.setChecked(lvl == current_noise)
            act.triggered.connect(lambda _chk=False, level=lvl: self._set_noise_suppression(level))
            noise_group.addAction(act)
            noise_menu.addAction(act)
            self._noise_actions[lvl] = act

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

        self._tray_menu.addSeparator()
        self._version_action = QAction(f"v{__version__}", self)
        self._version_action.setEnabled(False)
        self._tray_menu.addAction(self._version_action)

        if os.name != "nt":
            self._tray.setContextMenu(self._tray_menu)
        self._tray_menu.aboutToShow.connect(self._refresh_unload_action)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _get_tray_icon(self, badge_color: str | None, badge_symbol: str | None = None) -> QIcon:
        key = (badge_color, badge_symbol)
        icon = self._tray_icons.get(key)
        if icon is None:
            icon = _make_tray_icon(self._tray_base_png, badge_color, badge_symbol)
            self._tray_icons[key] = icon
        return icon

    def _update_tray_visuals(self) -> None:
        if self._state == "listening":
            self._tray.setIcon(self._get_tray_icon("#EF4444"))
            self._tray.setToolTip("P-Tater Listening")
            self._toggle_action.setText("Stop Dictation")
            self._retry_load_action.setVisible(False)
        elif self._state == "processing":
            self._tray.setIcon(self._get_tray_icon("#F59E0B"))
            self._tray.setToolTip("P-Tater Finalizing")
            self._toggle_action.setText("Finalizing...")
            self._retry_load_action.setVisible(False)
        else:
            hotkey_label = format_hotkey_display(self._config.hotkey_mode, self._config.hotkey_key)
            if self._startup_state == "loading":
                self._tray.setIcon(self._get_tray_icon("#F59E0B"))
                self._tray.setToolTip(f"P-Tater {self._startup_status}")
                self._toggle_action.setText("Warming Models...")
                self._retry_load_action.setVisible(False)
            elif self._startup_state == "error":
                self._tray.setIcon(self._get_tray_icon("#EF4444", "!"))
                self._tray.setToolTip("P-Tater Model load failed")
                self._toggle_action.setText("Retry Model Load")
                self._retry_load_action.setVisible(True)
            elif self._staged_update is not None:
                self._tray.setIcon(self._get_tray_icon("#38BDF8", "up"))
                self._tray.setToolTip(f"P-Tater Update Ready · v{self._staged_update.version}")
                self._toggle_action.setText(f"Start Dictation ({hotkey_label})")
                self._retry_load_action.setVisible(False)
            else:
                self._tray.setIcon(self._get_tray_icon(None))
                self._tray.setToolTip(f"P-Tater Ready ({hotkey_label})")
                self._toggle_action.setText(f"Start Dictation ({hotkey_label})")
                self._retry_load_action.setVisible(False)
        if self._staged_update is not None:
            self._update_action.setText(f"Restart to Update · v{self._staged_update.version}")
            self._update_action.setVisible(True)
            self._update_action.setEnabled(self._state == "idle")
        else:
            self._update_action.setVisible(False)
        self._refresh_unload_action()

    def _refresh_unload_action(self) -> None:
        if self._state != "idle":
            self._unload_action.setText("AI Models Active")
            self._unload_action.setEnabled(False)
        elif self._any_gpu_loaded():
            self._unload_action.setText("Unload AI Models (Free RAM/VRAM)")
            self._unload_action.setEnabled(True)
        else:
            self._unload_action.setText("AI Models Unloaded")
            self._unload_action.setEnabled(False)

    def _on_startup_status(self, message: str) -> None:
        if self._startup_state != "loading":
            return
        self._startup_status = message
        self._update_tray_visuals()

    def _on_models_ready(self) -> None:
        self._preload_in_flight = False
        self._startup_state = "ready"
        self._startup_status = "Ready"
        self._startup_error = ""
        if self._any_gpu_loaded():
            self._vram_monitor.mark_models_loaded()
        self._update_tray_visuals()

    def _on_startup_error(self, message: str) -> None:
        self._preload_in_flight = False
        self._startup_state = "error"
        self._startup_status = "Model load failed"
        self._startup_error = message
        self._update_tray_visuals()
        if self._state == "idle":
            self._overlay.show_status_flash(
                "Model load failed",
                duration_ms=2200,
                monitor_rect=get_cursor_monitor_work_rect(),
            )

    def _start_preload(self, *, unload_first: object | None = None) -> None:
        if self._preload_in_flight:
            if unload_first is not None:
                def _unload_prev() -> None:
                    with self._unload_lock:
                        unload_first.unload()

                threading.Thread(target=_unload_prev, name="PTaterUnloadPrevASR", daemon=True).start()
            return
        self._preload_in_flight = True
        self._startup_state = "loading"
        self._startup_status = "Warming models..."
        self._startup_error = ""
        self._update_tray_visuals()

        need_cleaner = bool(self._config.cleanup_enabled)
        need_whisper = self._config.preload_whisper
        need_denoiser = normalize_suppression_level(self._config.noise_suppression) != "off"
        need_gpu_cleanup = (
            self._config.cleanup_enabled
            and self._config.gpu_context_cleanup
            and self._two_stage.is_hardware_eligible()
        )
        asr_model_name = self._whisper.model_name

        def preload_worker() -> None:
            if unload_first is not None:
                try:
                    with self._unload_lock:
                        unload_first.unload()
                except Exception:
                    _LOG.exception("Failed unloading previous ASR engine before preload")
            retry_delays = (1.5, 3.0)
            last_exc: Exception | None = None
            for attempt in range(1, 4):
                try:
                    if need_cleaner:
                        self._cleaner.load()
                    if need_denoiser:
                        self._denoiser.load()
                    if hasattr(self._whisper, "ensure_model_files_on_disk"):
                        self._whisper.ensure_model_files_on_disk(on_status=self._sig_startup_status.emit)
                    if need_gpu_cleanup:
                        self._two_stage.ensure_assets_on_disk(on_status=self._sig_startup_status.emit)
                    if need_whisper:
                        self._sig_startup_status.emit(f"Loading {asr_model_name}...")
                        try:
                            self._whisper.load(on_status=self._sig_startup_status.emit)
                        except TypeError:
                            self._whisper.load()
                    self._sig_models_ready.emit()
                    return
                except Exception as exc:
                    last_exc = exc
                    _LOG.exception("Model preload attempt %d/3 failed", attempt)
                    if attempt < 3:
                        self._sig_startup_status.emit(f"Retrying load ({attempt + 1}/3)...")
                        time.sleep(retry_delays[attempt - 1])
            self._sig_startup_error.emit(str(last_exc) if last_exc else "Model load failed")

        threading.Thread(target=preload_worker, name="PTaterPreloadModels", daemon=True).start()

    def _ensure_tray_visible(self) -> None:
        if not self._shutting_down and not self._tray.isVisible():
            self._tray.show()

    def _reconcile_autostart(self) -> None:
        try:
            reconcile_autostart(self._config, self._project_root, save_fn=save_config)
        except Exception as exc:
            _LOG.warning("Failed to reconcile startup setting: %s", exc)

    def start(self) -> None:
        self._reconcile_autostart()
        self._hotkey.start()
        hotkey_err = getattr(self._hotkey, "last_error", None)
        if hotkey_err:
            _LOG.warning("Global hotkey listener warning: %s", hotkey_err)
        self._idle_timer.start()
        self._vram_monitor.start()
        self._start_preload()

        existing = load_staged_update()
        if existing is not None:
            self._staged_update = existing
            self._update_status_text = f"Update v{existing.version} ready"
            self._update_tray_visuals()

        self._update_timer.start()
        QTimer.singleShot(2_500, self._ensure_tray_visible)
        QTimer.singleShot(5_000, mark_boot_healthy)
        QTimer.singleShot(8_000, self._ensure_tray_visible)
        QTimer.singleShot(15_000, self._maybe_auto_check_updates)

    def _maybe_auto_check_updates(self) -> None:
        if (
            not self._config.auto_update
            or self._state != "idle"
            or self._update_check_in_flight
            or self._staged_update is not None
        ):
            return
        self._run_update_check(manual=False)

    def _run_update_check(self, manual: bool = False) -> None:
        if self._update_check_in_flight:
            return
        if not manual and self._state != "idle":
            return
        self._update_check_in_flight = True
        self._sig_update_state.emit("Checking for updates...", True, self._staged_update)

        def _worker() -> None:
            try:
                candidate = check_for_update()
                if candidate is None:
                    self._sig_update_state.emit("You are up to date", False, self._staged_update)
                    return
                if not manual and self._state != "idle":
                    self._sig_update_state.emit(
                        f"Update v{candidate.version} available", False, self._staged_update
                    )
                    return
                self._sig_update_state.emit(
                    f"Downloading v{candidate.version}...", True, self._staged_update
                )
                staged = stage_update(candidate)
                self._sig_update_state.emit(f"Update v{staged.version} ready", False, staged)
            except Exception as exc:
                _LOG.warning("Update check failed: %s", exc)
                self._sig_update_state.emit(
                    "Could not check for updates", False, self._staged_update
                )

        threading.Thread(target=_worker, name="PTaterUpdateCheck", daemon=True).start()

    def _on_update_state(self, status_text: str, checking: bool, staged: object) -> None:
        self._update_check_in_flight = bool(checking)
        self._update_status_text = status_text
        if isinstance(staged, StagedUpdate):
            self._staged_update = staged
        self._update_tray_visuals()
        if self._settings_dialog is not None:
            ready_ver = self._staged_update.version if self._staged_update is not None else None
            self._settings_dialog.set_update_status(
                status_text,
                checking=bool(checking),
                ready_version=ready_ver,
            )

    def _restart_to_update(self) -> None:
        if self._state != "idle" or self._staged_update is None:
            return
        staged = self._staged_update
        self._pending_relaunch = staged
        if staged.kind == "thin" and getattr(sys, "frozen", False):
            try:
                promote_staged_thin_update(staged)
            except Exception:
                _LOG.exception("Failed to promote staged thin update")
                self._pending_relaunch = None
                return
        self.shutdown()

    def _clear_pending_delivery(self) -> None:
        pending = self._pending_delivery
        self._pending_delivery = None
        if pending is not None:
            _, orig_t, curr_t = pending
            release_target_snapshot(orig_t)
            release_target_snapshot(curr_t)

    def shutdown(self) -> None:
        global _INSTANCE_LOCK_HANDLE
        self._shutting_down = True
        self._last_finalize_context = None
        self._vram_monitor.stop()
        self._idle_timer.stop()
        self._update_timer.stop()
        self._hotkey.stop()
        if self._session is not None:
            try:
                self._session.cancel()
            except Exception:
                pass
            self._session = None
        if self._rolling_cleanup is not None:
            try:
                self._rolling_cleanup.cancel()
            except Exception:
                pass
            self._rolling_cleanup = None
        if self._recorder is not None:
            try:
                if self._recorder.is_running:
                    self._recorder.stop()
            except Exception:
                pass
            self._recorder = None
        self._clear_pending_delivery()
        release_target_snapshot(self._start_target)
        self._start_target = None
        self._start_context = None
        self._overlay.close()
        if self._history_dialog is not None:
            self._history_dialog.close()
        if self._settings_dialog is not None:
            self._settings_dialog.close()
        self._unload_all_gpu_models("shutdown", blocking=True)
        self._cleaner.unload()
        self._denoiser.unload()
        if os.name != "nt":
            try:
                from ptater import platform_linux

                platform_linux.reap_all_clipboard_procs()
            except Exception:
                pass
        self._tray.hide()
        if _INSTANCE_LOCK_HANDLE is not None:
            if os.name == "nt":
                win32_api.close_handle(
                    _INSTANCE_LOCK_HANDLE if isinstance(_INSTANCE_LOCK_HANDLE, int) else None
                )
            else:
                try:
                    _INSTANCE_LOCK_HANDLE.close()
                except Exception:
                    pass
            _INSTANCE_LOCK_HANDLE = None
        if self._pending_relaunch is not None:
            relaunch = self._pending_relaunch
            self._pending_relaunch = None
            try:
                spawn_relaunch_process(relaunch, project_root=self._project_root)
            except Exception:
                _LOG.exception("Failed to spawn relaunch process for update v%s", relaunch.version)
        self._qt_app.quit()

    def _show_tray_menu(self) -> None:
        self._refresh_unload_action()
        self._tray_menu.ensurePolished()
        cursor = QCursor.pos()
        screen = QApplication.screenAt(cursor) or QApplication.primaryScreen()
        hint = self._tray_menu.sizeHint()
        if screen is not None:
            ag = screen.availableGeometry()
            sg = screen.geometry()
            x, y = compute_tray_menu_pos(
                cursor.x(),
                cursor.y(),
                hint.width(),
                hint.height(),
                (ag.left(), ag.top(), ag.width(), ag.height()),
                (sg.left(), sg.top(), sg.width(), sg.height()),
            )
            self._tray_menu.popup(QPoint(x, y))
        else:
            self._tray_menu.popup(cursor)
        self._tray_menu.activateWindow()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            if self._state == "idle":
                self._on_hotkey_triggered()
        elif reason == QSystemTrayIcon.ActivationReason.Context and os.name == "nt":
            self._show_tray_menu()

    def _on_hotkey_triggered(self) -> None:
        if self._state == "idle":
            if self._startup_state == "loading":
                self._overlay.show_status_flash(
                    self._startup_status or "Warming models...",
                    duration_ms=1100,
                    monitor_rect=get_cursor_monitor_work_rect(),
                )
                return
            if self._startup_state == "error":
                self._overlay.show_status_flash(
                    "Retrying model load...",
                    duration_ms=1100,
                    monitor_rect=get_cursor_monitor_work_rect(),
                )
                self._start_preload()
                return
            self._start_dictation()
        elif self._state == "listening":
            self._stop_dictation()

    def _start_dictation(self) -> None:
        try:
            self._clear_pending_delivery()
            release_target_snapshot(self._start_target)
            target = capture_focused_target()
            self._start_target = target
            self._start_context = build_dictation_context(target)
            if target is not None and target.is_text_input:
                def _capture_caret_context() -> None:
                    try:
                        before_text = read_text_before_caret(target, max_chars=220)
                        if before_text and self._start_target is target:
                            updated_ctx = build_dictation_context(target, before_text)
                            self._start_context = updated_ctx
                            if self._rolling_cleanup is not None:
                                self._rolling_cleanup.update_context(updated_ctx)
                    except Exception:
                        pass

                threading.Thread(
                    target=_capture_caret_context,
                    name="PTaterCaretContext",
                    daemon=True,
                ).start()
            monitor_rect = (
                self._start_target.monitor_work_rect
                if self._start_target and self._start_target.monitor_work_rect
                else get_cursor_monitor_work_rect()
            )

            denoiser_session = None
            noise_lvl = normalize_suppression_level(self._config.noise_suppression)
            if noise_lvl != "off":
                if self._denoiser.is_loaded:
                    denoiser_session = self._denoiser.create_session(noise_lvl)
                else:
                    threading.Thread(
                        target=self._denoiser.load,
                        name="PTaterWarmDenoiser",
                        daemon=True,
                    ).start()

            live_visible = not bool(self._config.hide_live_transcription)
            self._recorder = AudioRecorder(
                device=self._config.input_device,
                on_level=self._sig_audio_level.emit,
                on_spectrum=self._sig_audio_spectrum.emit,
                denoiser=denoiser_session,
            )
            use_rolling = bool(
                self._config.cleanup_enabled
                and self._config.gpu_context_cleanup
                and self._two_stage.is_hardware_eligible()
            )
            self._rolling_cleanup = (
                RollingCleanupSession(
                    self._two_stage,
                    context=self._start_context,
                    vocabulary=self._glossary.as_prompt_entries(),
                    use_gpu=True,
                    audio_slice_fn=make_recorder_slice_fn(self._recorder),
                )
                if use_rolling
                else None
            )
            self._session = StreamingSession(
                recorder=self._recorder,
                engine=self._whisper,
                on_partial_styled=self._sig_partial_text.emit,
                live_preview_enabled=live_visible,
                on_committed_words=(
                    self._rolling_cleanup.on_committed_words
                    if self._rolling_cleanup is not None
                    else None
                ),
            )
            self._recorder.start()
            self._session.start()
            self._state = "listening"
            self._update_tray_visuals()
            self._overlay.show_listening(monitor_rect=monitor_rect, live_visible=live_visible)

            if not self._whisper.is_loaded:
                def _warm_asr() -> None:
                    try:
                        self._whisper.load()
                    except Exception:
                        _LOG.exception("Lazy ASR model warm load failed")

                threading.Thread(target=_warm_asr, name="PTaterWarmASR", daemon=True).start()

            if (
                self._config.cleanup_enabled
                and self._config.gpu_context_cleanup
                and self._two_stage.is_hardware_eligible()
            ):
                self._two_stage.warm_async()
        except Exception as exc:
            _LOG.exception("Failed to start dictation")
            if self._session is not None:
                try:
                    self._session.cancel()
                except Exception:
                    pass
                self._session = None
            if self._rolling_cleanup is not None:
                try:
                    self._rolling_cleanup.cancel()
                except Exception:
                    pass
                self._rolling_cleanup = None
            if self._recorder is not None:
                try:
                    if self._recorder.is_running:
                        self._recorder.stop()
                except Exception:
                    pass
                self._recorder = None
            release_target_snapshot(self._start_target)
            self._start_target = None
            self._start_context = None
            self._state = "idle"
            self._update_tray_visuals()
            self._overlay.show_status_flash(f"Start error: {exc}", duration_ms=2400)

    def _on_toggle_live_requested(self, live_visible: bool) -> None:
        if self._session is not None:
            self._session.set_live_preview_enabled(live_visible)

    def _stop_dictation(self) -> None:
        if self._state != "listening" or self._session is None:
            return
        self._state = "processing"
        self._update_tray_visuals()
        label = "Cleaning..." if self._config.cleanup_enabled else "Finalizing..."
        self._overlay.show_processing(label)

        session = self._session
        self._session = None
        rolling = self._rolling_cleanup
        self._rolling_cleanup = None
        self._recorder = None
        context = self._start_context
        self._last_finalize_context = context
        self._start_context = None
        vocab_entries = self._glossary.as_prompt_entries()
        cleanup_enabled = self._config.cleanup_enabled
        use_gpu_cleanup = bool(
            self._config.gpu_context_cleanup and self._two_stage.is_hardware_eligible()
        )
        pause_s = self._config.pause_threshold_s
        long_pause_s = self._config.long_pause_threshold_s
        stop_ts = time.monotonic()
        asr_engine_kind = getattr(self._whisper, "engine_kind", None) or (
            "whisper" if _is_whisper_engine(self._whisper) else "parakeet"
        )
        asr_model_name = str(getattr(self._whisper, "model_name", "") or "")
        live_preview_on = not bool(self._config.hide_live_transcription)

        def worker() -> None:
            try:
                raw_text, words, duration_s = session.finalize()
                full_audio = getattr(session, "last_full_audio", None)
                audio_slice_fn = make_array_slice_fn(full_audio)
                asr_stats = dict(getattr(session, "last_finalize_stats", None) or {})
                asr_device = str(getattr(self._whisper, "device", "") or "")
                if not raw_text.strip():
                    _LOG.info("Finalize returned empty raw transcript (duration=%.1fs)", duration_s)
                    if rolling is not None:
                        rolling.cancel()
                    self._pending_metrics = None
                    self._sig_finalize_done.emit("", "", duration_s, "empty", "")
                    return
                cleanup_tel: CleanupTelemetry | None = None
                if cleanup_enabled:
                    if rolling is not None:
                        clean_res = rolling.finalize(
                            raw_text,
                            words=words,
                            pause_s=pause_s,
                            long_pause_s=long_pause_s,
                            use_gpu=use_gpu_cleanup,
                            context=context,
                            vocabulary=vocab_entries,
                            audio_slice_fn=audio_slice_fn,
                        )
                        cleanup_tel = getattr(rolling, "last_telemetry", None)
                    else:
                        clean_res = self._two_stage.clean_final(
                            raw_text,
                            words=words,
                            pause_s=pause_s,
                            long_pause_s=long_pause_s,
                            use_gpu=use_gpu_cleanup,
                            context=context,
                            vocabulary=vocab_entries,
                            audio_slice_fn=audio_slice_fn,
                        )
                        cleanup_tel = getattr(self._two_stage, "last_telemetry", None)
                    self._pending_metrics = {
                        "stop_ts": stop_ts,
                        "duration_s": duration_s,
                        "raw_words": len(raw_text.split()),
                        "clean_words": len(clean_res.text.split()),
                        "mode": "cleaned",
                        "asr_engine": asr_engine_kind,
                        "asr_model": asr_model_name,
                        "asr_device": asr_device,
                        "live_preview": live_preview_on,
                        "cleanup_tier": self._two_stage.tier_info.tier,
                        "cleanup_model": str(getattr(self._two_stage.tier_info, "filename", "") or ""),
                        "asr_stats": asr_stats,
                        "cleanup_tel": cleanup_tel,
                        "guardrail_notes": clean_res.guardrail_notes,
                    }
                    self._sig_finalize_done.emit(
                        raw_text,
                        clean_res.text,
                        duration_s,
                        "cleaned",
                        clean_res.guardrail_notes,
                    )
                else:
                    if rolling is not None:
                        rolling.cancel()
                    self._pending_metrics = {
                        "stop_ts": stop_ts,
                        "duration_s": duration_s,
                        "raw_words": len(raw_text.split()),
                        "clean_words": len(raw_text.split()),
                        "mode": "raw",
                        "asr_engine": asr_engine_kind,
                        "asr_model": asr_model_name,
                        "asr_device": asr_device,
                        "live_preview": live_preview_on,
                        "cleanup_tier": "off",
                        "cleanup_model": "",
                        "asr_stats": asr_stats,
                        "cleanup_tel": None,
                        "guardrail_notes": "",
                    }
                    self._sig_finalize_done.emit(raw_text, raw_text, duration_s, "raw", "")
            except Exception as exc:
                _LOG.exception("Error finalizing dictation")
                self._pending_metrics = None
                self._sig_finalize_error.emit(str(exc))
            finally:
                session.last_full_audio = None

        threading.Thread(target=worker, name="PTaterFinalize", daemon=True).start()

    def _cancel_dictation(self) -> None:
        if self._state != "listening":
            return
        session = self._session
        self._session = None
        rolling = self._rolling_cleanup
        self._rolling_cleanup = None
        self._recorder = None
        release_target_snapshot(self._start_target)
        self._start_target = None
        self._start_context = None
        self._state = "idle"
        self._update_tray_visuals()
        self._overlay.hide(animate=True)
        self._apply_pending_asr_reload()

        if rolling is not None:
            rolling.cancel()
        if session is not None:
            threading.Thread(target=session.cancel, name="PTaterCancel", daemon=True).start()

    def _on_finalize_error(self, error_msg: str) -> None:
        release_target_snapshot(self._start_target)
        self._start_target = None
        self._start_context = None
        self._last_finalize_context = None
        self._state = "idle"
        self._update_tray_visuals()
        self._overlay.show_status_flash(f"Error: {error_msg[:60]}", duration_ms=2600)
        self._apply_pending_asr_reload()

    def _paste_into_target(self, target: TargetSnapshot | None, text: str, need_refocus: bool) -> bool:
        if target is not None:
            if need_refocus:
                if not refocus_target(target):
                    return False
            elif not is_target_foreground(target):
                # WHY: Target window can disappear or lose focus in the milliseconds between
                # _on_finalize_done and this worker thread; refuse to send Ctrl+V into the void.
                return False
        char_before = read_char_before_caret(target)
        spaced_text = self._cleaner.format_for_caret(text, char_before)
        proc_lower = target.process_name.lower() if target else ""
        is_terminal = bool(proc_lower in TERMINAL_PROCESSES)
        use_ctrl_shift_v = bool(os.name == "nt" and proc_lower in WIN_CTRL_SHIFT_V_TERMINALS)
        return paste_text_preserving_clipboard(
            spaced_text,
            is_terminal=is_terminal,
            use_ctrl_shift_v=use_ctrl_shift_v,
        )

    def _on_delivery_done(self, flash_msg: str, duration_ms: int) -> None:
        if not flash_msg:
            self._overlay.hide(animate=True)
            return
        self._overlay.show_status_flash(
            flash_msg,
            duration_ms=duration_ms,
            monitor_rect=get_cursor_monitor_work_rect(),
        )

    def _on_delivery_fallback(self, text: str, orig_label: str, fallback_curr: object) -> None:
        curr_snap = fallback_curr if isinstance(fallback_curr, TargetSnapshot) else None
        self._clear_pending_delivery()
        can_paste_curr = bool(curr_snap is not None and curr_snap.is_text_input)
        self._pending_delivery = (text, None, curr_snap)
        self._overlay.show_confirm_delivery(
            final_text=text,
            original_label=orig_label or "Original Input",
            original_alive=False,
            current_label=curr_snap.display_label if curr_snap is not None else "Current Input",
            can_paste_original=False,
            can_paste_current=can_paste_curr,
            copied_to_clipboard=True,
        )

    def _deliver_async(
        self,
        *,
        target: TargetSnapshot | None,
        text: str,
        need_refocus: bool,
        success_msg: str,
        fallback_msg: str = "Copied to clipboard",
        fallback_duration_ms: int = 850,
        resolve_current_if_dead: bool = False,
        release_targets: tuple[TargetSnapshot | None, ...] = (),
        metrics_ctx: dict[str, object] | None = None,
    ) -> None:
        excluded_hwnds = self._overlay.window_handles()
        orig_label = target.display_label if target is not None else "Original Input"

        def worker() -> None:
            extra_target: TargetSnapshot | None = None
            transferred_target: TargetSnapshot | None = None
            t_deliver = time.monotonic()
            try:
                active_target = target
                if resolve_current_if_dead and (active_target is None or not is_target_alive(active_target)):
                    live_curr = capture_focused_target()
                    if live_curr is not None:
                        if int(live_curr.hwnd) not in excluded_hwnds:
                            active_target = live_curr
                            extra_target = live_curr
                        else:
                            release_target_snapshot(live_curr)
                if active_target is not None and self._paste_into_target(
                    active_target, text, need_refocus=need_refocus
                ):
                    self._sig_delivery_done.emit("", 0)
                    return

                # WHY: Never flash a brief toast and vanish when a target disappears during
                # processing. Copy immediately and show the persistent recovery card so the
                # user never loses the dictated text.
                write_clipboard_text(text)
                _LOG.warning("Paste delivery fell back to recovery prompt (target=%s)", orig_label)
                fallback_curr: TargetSnapshot | None = None
                try:
                    probe = capture_focused_target()
                    if probe is not None:
                        if int(probe.hwnd) not in excluded_hwnds and probe.is_text_input:
                            fallback_curr = probe
                            transferred_target = probe
                        else:
                            release_target_snapshot(probe)
                except Exception:
                    fallback_curr = None
                self._sig_delivery_fallback.emit(text, orig_label, fallback_curr)
            except Exception:
                _LOG.exception("Failed during async paste delivery")
                write_clipboard_text(text)
                self._sig_delivery_fallback.emit(text, orig_label, None)
            finally:
                if metrics_ctx is not None:
                    self._emit_metrics(metrics_ctx, delivery_ms=(time.monotonic() - t_deliver) * 1000.0)
                seen: set[int] = set()
                if transferred_target is not None:
                    seen.add(id(transferred_target))
                for snap in (*release_targets, target, extra_target):
                    if snap is not None and id(snap) not in seen:
                        seen.add(id(snap))
                        release_target_snapshot(snap)

        threading.Thread(target=worker, name="PTaterDeliver", daemon=True).start()

    @staticmethod
    def _emit_metrics(ctx: dict[str, object], *, delivery_ms: float = 0.0) -> None:
        try:
            stop_ts = float(ctx.get("stop_ts") or 0.0)
            total_ms = (time.monotonic() - stop_ts) * 1000.0 if stop_ts > 0.0 else 0.0
            asr_stats = ctx.get("asr_stats")
            if not isinstance(asr_stats, dict):
                asr_stats = {}
            tel = ctx.get("cleanup_tel")
            if not isinstance(tel, CleanupTelemetry):
                tel = CleanupTelemetry()
            record_dictation_metrics(
                DictationMetrics(
                    duration_s=round(float(ctx.get("duration_s") or 0.0), 3),
                    raw_words=int(ctx.get("raw_words") or 0),
                    clean_words=int(ctx.get("clean_words") or 0),
                    mode=str(ctx.get("mode") or ""),
                    asr_engine=str(ctx.get("asr_engine") or ""),
                    asr_model=str(ctx.get("asr_model") or ""),
                    asr_device=str(ctx.get("asr_device") or ""),
                    live_preview=bool(ctx.get("live_preview", False)),
                    cleanup_tier=str(ctx.get("cleanup_tier") or ""),
                    cleanup_model=str(ctx.get("cleanup_model") or ""),
                    llama_fast_flags=bool(tel.fast_flags),
                    asr_join_ms=round(float(asr_stats.get("join_ms") or 0.0), 2),
                    asr_tail_ms=round(float(asr_stats.get("tail_ms") or 0.0), 2),
                    asr_total_ms=round(float(asr_stats.get("total_ms") or 0.0), 2),
                    asr_used_full_audio=bool(asr_stats.get("used_full_audio", False)),
                    rolling_blocks=int(tel.rolling_blocks),
                    rolling_join_ms=round(float(tel.rolling_join_ms), 2),
                    tail_words=int(tel.tail_words),
                    cleanup_tail_ms=round(float(tel.cleanup_tail_ms), 2),
                    reconcile_ran=bool(tel.reconcile_ran),
                    reconcile_reason=str(tel.reconcile_reason),
                    reconcile_ms=round(float(tel.reconcile_ms), 2),
                    cleanup_retries=int(tel.retries),
                    cleanup_total_ms=round(float(tel.total_ms), 2),
                    llama_calls=int(tel.llama_calls),
                    llama_prompt_tokens=int(tel.prompt_tokens),
                    llama_cached_tokens=int(tel.cached_tokens),
                    llama_predicted_tokens=int(tel.predicted_tokens),
                    llama_prompt_ms=round(float(tel.prompt_ms), 2),
                    llama_predicted_ms=round(float(tel.predicted_ms), 2),
                    llama_tok_per_s=round(float(tel.tok_per_s), 2),
                    delivery_ms=round(float(delivery_ms), 2),
                    total_stop_to_paste_ms=round(float(total_ms), 2),
                    guardrail_notes=str(ctx.get("guardrail_notes") or ""),
                )
            )
        except Exception:
            _LOG.exception("Failed emitting dictation metrics")

    def _maybe_learn_glossary(
        self,
        raw_text: str,
        final_text: str,
        mode: str,
        context: DictationContext | None,
    ) -> None:
        if (
            self._shutting_down
            or mode != "cleaned"
            or not self._config.gpu_context_cleanup
            or not self._two_stage.is_loaded
        ):
            return

        def _learn() -> None:
            entries = self._two_stage.learn_glossary_terms(raw_text, final_text, context=context)
            learned: list[str] = []
            for term, hint in entries:
                if self._glossary.upsert(term, hint):
                    learned.append(f"{term} ({hint})")
            if learned:
                _LOG.info("Learned contextual glossary terms: %s", ", ".join(learned))

        threading.Thread(target=_learn, name="PTaterLearnGlossary", daemon=True).start()

    def _on_finalize_done(
        self,
        raw_text: str,
        final_text: str,
        duration_s: float,
        mode: str,
        guardrail_notes: str,
    ) -> None:
        start_target = self._start_target
        self._start_target = None
        learn_ctx = self._last_finalize_context
        self._last_finalize_context = None
        metrics_ctx = self._pending_metrics
        self._pending_metrics = None
        self._state = "idle"
        self._update_tray_visuals()
        if self._any_gpu_loaded():
            self._vram_monitor.mark_models_loaded()

        if not final_text.strip():
            release_target_snapshot(start_target)
            self._overlay.hide(animate=True)
            self._apply_pending_asr_reload()
            return

        current_target: TargetSnapshot | None = None
        handed_to_delivery = False
        delivery_ok = False
        try:
            try:
                current_target = capture_focused_target()
            except Exception:
                _LOG.exception("Failed capturing focused target during finalize")
                current_target = None

            target_app = start_target.app_name if start_target else (current_target.app_name if current_target else "")
            target_label = start_target.display_label if start_target else (current_target.display_label if current_target else "Unknown")
            if learn_ctx is None:
                learn_ctx = DictationContext(app_name=target_app, window_title=target_label)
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

            orig_alive = is_target_alive(start_target)
            action = decide_delivery_action(start_target, current_target, orig_alive)

            if action == "paste_original" and start_target is not None:
                same_spot = is_same_target(start_target, current_target)
                self._overlay.hide(animate=True)
                handed_to_delivery = True
                delivery_ok = True
                self._deliver_async(
                    target=start_target,
                    text=final_text,
                    need_refocus=not same_spot,
                    success_msg=f"Pasted to {start_target.display_label}",
                    release_targets=(start_target, current_target),
                    metrics_ctx=metrics_ctx,
                )
                return

            if action == "paste_current" and current_target is not None:
                self._overlay.hide(animate=True)
                handed_to_delivery = True
                delivery_ok = True
                self._deliver_async(
                    target=current_target,
                    text=final_text,
                    need_refocus=False,
                    success_msg=f"Pasted to {current_target.display_label}",
                    release_targets=(start_target, current_target),
                    metrics_ctx=metrics_ctx,
                )
                return

            if metrics_ctx is not None:
                self._emit_metrics(metrics_ctx, delivery_ms=0.0)
            copied_now = False
            if action in ("prompt_copy_only", "prompt_closed_with_current"):
                # WHY: When the original window is already gone, copy immediately so the
                # transcript is safe even if the user dismisses or ignores the recovery card.
                copied_now = bool(write_clipboard_text(final_text))
            curr_label = current_target.display_label if current_target else "Current Input"
            orig_label = start_target.display_label if start_target else "Original Input"
            handed_to_delivery = True
            delivery_ok = True
            self._pending_delivery = (final_text, start_target, current_target)
            self._overlay.show_confirm_delivery(
                final_text=final_text,
                original_label=orig_label,
                original_alive=orig_alive,
                current_label=curr_label,
                can_paste_original=(action == "prompt_both"),
                can_paste_current=(action in ("prompt_both", "prompt_closed_with_current")),
                copied_to_clipboard=copied_now,
            )
        except Exception as exc:
            _LOG.exception("Failed during _on_finalize_done")
            write_clipboard_text(final_text)
            self._overlay.show_status_flash(f"Copied (delivery error: {str(exc)[:32]})", duration_ms=2400)
        finally:
            if not handed_to_delivery:
                release_target_snapshot(start_target)
                release_target_snapshot(current_target)
            if delivery_ok:
                self._maybe_learn_glossary(raw_text, final_text, mode, learn_ctx)
            self._apply_pending_asr_reload()

    def _deliver_to_original(self) -> None:
        if not self._pending_delivery:
            return
        text, orig_target, curr_target = self._pending_delivery
        self._pending_delivery = None
        self._overlay.hide()
        self._deliver_async(
            target=orig_target,
            text=text,
            need_refocus=True,
            success_msg=f"Pasted to {orig_target.display_label}" if orig_target else "Pasted",
            fallback_msg="Original unavailable; copied to clipboard",
            fallback_duration_ms=1600,
            release_targets=(orig_target, curr_target),
        )

    def _deliver_to_current(self) -> None:
        if not self._pending_delivery:
            return
        text, orig_target, saved_curr = self._pending_delivery
        self._pending_delivery = None
        self._overlay.hide()
        self._deliver_async(
            target=saved_curr,
            text=text,
            need_refocus=True,
            success_msg=f"Pasted to {saved_curr.display_label}" if saved_curr else "Pasted",
            fallback_msg="Copied to clipboard",
            fallback_duration_ms=1600,
            resolve_current_if_dead=True,
            release_targets=(orig_target, saved_curr),
        )

    def _copy_pending(self) -> None:
        if not self._pending_delivery:
            return
        text, _, _ = self._pending_delivery
        self._clear_pending_delivery()
        write_clipboard_text(text)
        self._overlay.show_status_flash("Copied to clipboard")

    def _copy_raw_text(self, raw_text: str) -> None:
        if raw_text.strip():
            write_clipboard_text(raw_text)

    def _dismiss_pending(self) -> None:
        self._clear_pending_delivery()
        self._overlay.hide()

    def _set_noise_suppression(self, level: str) -> None:
        norm = normalize_suppression_level(level)
        self._config.noise_suppression = norm
        save_config(self._config)
        for key, act in self._noise_actions.items():
            act.setChecked(key == norm)
        if norm == "off":
            if self._state == "idle":
                self._denoiser.unload()
        elif not self._denoiser.is_loaded:
            threading.Thread(target=self._denoiser.load, name="PTaterLoadDenoiser", daemon=True).start()

    def _open_history(self) -> None:
        if self._history_dialog is None:
            self._history_dialog = HistoryDialog(self._store, icon_path=self._app_icon_path)
            self._history_dialog.open_settings_requested.connect(self._open_settings)
        else:
            self._history_dialog.reload()
        self._history_dialog.show()
        self._history_dialog.raise_()
        self._history_dialog.activateWindow()

    def _open_settings(self) -> None:
        if self._settings_dialog is None:
            dlg = SettingsDialog(self._config, self._project_root, icon_path=self._app_icon_path)
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
            dlg.capture_active_changed.connect(self._hotkey.set_suspended)
            dlg.config_saved.connect(self._on_config_saved)
            dlg.check_updates_requested.connect(lambda: self._run_update_check(manual=True))
            dlg.restart_to_update_requested.connect(self._restart_to_update)
            dlg.open_history_requested.connect(self._open_history)
            self._settings_dialog = dlg
        else:
            if not self._settings_dialog.isVisible():
                self._settings_dialog.reload_from_config(self._config)
        ready_ver = self._staged_update.version if self._staged_update is not None else None
        self._settings_dialog.set_update_status(
            self._update_status_text,
            checking=self._update_check_in_flight,
            ready_version=ready_ver,
        )
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def _apply_pending_asr_reload(self) -> None:
        if not self._pending_asr_reload or self._state != "idle":
            return
        self._pending_asr_reload = False
        want_whisper = normalize_asr_engine(self._config.asr_engine) == "whisper"
        want_model = self._config.whisper_model if want_whisper else self._config.parakeet_model
        current_is_whisper = _is_whisper_engine(self._whisper)
        if want_whisper == current_is_whisper and self._whisper.model_name == want_model:
            return
        old_engine = self._whisper
        self._whisper = create_asr_engine(self._config, isolated=True)
        if self._config.preload_whisper:
            self._start_preload(unload_first=old_engine)
        else:
            def _unload_old() -> None:
                with self._unload_lock:
                    old_engine.unload()

            threading.Thread(target=_unload_old, name="PTaterUnloadOldASR", daemon=True).start()

    def _on_config_saved(self, new_cfg: AppConfig) -> None:
        self._config = new_cfg
        save_config(self._config)
        norm_noise = normalize_suppression_level(self._config.noise_suppression)
        for key, act in self._noise_actions.items():
            act.setChecked(key == norm_noise)
        if norm_noise == "off":
            if self._state == "idle":
                self._denoiser.unload()
        elif not self._denoiser.is_loaded:
            threading.Thread(target=self._denoiser.load, name="PTaterLoadDenoiser", daemon=True).start()
        self._hotkey.reconfigure(
            self._config.hotkey_mode,
            self._config.hotkey_key,
            self._config.double_tap_ms,
        )
        want_whisper = normalize_asr_engine(self._config.asr_engine) == "whisper"
        want_model = self._config.whisper_model if want_whisper else self._config.parakeet_model
        current_is_whisper = _is_whisper_engine(self._whisper)
        if want_whisper != current_is_whisper or self._whisper.model_name != want_model:
            self._pending_asr_reload = True
            if self._state == "idle":
                self._apply_pending_asr_reload()
        if (not self._config.gpu_context_cleanup or not self._config.cleanup_enabled) and self._state == "idle":
            if self._two_stage.is_loaded:
                def _unload_two_stage() -> None:
                    with self._unload_lock:
                        self._two_stage.unload()
                    self._sig_unload_done.emit("config_disabled")

                threading.Thread(target=_unload_two_stage, name="PTaterUnloadLookback", daemon=True).start()
            elif not self._any_gpu_loaded():
                self._vram_monitor.mark_models_unloaded()
        self._update_tray_visuals()

    def _any_gpu_loaded(self) -> bool:
        return bool(self._whisper.is_loaded or self._two_stage.is_loaded)

    def _on_unload_done(self, reason: str) -> None:
        del reason
        if not self._any_gpu_loaded():
            self._vram_monitor.mark_models_unloaded()
        self._refresh_unload_action()

    def _unload_all_gpu_models(self, reason: str, *, blocking: bool = False) -> None:
        def _do_unload() -> None:
            with self._unload_lock:
                self._whisper.unload()
                self._two_stage.unload()
            _LOG.info("Unloaded GPU models (%s)", reason)
            if not blocking:
                self._sig_unload_done.emit(reason)

        if blocking:
            _do_unload()
            self._vram_monitor.mark_models_unloaded()
            return
        threading.Thread(target=_do_unload, name="PTaterUnloadGPU", daemon=True).start()

    def _on_vram_pressure_unload(self, reason: str) -> None:
        if self._state != "idle":
            return
        self._unload_all_gpu_models(reason)

    def _unload_models_now(self) -> None:
        if self._state != "idle" or not self._any_gpu_loaded():
            self._refresh_unload_action()
            return
        self._unload_action.setText("Unloading AI Models...")
        self._unload_action.setEnabled(False)
        self._unload_all_gpu_models("manual")

    def _check_idle_unload(self) -> None:
        mins = self._config.idle_unload_minutes
        if mins <= 0 or self._state != "idle" or not self._any_gpu_loaded():
            return
        last_used = max(
            self._whisper.last_used_ts if self._whisper.is_loaded else 0.0,
            self._two_stage.last_used_ts if self._two_stage.is_loaded else 0.0,
        )
        if last_used > 0.0 and (time.monotonic() - last_used) >= (mins * 60):
            self._unload_all_gpu_models("idle_timeout")


_INSTANCE_LOCK_HANDLE: object | None = None


def _acquire_single_instance_mutex() -> int | None:
    global _INSTANCE_LOCK_HANDLE
    if os.name != "nt":
        import fcntl

        lock_path = get_runtime_dir() / "p-tater.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return None
        fh.seek(0)
        fh.truncate(0)
        fh.write(str(os.getpid()))
        fh.flush()
        _INSTANCE_LOCK_HANDLE = fh
        return fh.fileno()
    handle = win32_api.create_single_instance_mutex("Local\\PTaterDictationSingleInstance")
    if handle is None:
        return None
    _INSTANCE_LOCK_HANDLE = handle
    return handle


def run_tray_app() -> int:
    os.environ["PYTHONNOUSERSITE"] = "1"
    _configure_logging()
    mutex_handle = _acquire_single_instance_mutex()
    if mutex_handle is None:
        return 0
    win32_api.set_app_user_model_id(APP_USER_MODEL_ID)
    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("P-Tater")
    qt_app.setApplicationDisplayName("P-Tater")
    qt_app.setApplicationVersion(__version__)
    qt_app.setOrganizationName("P-Tater")
    qt_app.setDesktopFileName("p-tater")
    qt_app.setQuitOnLastWindowClosed(False)
    controller = PTaterApp(qt_app)
    controller.start()
    return qt_app.exec()
