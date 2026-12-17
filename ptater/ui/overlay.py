"""Fluid monochrome floating dictation capsule, fading ticker, and focus-safe delivery prompt."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPaintEvent,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class _FluidWaveformWidget(QWidget):
    """Smooth 7-bar animated monochrome audio waveform."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target_level = 0.0
        self._display_level = 0.0
        self._phase = 0.0
        self.setFixedSize(44, 22)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._target_level = 0.0
        self._display_level = 0.0
        self._anim_timer.start()

    def stop(self) -> None:
        self._anim_timer.stop()

    def set_level(self, level: float) -> None:
        self._target_level = max(0.0, min(1.0, float(level)))

    def _tick(self) -> None:
        self._display_level += (self._target_level - self._display_level) * 0.35
        self._phase += 0.24
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)

        bar_count = 7
        bar_w = 3.0
        gap = 3.5
        total_w = bar_count * bar_w + (bar_count - 1) * gap
        start_x = (self.width() - total_w) / 2.0
        max_h = float(self.height() - 4)

        active = self._display_level > 0.03
        for i in range(bar_count):
            envelope = 1.0 - abs(i - 3) * 0.16
            wave = 0.65 + 0.35 * math.sin(self._phase + i * 0.85)
            amp = self._display_level * envelope * wave
            h = max(3.5, 3.5 + max_h * min(1.0, amp))
            x = start_x + i * (bar_w + gap)
            y = (self.height() - h) / 2.0
            color = QColor("#FFFFFF") if active else QColor("#4A4A52")
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x, y, bar_w, h), 1.5, 1.5)


class _ScrollingTickerWidget(QWidget):
    """Right-anchored live transcript ticker with smooth horizontal glide and left-edge fade."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._text = "Listening..."
        self._font = QFont("Segoe UI", 10)
        self._font.setWeight(QFont.Weight.Medium)
        self._target_scroll = 0.0
        self._current_scroll = 0.0
        self.setMinimumHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._glide_timer = QTimer(self)
        self._glide_timer.setInterval(33)
        self._glide_timer.timeout.connect(self._tick)

    def set_text(self, text: str) -> None:
        cleaned = " ".join(text.split()) or "Listening..."
        if cleaned == self._text:
            return
        self._text = cleaned
        fm = QFontMetrics(self._font)
        text_w = fm.horizontalAdvance(self._text)
        avail = max(10, self.width() - 10)
        self._target_scroll = max(0.0, float(text_w - avail))
        if not self._glide_timer.isActive():
            self._glide_timer.start()
        self.update()

    def reset(self, placeholder: str = "Listening...") -> None:
        self._text = placeholder
        self._target_scroll = 0.0
        self._current_scroll = 0.0
        self._glide_timer.stop()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        fm = QFontMetrics(self._font)
        text_w = fm.horizontalAdvance(self._text)
        avail = max(10, self.width() - 10)
        self._target_scroll = max(0.0, float(text_w - avail))
        self._current_scroll = self._target_scroll

    def _tick(self) -> None:
        diff = self._target_scroll - self._current_scroll
        if abs(diff) < 0.6:
            self._current_scroll = self._target_scroll
            self._glide_timer.stop()
        else:
            self._current_scroll += diff * 0.28
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setFont(self._font)

        fm = QFontMetrics(self._font)
        text_w = fm.horizontalAdvance(self._text)
        right_pad = 6
        avail = max(10, self.width() - right_pad)

        if text_w <= avail:
            draw_x = 4
        else:
            # Pin newest words cleanly on the right while older words glide off left.
            draw_x = int(round(avail - text_w + (self._target_scroll - self._current_scroll)))

        baseline_y = (self.height() + fm.ascent() - fm.descent()) // 2
        painter.setClipRect(self.rect())

        if text_w > avail:
            grad = QLinearGradient(0, 0, self.width(), 0)
            fade_stop = min(0.32, 48.0 / max(1.0, float(self.width())))
            grad.setColorAt(0.0, QColor(255, 255, 255, 0))
            grad.setColorAt(fade_stop, QColor(255, 255, 255, 255))
            grad.setColorAt(1.0, QColor(255, 255, 255, 255))
            painter.setPen(QColor("#FFFFFF"))
            painter.setBrush(grad)
            # Render onto a transparent composition with DestinationIn gradient mask via pen/layer.
            from PySide6.QtGui import QImage

            dpr = self.devicePixelRatioF() or 1.0
            buf = QImage(
                max(1, int(round(self.width() * dpr))),
                max(1, int(round(self.height() * dpr))),
                QImage.Format.Format_ARGB32_Premultiplied,
            )
            buf.setDevicePixelRatio(dpr)
            buf.fill(Qt.GlobalColor.transparent)
            bp = QPainter(buf)
            bp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            bp.setFont(self._font)
            bp.setPen(QColor("#FFFFFF"))
            bp.drawText(draw_x, baseline_y, self._text)
            bp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            bp.fillRect(0, 0, self.width(), self.height(), grad)
            bp.end()
            painter.drawImage(0, 0, buf)
        else:
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(draw_x, baseline_y, self._text)


class FloatingOverlay(QWidget):
    """Fluid monochrome floating capsule with target-monitor placement and safe focus control."""

    stop_requested = Signal()
    cancel_requested = Signal()
    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    copy_raw_requested = Signal(str)
    dismiss_requested = Signal()
    position_changed = Signal(int, int)

    def __init__(self, icon_path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._focusable = False
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._drag_offset: QPoint | None = None
        self._drawer_open = False
        self._state = "hidden"
        self._pulse_on = True
        self._active_work_rect: tuple[int, int, int, int] | None = None
        self._bottom_anchor_y: int | None = None

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(480)
        self._pulse_timer.timeout.connect(self._toggle_pulse)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self.hide)

        self._build_ui(icon_path)
        self.setFixedWidth(540)

        self._copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self)
        self._copy_shortcut.activated.connect(self._handle_ctrl_c)

    def _build_ui(self, icon_path: Path | None) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        self._card = QFrame(self)
        self._card.setObjectName("Card")
        self._card.setStyleSheet(
            """
            #Card {
                background-color: rgba(10, 10, 12, 244);
                border: 1px solid #26262C;
                border-radius: 22px;
            }
            QLabel {
                color: #FFFFFF;
                background: transparent;
            }
            QPushButton {
                background-color: #18181C;
                color: #FFFFFF;
                border: 1px solid #2E2E36;
                border-radius: 14px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #25252B;
                border-color: #4A4A56;
            }
            QPushButton#CircleBtn {
                padding: 0px;
                border-radius: 14px;
                font-size: 13px;
            }
            QPushButton#PrimaryBtn {
                background-color: #FFFFFF;
                color: #000000;
                border: 1px solid #FFFFFF;
                border-radius: 14px;
                padding: 5px 14px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #E6E6EA;
            }
            QPushButton#DangerCircleBtn {
                background-color: #1A1416;
                color: #FF8A93;
                border: 1px solid #442429;
                border-radius: 14px;
                padding: 0px;
                font-size: 12px;
            }
            QPushButton#DangerCircleBtn:hover {
                background-color: #2D1A1E;
            }
            QPlainTextEdit {
                background-color: #050507;
                color: #F2F2F5;
                border: 1px solid #222228;
                border-radius: 12px;
                padding: 8px;
                font-size: 12px;
                selection-background-color: #FFFFFF;
                selection-color: #000000;
            }
            """
        )
        outer.addWidget(self._card)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(14, 10, 14, 10)
        card_layout.setSpacing(8)

        # Expandable raw drawer sits ABOVE the pill row so expanding pushes smoothly upward.
        self._drawer_wrap = QWidget(self._card)
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        drawer_layout = QVBoxLayout(self._drawer_wrap)
        drawer_layout.setContentsMargins(0, 0, 0, 4)
        drawer_layout.setSpacing(6)

        drawer_head = QHBoxLayout()
        drawer_title = QLabel("Raw transcript", self._drawer_wrap)
        drawer_title.setStyleSheet("color: #9A9AA6; font-size: 11px; font-weight: 600;")
        drawer_head.addWidget(drawer_title)
        drawer_head.addStretch(1)

        self._copy_raw_btn = QPushButton("Copy raw", self._drawer_wrap)
        self._copy_raw_btn.setFixedHeight(24)
        self._copy_raw_btn.setStyleSheet("padding: 2px 10px; font-size: 11px; border-radius: 12px;")
        self._copy_raw_btn.clicked.connect(lambda: self.copy_raw_requested.emit(self._raw_drawer.toPlainText()))
        drawer_head.addWidget(self._copy_raw_btn)
        drawer_layout.addLayout(drawer_head)

        self._raw_drawer = QPlainTextEdit(self._drawer_wrap)
        self._raw_drawer.setReadOnly(True)
        self._raw_drawer.setFixedHeight(124)
        self._raw_drawer.setPlaceholderText("Full raw speech streams here untouched...")
        drawer_layout.addWidget(self._raw_drawer)

        card_layout.addWidget(self._drawer_wrap)

        self._drawer_anim = QPropertyAnimation(self._drawer_wrap, b"maximumHeight", self)
        self._drawer_anim.setDuration(170)
        self._drawer_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._drawer_anim.valueChanged.connect(self._sync_anchor_height)
        self._drawer_anim.finished.connect(self._on_drawer_anim_finished)

        # Smart delivery confirmation panel (also expands cleanly above bottom bar)
        self._confirm_box = QWidget(self._card)
        confirm_layout = QVBoxLayout(self._confirm_box)
        confirm_layout.setContentsMargins(0, 0, 0, 6)
        confirm_layout.setSpacing(8)

        self._confirm_header = QLabel(self._confirm_box)
        self._confirm_header.setWordWrap(True)
        self._confirm_header.setStyleSheet("color: #FCD34D; font-size: 12px; font-weight: 600;")
        confirm_layout.addWidget(self._confirm_header)

        self._confirm_preview = QPlainTextEdit(self._confirm_box)
        self._confirm_preview.setReadOnly(True)
        self._confirm_preview.setMinimumHeight(88)
        self._confirm_preview.setMaximumHeight(160)
        confirm_layout.addWidget(self._confirm_preview)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        confirm_layout.addLayout(btn_row)

        self._paste_orig_btn = QPushButton("Paste to original", self._confirm_box)
        self._paste_orig_btn.setObjectName("PrimaryBtn")
        self._paste_orig_btn.setFixedHeight(28)
        self._paste_orig_btn.clicked.connect(self.paste_original_requested.emit)
        btn_row.addWidget(self._paste_orig_btn)

        self._paste_curr_btn = QPushButton("Paste here", self._confirm_box)
        self._paste_curr_btn.setFixedHeight(28)
        self._paste_curr_btn.clicked.connect(self.paste_current_requested.emit)
        btn_row.addWidget(self._paste_curr_btn)

        self._copy_btn = QPushButton("Copy", self._confirm_box)
        self._copy_btn.setFixedHeight(28)
        self._copy_btn.clicked.connect(self.copy_requested.emit)
        btn_row.addWidget(self._copy_btn)

        self._dismiss_btn = QPushButton("Dismiss", self._confirm_box)
        self._dismiss_btn.setFixedHeight(28)
        self._dismiss_btn.clicked.connect(self.dismiss_requested.emit)
        btn_row.addWidget(self._dismiss_btn)

        self._confirm_box.setVisible(False)
        card_layout.addWidget(self._confirm_box)

        # Bottom capsule row
        top_row = QHBoxLayout()
        top_row.setSpacing(9)
        card_layout.addLayout(top_row)

        self._logo_label = QLabel(self._card)
        self._logo_label.setFixedSize(22, 22)
        if icon_path and icon_path.is_file():
            pix = QPixmap(str(icon_path)).scaled(
                22, 22, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self._logo_label.setPixmap(pix)
        top_row.addWidget(self._logo_label)

        self._dot_label = QLabel("●", self._card)
        self._dot_label.setFixedWidth(12)
        self._dot_label.setStyleSheet("color: #EF4444; font-size: 12px;")
        top_row.addWidget(self._dot_label)

        self._waveform = _FluidWaveformWidget(self._card)
        top_row.addWidget(self._waveform)

        self._timer_label = QLabel("00:00", self._card)
        self._timer_label.setStyleSheet("color: #9A9AA6; font-family: Consolas, monospace; font-size: 12px;")
        top_row.addWidget(self._timer_label)

        self._ticker = _ScrollingTickerWidget(self._card)
        top_row.addWidget(self._ticker, 1)

        self._drawer_btn = QPushButton("▴", self._card)
        self._drawer_btn.setObjectName("CircleBtn")
        self._drawer_btn.setFixedSize(28, 28)
        self._drawer_btn.setToolTip("Show full untouched raw transcript")
        self._drawer_btn.clicked.connect(self._toggle_drawer)
        top_row.addWidget(self._drawer_btn)

        self._stop_btn = QPushButton("Done", self._card)
        self._stop_btn.setObjectName("PrimaryBtn")
        self._stop_btn.setFixedHeight(28)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        top_row.addWidget(self._stop_btn)

        self._cancel_btn = QPushButton("✕", self._card)
        self._cancel_btn.setObjectName("DangerCircleBtn")
        self._cancel_btn.setFixedSize(28, 28)
        self._cancel_btn.setToolTip("Cancel recording")
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        top_row.addWidget(self._cancel_btn)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_win32_focus_style()

    def _set_focusable(self, focusable: bool) -> None:
        if self._focusable == focusable:
            self._apply_win32_focus_style()
            return
        self._focusable = focusable
        self.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus, not focusable)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, not focusable)
        if self.isVisible():
            self.show()
        self._apply_win32_focus_style()

    def _apply_win32_focus_style(self) -> None:
        try:
            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOOLWINDOW = 0x00000080
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_NOZORDER = 0x0004
            SWP_NOACTIVATE = 0x0010
            SWP_FRAMECHANGED = 0x0020
            user32 = ctypes.windll.user32
            user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
            user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
            if self._focusable:
                new_style = (style & ~WS_EX_NOACTIVATE) | WS_EX_TOOLWINDOW
            else:
                new_style = style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
            if new_style != style:
                user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, new_style)
                user32.SetWindowPos(
                    hwnd, None, 0, 0, 0, 0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                )
        except Exception:
            pass

    def _handle_ctrl_c(self) -> None:
        if self._state != "confirm":
            return
        cursor = self._confirm_preview.textCursor()
        if cursor.hasSelection():
            self._confirm_preview.copy()
        else:
            self.copy_requested.emit()

    def _toggle_pulse(self) -> None:
        self._pulse_on = not self._pulse_on
        if self._state == "listening":
            color = "#EF4444" if self._pulse_on else "#6B1D1D"
            self._dot_label.setStyleSheet(f"color: {color}; font-size: 12px;")

    def _sync_anchor_height(self) -> None:
        self.adjustSize()
        if self._bottom_anchor_y is not None:
            top_limit = (self._active_work_rect[1] + 16) if self._active_work_rect else 16
            new_y = max(top_limit, self._bottom_anchor_y - self.height())
            self.move(self.x(), new_y)

    def _toggle_drawer(self) -> None:
        self._drawer_open = not self._drawer_open
        self._drawer_btn.setText("▾" if self._drawer_open else "▴")
        self._drawer_anim.stop()
        if self._drawer_open:
            self._drawer_wrap.setVisible(True)
            self._drawer_anim.setStartValue(self._drawer_wrap.maximumHeight())
            self._drawer_anim.setEndValue(162)
        else:
            self._drawer_anim.setStartValue(self._drawer_wrap.maximumHeight())
            self._drawer_anim.setEndValue(0)
        self._drawer_anim.start()

    def _on_drawer_anim_finished(self) -> None:
        if not self._drawer_open:
            self._drawer_wrap.setVisible(False)
            self._sync_anchor_height()

    @staticmethod
    def _screen_available_dip_for_phys_rect(
        phys_rect: tuple[int, int, int, int] | None,
    ):
        if phys_rect is not None:
            cx = (phys_rect[0] + phys_rect[2]) / 2.0
            cy = (phys_rect[1] + phys_rect[3]) / 2.0
            for scr in QGuiApplication.screens():
                dpr = scr.devicePixelRatio() or 1.0
                g = scr.geometry()
                px_left = g.x() * dpr
                px_top = g.y() * dpr
                px_right = (g.x() + g.width()) * dpr
                px_bottom = (g.y() + g.height()) * dpr
                if px_left <= cx <= px_right and px_top <= cy <= px_bottom:
                    return scr.availableGeometry()
        primary = QGuiApplication.primaryScreen()
        return primary.availableGeometry() if primary is not None else None

    def position_for_monitor(
        self,
        monitor_phys_rect: tuple[int, int, int, int] | None,
        saved_pos: list[int] | None = None,
    ) -> None:
        geo = self._screen_available_dip_for_phys_rect(monitor_phys_rect)
        if geo is not None:
            self._active_work_rect = (geo.x(), geo.y(), geo.x() + geo.width(), geo.y() + geo.height())
            if saved_pos and len(saved_pos) == 2:
                sx, sy = int(saved_pos[0]), int(saved_pos[1])
                if geo.contains(sx + self.width() // 2, sy + 20):
                    self.move(sx, sy)
                    self._bottom_anchor_y = sy + self.height()
                    return
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + geo.height() - self.height() - 26
            self.move(x, y)
            self._bottom_anchor_y = y + self.height()

    def show_listening(
        self,
        monitor_rect: tuple[int, int, int, int] | None = None,
        saved_pos: list[int] | None = None,
    ) -> None:
        self._flash_timer.stop()
        self._drawer_anim.stop()
        self._set_focusable(False)
        self._state = "listening"
        self._dot_label.setStyleSheet("color: #EF4444; font-size: 12px;")
        self._waveform.setVisible(True)
        self._waveform.start()
        self._timer_label.setVisible(True)
        self._timer_label.setText("00:00")
        self._ticker.reset("Listening...")
        self._raw_drawer.clear()
        self._drawer_open = False
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        self._drawer_btn.setVisible(True)
        self._drawer_btn.setText("▴")
        self._stop_btn.setVisible(True)
        self._cancel_btn.setVisible(True)
        self._confirm_box.setVisible(False)
        self.adjustSize()
        self.position_for_monitor(monitor_rect, saved_pos)
        self.show()
        self._pulse_timer.start()

    def update_live_audio(self, level: float, elapsed_s: float) -> None:
        if self._state != "listening":
            return
        self._waveform.set_level(level)
        mins = int(elapsed_s) // 60
        secs = int(elapsed_s) % 60
        self._timer_label.setText(f"{mins:02d}:{secs:02d}")

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        if self._state != "listening":
            return
        # Feed full raw speech into the right-anchored sliding ticker so latest words stay visible.
        if full_raw:
            self._ticker.set_text(full_raw)
        elif ticker_tail:
            self._ticker.set_text(ticker_tail)
        self._raw_drawer.setPlainText(full_raw)
        sb = self._raw_drawer.verticalScrollBar()
        sb.setValue(sb.maximum())

    def show_processing(self, label: str = "Cleaning verbatim...") -> None:
        self._pulse_timer.stop()
        self._waveform.stop()
        self._set_focusable(False)
        self._state = "processing"
        self._dot_label.setStyleSheet("color: #F59E0B; font-size: 12px;")
        self._waveform.setVisible(False)
        self._ticker.set_text(label)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._confirm_box.setVisible(False)
        self._sync_anchor_height()
        self.show()

    def show_confirm_delivery(
        self,
        *,
        final_text: str,
        original_label: str,
        original_alive: bool,
        current_label: str,
    ) -> None:
        self._pulse_timer.stop()
        self._waveform.stop()
        self._drawer_anim.stop()
        self._set_focusable(True)
        self._state = "confirm"
        self._dot_label.setStyleSheet("color: #FFFFFF; font-size: 12px;")
        self._waveform.setVisible(False)
        self._drawer_btn.setVisible(False)
        self._drawer_open = False
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)

        if original_alive:
            self._ticker.set_text("Focus moved. Choose paste target:")
            self._confirm_header.setText(f'Original input: "{original_label}"')
            self._paste_orig_btn.setText("Paste to original")
            self._paste_orig_btn.setVisible(True)
        else:
            self._ticker.set_text("Original target was closed:")
            self._confirm_header.setText(f'"{original_label}" is no longer available.')
            self._paste_orig_btn.setVisible(False)

        short_curr = current_label if len(current_label) <= 24 else current_label[:21].rstrip() + "..."
        self._paste_curr_btn.setText(f"Paste here ({short_curr})")
        self._confirm_preview.setPlainText(final_text)
        self._confirm_box.setVisible(True)
        self._sync_anchor_height()
        self.show()
        self.activateWindow()
        self._confirm_preview.setFocus()

    def show_status_flash(self, message: str, duration_ms: int = 950) -> None:
        self._pulse_timer.stop()
        self._waveform.stop()
        self._drawer_anim.stop()
        self._set_focusable(False)
        self._state = "flash"
        self._dot_label.setStyleSheet("color: #22C55E; font-size: 12px;")
        self._waveform.setVisible(False)
        self._timer_label.setVisible(False)
        self._drawer_btn.setVisible(False)
        self._drawer_open = False
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._confirm_box.setVisible(False)
        self._ticker.set_text(message)
        self._sync_anchor_height()
        self.show()
        self._flash_timer.start(duration_ms)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            self._bottom_anchor_y = new_pos.y() + self.height()
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            pos = self.pos()
            self._bottom_anchor_y = pos.y() + self.height()
            self.position_changed.emit(pos.x(), pos.y())
            event.accept()
