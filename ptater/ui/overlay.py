"""Top-docked Dynamic-Island floating popover with 4-dot voice meter and right-anchored ticker."""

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
    QImage,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class _PotatoEmblemWidget(QWidget):
    """Circular monochrome potato emblem with a subtle pulsing white ring while active."""

    def __init__(self, icon_path: Path | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active = False
        self._phase = 0.0
        self.setFixedSize(26, 26)
        self._pixmap: QPixmap | None = None
        if icon_path and icon_path.is_file():
            self._pixmap = QPixmap(str(icon_path)).scaled(
                22, 22, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def set_active(self, active: bool) -> None:
        self._active = active
        if active:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._phase += 0.12
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        if self._active:
            pulse = 0.5 + 0.5 * math.sin(self._phase)
            ring_alpha = int(55 + 115 * pulse)
            painter.setPen(QPen(QColor(255, 255, 255, ring_alpha), 1.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0))

        if self._pixmap is not None:
            path = QPainterPath()
            path.addEllipse(QRectF(2.0, 2.0, 22.0, 22.0))
            painter.setClipPath(path)
            painter.drawPixmap(int(cx - 11), int(cy - 11), self._pixmap)


class _FourDotVoiceMeter(QWidget):
    """High-sensitivity 4-dot voice-reactive meter running at 60 fps."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target_gain = 0.0
        self._levels = [0.0, 0.0, 0.0, 0.0]
        self._phase = 0.0
        self.setFixedSize(36, 26)

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._target_gain = 0.0
        self._levels = [0.0, 0.0, 0.0, 0.0]
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def set_rms(self, rms: float) -> None:
        clamped = max(0.0, float(rms))
        # Non-linear curve makes quiet conversational speech produce lively vertical spikes.
        self._target_gain = min(1.0, (clamped ** 0.52) * 5.2)

    def _tick(self) -> None:
        self._phase += 0.28
        for i in range(4):
            phase_mod = 0.72 + 0.28 * math.sin(self._phase + i * 1.35)
            shape_bias = 1.0 if i in (1, 2) else 0.84
            desired = min(1.0, self._target_gain * phase_mod * shape_bias)
            cur = self._levels[i]
            rate = 0.58 if desired > cur else 0.22
            self._levels[i] = cur + (desired - cur) * rate
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)

        dot_w = 4.6
        gap = 4.2
        total_w = 4 * dot_w + 3 * gap
        start_x = (self.width() - total_w) / 2.0
        cy = self.height() / 2.0
        breath = 0.5 + 0.5 * math.sin(self._phase * 0.35)

        for i in range(4):
            lvl = self._levels[i]
            idle_d = 4.6 + 1.1 * breath
            h = idle_d + (24.0 - idle_d) * lvl
            x = start_x + i * (dot_w + gap)
            y = cy - h / 2.0
            alpha = int(145 + 110 * max(lvl, 0.25))
            painter.setBrush(QColor(255, 255, 255, alpha))
            painter.drawRoundedRect(QRectF(x, y, dot_w, h), dot_w / 2.0, dot_w / 2.0)


class _ScrollingTickerWidget(QWidget):
    """Right-anchored live transcript ticker with smooth 60 fps glide and left-edge fade."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._text = "Listening..."
        self._is_placeholder = True
        self._font = QFont("Segoe UI", 10)
        self._font.setWeight(QFont.Weight.Medium)
        self._target_scroll = 0.0
        self._current_scroll = 0.0
        self.setMinimumHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._glide_timer = QTimer(self)
        self._glide_timer.setInterval(16)
        self._glide_timer.timeout.connect(self._tick)

    def set_text(self, text: str, placeholder: bool = False) -> None:
        cleaned = " ".join(text.split()) or "Listening..."
        if cleaned == self._text and placeholder == self._is_placeholder:
            return
        self._text = cleaned
        self._is_placeholder = placeholder
        fm = QFontMetrics(self._font)
        text_w = fm.horizontalAdvance(self._text)
        avail = max(10, self.width() - 8)
        self._target_scroll = max(0.0, float(text_w - avail))
        # Keep the newest rightmost word pinned in view immediately; glide only tiny increments.
        if (self._target_scroll - self._current_scroll) > 36.0 or self._target_scroll == 0.0:
            self._current_scroll = self._target_scroll
        elif not self._glide_timer.isActive():
            self._glide_timer.start()
        self.update()

    def reset(self, placeholder: str = "Listening...") -> None:
        self._text = placeholder
        self._is_placeholder = True
        self._target_scroll = 0.0
        self._current_scroll = 0.0
        self._glide_timer.stop()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        fm = QFontMetrics(self._font)
        text_w = fm.horizontalAdvance(self._text)
        avail = max(10, self.width() - 8)
        self._target_scroll = max(0.0, float(text_w - avail))
        self._current_scroll = self._target_scroll

    def _tick(self) -> None:
        diff = self._target_scroll - self._current_scroll
        if abs(diff) < 0.5:
            self._current_scroll = self._target_scroll
            self._glide_timer.stop()
        else:
            self._current_scroll += diff * 0.24
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setFont(self._font)

        fm = QFontMetrics(self._font)
        text_w = fm.horizontalAdvance(self._text)
        avail = max(10, self.width() - 6)
        text_color = QColor("#8E8E98") if self._is_placeholder else QColor("#FFFFFF")

        if text_w <= avail:
            draw_x = 2
        else:
            draw_x = int(round(avail - text_w + (self._target_scroll - self._current_scroll)))

        baseline_y = (self.height() + fm.ascent() - fm.descent()) // 2
        painter.setClipRect(self.rect())

        if text_w > avail:
            grad = QLinearGradient(0, 0, self.width(), 0)
            fade_stop = min(0.35, 44.0 / max(1.0, float(self.width())))
            grad.setColorAt(0.0, QColor(255, 255, 255, 0))
            grad.setColorAt(fade_stop, QColor(255, 255, 255, 255))
            grad.setColorAt(1.0, QColor(255, 255, 255, 255))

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
            bp.setPen(text_color)
            bp.drawText(draw_x, baseline_y, self._text)
            bp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            bp.fillRect(0, 0, self.width(), self.height(), grad)
            bp.end()
            painter.drawImage(0, 0, buf)
        else:
            painter.setPen(text_color)
            painter.drawText(draw_x, baseline_y, self._text)


class _GlassSurface(QWidget):
    """Custom-painted frosted obsidian pill surface with soft layered shadow and specular rim."""

    SHADOW_PAD = 16

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pad = self.SHADOW_PAD
        rect = QRectF(pad, pad, self.width() - 2 * pad, self.height() - 2 * pad)
        if rect.width() <= 0 or rect.height() <= 0:
            return
        radius = min(21.0, rect.height() / 2.0)

        # Soft continuous multi-pass outer shadow (no hard concentric bands)
        steps = 8
        for k in range(steps, 0, -1):
            frac = k / float(steps)
            expand = 11.0 * frac
            dy = 4.0 * frac
            alpha = int(18.0 * ((1.0 - frac * 0.85) ** 2))
            srect = rect.adjusted(-expand, -expand + dy, expand, expand + dy)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(srect, radius + expand * 0.55, radius + expand * 0.55)

        # Frosted obsidian capsule fill
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 12, 14, 240))
        painter.drawRoundedRect(rect, radius, radius)

        # Subtle top specular highlight gradient
        sheen = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.top() + 18.0)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 16))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setBrush(sheen)
        painter.drawRoundedRect(rect, radius, radius)

        # Crisp 1px hairline border
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 34), 1.0))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)


class FloatingOverlay(QWidget):
    """Dynamic-Island style top-docked popover for live voice feedback and smart delivery."""

    stop_requested = Signal()
    cancel_requested = Signal()
    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    copy_raw_requested = Signal(str)
    dismiss_requested = Signal()

    SHADOW_PAD = _GlassSurface.SHADOW_PAD
    PILL_WIDTH = 392
    POPOVER_WIDTH = 472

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
        self._elapsed_s = 0.0

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(150)
        self._fade_anim.finished.connect(self._on_fade_finished)
        self._hiding_after_fade = False

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._fade_out_hide)

        self._build_ui(icon_path)
        self.setFixedWidth(self.PILL_WIDTH + 2 * self.SHADOW_PAD)

        self._copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self)
        self._copy_shortcut.activated.connect(self._handle_ctrl_c)

    def _build_ui(self, icon_path: Path | None) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._surface = _GlassSurface(self)
        self._surface.setStyleSheet(
            """
            QLabel {
                color: #FFFFFF;
                background: transparent;
            }
            QPushButton {
                background-color: rgba(255, 255, 255, 0.08);
                color: #FFFFFF;
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 13px;
                padding: 4px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.16);
                border-color: rgba(255, 255, 255, 0.28);
            }
            QPushButton#GhostCircleBtn {
                background-color: transparent;
                color: rgba(255, 255, 255, 0.78);
                border: none;
                border-radius: 13px;
                padding: 0px;
                font-size: 13px;
            }
            QPushButton#GhostCircleBtn:hover {
                background-color: rgba(255, 255, 255, 0.12);
                color: #FFFFFF;
            }
            QPushButton#DangerGhostBtn {
                background-color: transparent;
                color: rgba(255, 255, 255, 0.48);
                border: none;
                border-radius: 13px;
                padding: 0px;
                font-size: 12px;
            }
            QPushButton#DangerGhostBtn:hover {
                background-color: rgba(239, 68, 68, 0.20);
                color: #FF8A93;
            }
            QPushButton#PrimaryBtn {
                background-color: #FFFFFF;
                color: #000000;
                border: none;
                border-radius: 13px;
                padding: 5px 14px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #E6E6EA;
            }
            QPlainTextEdit {
                background-color: rgba(0, 0, 0, 0.45);
                color: #F2F2F5;
                border: 1px solid rgba(255, 255, 255, 0.09);
                border-radius: 12px;
                padding: 8px;
                font-size: 12px;
                selection-background-color: #FFFFFF;
                selection-color: #000000;
            }
            """
        )
        outer.addWidget(self._surface)

        pad = self.SHADOW_PAD
        card_layout = QVBoxLayout(self._surface)
        card_layout.setContentsMargins(pad + 12, pad + 8, pad + 10, pad + 8)
        card_layout.setSpacing(0)

        # Compact 42px top capsule bar
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        card_layout.addLayout(top_row)

        self._emblem = _PotatoEmblemWidget(icon_path, self._surface)
        top_row.addWidget(self._emblem)

        self._meter = _FourDotVoiceMeter(self._surface)
        top_row.addWidget(self._meter)

        self._ticker = _ScrollingTickerWidget(self._surface)
        top_row.addWidget(self._ticker, 1)

        self._drawer_btn = QPushButton("▾", self._surface)
        self._drawer_btn.setObjectName("GhostCircleBtn")
        self._drawer_btn.setFixedSize(26, 26)
        self._drawer_btn.setToolTip("Show full raw transcript")
        self._drawer_btn.clicked.connect(self._toggle_drawer)
        top_row.addWidget(self._drawer_btn)

        self._stop_btn = QPushButton("■", self._surface)
        self._stop_btn.setObjectName("GhostCircleBtn")
        self._stop_btn.setFixedSize(26, 26)
        self._stop_btn.setToolTip("Finish dictation")
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        top_row.addWidget(self._stop_btn)

        self._cancel_btn = QPushButton("✕", self._surface)
        self._cancel_btn.setObjectName("DangerGhostBtn")
        self._cancel_btn.setFixedSize(24, 24)
        self._cancel_btn.setToolTip("Cancel")
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        top_row.addWidget(self._cancel_btn)

        # Expandable raw transcript drawer unfurls DOWNWARD from the top capsule
        self._drawer_wrap = QWidget(self._surface)
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        drawer_layout = QVBoxLayout(self._drawer_wrap)
        drawer_layout.setContentsMargins(2, 8, 2, 2)
        drawer_layout.setSpacing(6)

        drawer_head = QHBoxLayout()
        self._drawer_title = QLabel("Raw transcript", self._drawer_wrap)
        self._drawer_title.setStyleSheet("color: rgba(255,255,255,0.55); font-size: 11px; font-weight: 600;")
        drawer_head.addWidget(self._drawer_title)
        drawer_head.addStretch(1)

        self._copy_raw_btn = QPushButton("Copy raw", self._drawer_wrap)
        self._copy_raw_btn.setFixedHeight(22)
        self._copy_raw_btn.setStyleSheet("padding: 1px 10px; font-size: 11px; border-radius: 11px;")
        self._copy_raw_btn.clicked.connect(lambda: self.copy_raw_requested.emit(self._raw_drawer.toPlainText()))
        drawer_head.addWidget(self._copy_raw_btn)
        drawer_layout.addLayout(drawer_head)

        self._raw_drawer = QPlainTextEdit(self._drawer_wrap)
        self._raw_drawer.setReadOnly(True)
        self._raw_drawer.setFixedHeight(118)
        self._raw_drawer.setPlaceholderText("Live raw transcript...")
        drawer_layout.addWidget(self._raw_drawer)

        card_layout.addWidget(self._drawer_wrap)

        self._drawer_anim = QPropertyAnimation(self._drawer_wrap, b"maximumHeight", self)
        self._drawer_anim.setDuration(180)
        self._drawer_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._drawer_anim.valueChanged.connect(lambda _: self.adjustSize())
        self._drawer_anim.finished.connect(self._on_drawer_anim_finished)

        # Smart delivery confirmation popover (also unfurls DOWNWARD from top capsule)
        self._confirm_box = QWidget(self._surface)
        confirm_layout = QVBoxLayout(self._confirm_box)
        confirm_layout.setContentsMargins(2, 10, 2, 2)
        confirm_layout.setSpacing(8)

        self._confirm_header = QLabel(self._confirm_box)
        self._confirm_header.setWordWrap(True)
        self._confirm_header.setStyleSheet("color: rgba(255,255,255,0.72); font-size: 11px; font-weight: 600;")
        confirm_layout.addWidget(self._confirm_header)

        self._confirm_preview = QPlainTextEdit(self._confirm_box)
        self._confirm_preview.setReadOnly(True)
        self._confirm_preview.setMinimumHeight(88)
        self._confirm_preview.setMaximumHeight(156)
        confirm_layout.addWidget(self._confirm_preview)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        confirm_layout.addLayout(btn_row)

        self._paste_orig_btn = QPushButton("Paste original", self._confirm_box)
        self._paste_orig_btn.setObjectName("PrimaryBtn")
        self._paste_orig_btn.setFixedHeight(26)
        self._paste_orig_btn.clicked.connect(self.paste_original_requested.emit)
        btn_row.addWidget(self._paste_orig_btn)

        self._paste_curr_btn = QPushButton("Paste here", self._confirm_box)
        self._paste_curr_btn.setFixedHeight(26)
        self._paste_curr_btn.clicked.connect(self.paste_current_requested.emit)
        btn_row.addWidget(self._paste_curr_btn)

        self._copy_btn = QPushButton("Copy", self._confirm_box)
        self._copy_btn.setFixedHeight(26)
        self._copy_btn.clicked.connect(self.copy_requested.emit)
        btn_row.addWidget(self._copy_btn)

        self._dismiss_btn = QPushButton("Dismiss", self._confirm_box)
        self._dismiss_btn.setFixedHeight(26)
        self._dismiss_btn.clicked.connect(self.dismiss_requested.emit)
        btn_row.addWidget(self._dismiss_btn)

        self._confirm_box.setVisible(False)
        card_layout.addWidget(self._confirm_box)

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

    def _fade_in(self) -> None:
        self._hiding_after_fade = False
        self._fade_anim.stop()
        if not self.isVisible() or self.windowOpacity() < 0.98:
            self.setWindowOpacity(0.0)
            self.show()
            self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._fade_anim.setStartValue(0.0)
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        else:
            self.show()

    def _fade_out_hide(self) -> None:
        if not self.isVisible():
            return
        self._hiding_after_fade = True
        self._fade_anim.stop()
        self._fade_anim.setEasingCurve(QEasingCurve.Type.InCubic)
        self._fade_anim.setStartValue(self.windowOpacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        if self._hiding_after_fade:
            self._hiding_after_fade = False
            self.hide()
            self.setWindowOpacity(1.0)

    def _toggle_drawer(self) -> None:
        self._drawer_open = not self._drawer_open
        self._drawer_btn.setText("▴" if self._drawer_open else "▾")
        self._drawer_anim.stop()
        if self._drawer_open:
            self._drawer_wrap.setVisible(True)
            self._drawer_anim.setStartValue(self._drawer_wrap.maximumHeight())
            self._drawer_anim.setEndValue(156)
        else:
            self._drawer_anim.setStartValue(self._drawer_wrap.maximumHeight())
            self._drawer_anim.setEndValue(0)
        self._drawer_anim.start()

    def _on_drawer_anim_finished(self) -> None:
        if not self._drawer_open:
            self._drawer_wrap.setVisible(False)
            self.adjustSize()

    @staticmethod
    def _screen_for_phys_rect(phys_rect: tuple[int, int, int, int] | None):
        if phys_rect is not None:
            cx = (phys_rect[0] + phys_rect[2]) / 2.0
            cy = (phys_rect[1] + phys_rect[3]) / 2.0
            for scr in QGuiApplication.screens():
                dpr = scr.devicePixelRatio() or 1.0
                g = scr.geometry()
                if (
                    g.x() * dpr <= cx <= (g.x() + g.width()) * dpr
                    and g.y() * dpr <= cy <= (g.y() + g.height()) * dpr
                ):
                    return scr
        return QGuiApplication.primaryScreen()

    def position_for_target(
        self,
        window_rect: tuple[int, int, int, int] | None,
        monitor_rect: tuple[int, int, int, int] | None,
    ) -> None:
        """Dock capsule centered horizontally near the top of the spawned target window."""
        ref_rect = window_rect or monitor_rect
        scr = self._screen_for_phys_rect(ref_rect)
        if scr is None:
            return
        geo = scr.availableGeometry()
        dpr = scr.devicePixelRatio() or 1.0
        vis_w = self.width() - 2 * self.SHADOW_PAD

        if window_rect is not None:
            win_cx = ((window_rect[0] + window_rect[2]) / 2.0) / dpr
            win_top = window_rect[1] / dpr
            vis_x = int(round(win_cx - vis_w / 2.0))
            vis_y = int(round(win_top + 14.0))
        else:
            vis_x = geo.x() + (geo.width() - vis_w) // 2
            vis_y = geo.y() + 14

        min_x = geo.x() + 12
        max_x = max(min_x, geo.x() + geo.width() - vis_w - 12)
        vis_x = max(min_x, min(vis_x, max_x))
        vis_y = max(geo.y() + 12, min(vis_y, geo.y() + geo.height() - 72))

        self.move(vis_x - self.SHADOW_PAD, vis_y - self.SHADOW_PAD)

    def show_listening(
        self,
        window_rect: tuple[int, int, int, int] | None = None,
        monitor_rect: tuple[int, int, int, int] | None = None,
    ) -> None:
        self._flash_timer.stop()
        self._drawer_anim.stop()
        self._set_focusable(False)
        self._state = "listening"
        self._elapsed_s = 0.0
        self.setFixedWidth(self.PILL_WIDTH + 2 * self.SHADOW_PAD)
        self._emblem.set_active(True)
        self._meter.setVisible(True)
        self._meter.start()
        self._ticker.reset("Listening...")
        self._raw_drawer.clear()
        self._drawer_title.setText("Raw transcript · 00:00")
        self._drawer_open = False
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        self._drawer_btn.setVisible(True)
        self._drawer_btn.setText("▾")
        self._stop_btn.setVisible(True)
        self._cancel_btn.setVisible(True)
        self._confirm_box.setVisible(False)
        self.adjustSize()
        self.position_for_target(window_rect, monitor_rect)
        self._fade_in()

    def update_live_audio(self, rms: float, elapsed_s: float) -> None:
        if self._state != "listening":
            return
        self._elapsed_s = elapsed_s
        self._meter.set_rms(rms)
        if self._drawer_open:
            mins = int(elapsed_s) // 60
            secs = int(elapsed_s) % 60
            self._drawer_title.setText(f"Raw transcript · {mins:02d}:{secs:02d}")

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        if self._state != "listening":
            return
        if full_raw:
            self._ticker.set_text(full_raw, placeholder=False)
        elif ticker_tail:
            self._ticker.set_text(ticker_tail, placeholder=False)
        self._raw_drawer.setPlainText(full_raw)
        sb = self._raw_drawer.verticalScrollBar()
        sb.setValue(sb.maximum())

    def show_processing(self, label: str = "Cleaning...") -> None:
        self._meter.stop()
        self._emblem.set_active(False)
        self._set_focusable(False)
        self._state = "processing"
        self._meter.setVisible(False)
        self._ticker.set_text(label, placeholder=True)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._confirm_box.setVisible(False)
        self.adjustSize()
        self.show()

    def show_confirm_delivery(
        self,
        *,
        final_text: str,
        original_label: str,
        original_alive: bool,
        current_label: str,
        can_paste_original: bool = True,
        can_paste_current: bool = True,
    ) -> None:
        self._meter.stop()
        self._emblem.set_active(False)
        self._drawer_anim.stop()
        self._set_focusable(True)
        self._state = "confirm"
        self.setFixedWidth(self.POPOVER_WIDTH + 2 * self.SHADOW_PAD)
        self._meter.setVisible(False)
        self._drawer_btn.setVisible(False)
        self._drawer_open = False
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)

        if can_paste_original and original_alive and can_paste_current:
            self._ticker.set_text("Choose paste target", placeholder=False)
            self._confirm_header.setText(f'Started in "{original_label}"')
            self._paste_orig_btn.setVisible(True)
            short_curr = current_label if len(current_label) <= 20 else current_label[:17].rstrip() + "..."
            self._paste_curr_btn.setText(f"Paste ({short_curr})")
            self._paste_curr_btn.setVisible(True)
        elif can_paste_current and not can_paste_original:
            self._ticker.set_text("Original closed", placeholder=False)
            self._confirm_header.setText(f'"{original_label}" is closed.')
            self._paste_orig_btn.setVisible(False)
            short_curr = current_label if len(current_label) <= 20 else current_label[:17].rstrip() + "..."
            self._paste_curr_btn.setText(f"Paste ({short_curr})")
            self._paste_curr_btn.setVisible(True)
        else:
            self._ticker.set_text("Ready to copy", placeholder=False)
            self._confirm_header.setText("No editable text input focused. Copy or highlight text to press Ctrl+C.")
            self._paste_orig_btn.setVisible(False)
            self._paste_curr_btn.setVisible(False)

        self._confirm_preview.setPlainText(final_text)
        self._confirm_box.setVisible(True)
        self.adjustSize()
        self.show()
        self.activateWindow()
        self._confirm_preview.setFocus()

    def show_status_flash(self, message: str, duration_ms: int = 850) -> None:
        self._flash_timer.stop()
        self._meter.stop()
        self._emblem.set_active(False)
        self._drawer_anim.stop()
        self._set_focusable(False)
        self._state = "flash"
        self.setFixedWidth(self.PILL_WIDTH + 2 * self.SHADOW_PAD)
        self._meter.setVisible(False)
        self._drawer_btn.setVisible(False)
        self._drawer_open = False
        self._drawer_wrap.setMaximumHeight(0)
        self._drawer_wrap.setVisible(False)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._confirm_box.setVisible(False)
        self._ticker.set_text(message, placeholder=False)
        self.adjustSize()
        self._fade_in()
        self._flash_timer.start(duration_ms)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            event.accept()
