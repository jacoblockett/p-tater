"""Detached vibrating-wire circular potato orb and right-side expandable text stream."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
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


def _apply_win32_no_activate(widget: QWidget, focusable: bool) -> None:
    """Toggle Win32 WS_EX_NOACTIVATE cleanly on a top-level frameless widget."""
    try:
        hwnd = int(widget.winId())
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
        if focusable:
            new_style = (style & ~WS_EX_NOACTIVATE) | WS_EX_TOOLWINDOW
        else:
            new_style = style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        if new_style != style:
            user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, new_style)
            user32.SetWindowPos(
                hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
    except Exception:
        pass


def compute_orb_center_for_rect(avail_x: int, avail_y: int, avail_w: int, avail_h: int) -> tuple[int, int]:
    """Return top-center logical coordinates (orb_cx, orb_cy) for a monitor available rect."""
    del avail_h
    return (avail_x + avail_w // 2, avail_y + 44)


def resolve_monitor_available_geometry(
    monitor_phys_rect: tuple[int, int, int, int] | None,
) -> QRect:
    """Match Win32 physical monitor rect accurately to Qt logical availableGeometry."""
    screens = QGuiApplication.screens()
    if monitor_phys_rect is not None and screens:
        m_left, m_top, m_right, m_bottom = monitor_phys_rect
        for scr in screens:
            g = scr.geometry()
            if g.x() == m_left and g.y() == m_top:
                return scr.availableGeometry()
        cx = (m_left + m_right) / 2.0
        cy = (m_top + m_bottom) / 2.0
        for scr in screens:
            dpr = scr.devicePixelRatio() or 1.0
            g = scr.geometry()
            if (
                g.x() <= cx <= g.x() + g.width() * dpr
                and g.y() <= cy <= g.y() + g.height() * dpr
            ):
                return scr.availableGeometry()
    primary = QGuiApplication.primaryScreen()
    return primary.availableGeometry() if primary is not None else QRect(0, 0, 1920, 1040)


class _SatelliteButton(QPushButton):
    """Circular pop-out action satellite positioned beside the potato orb."""

    def __init__(self, glyph: str, kind: str, tooltip: str, parent: QWidget) -> None:
        super().__init__(glyph, parent)
        self._kind = kind
        self._opacity = 0.0
        self.setFixedSize(28, 28)
        self.setToolTip(tooltip)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._apply_style()

    def set_progress(self, progress: float) -> None:
        self._opacity = max(0.0, min(1.0, float(progress)))
        self.setVisible(self._opacity > 0.03)
        self._apply_style()

    def _apply_style(self) -> None:
        a = self._opacity
        if self._kind == "stop":
            bg_a = int(242 * a)
            fg_a = int(255 * a)
            hover_bg = int(225 * a)
            self.setStyleSheet(
                f"""
                QPushButton {{
                    background-color: rgba(255, 255, 255, {bg_a});
                    color: rgba(0, 0, 0, {fg_a});
                    border: 1px solid rgba(255, 255, 255, {bg_a});
                    border-radius: 14px;
                    font-size: 11px;
                    font-weight: 700;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background-color: rgba(228, 228, 234, {hover_bg});
                }}
                """
            )
        else:
            bg_a = int(238 * a)
            fg_a = int(230 * a)
            border_a = int(42 * a)
            self.setStyleSheet(
                f"""
                QPushButton {{
                    background-color: rgba(16, 16, 20, {bg_a});
                    color: rgba(255, 255, 255, {fg_a});
                    border: 1px solid rgba(255, 255, 255, {border_a});
                    border-radius: 14px;
                    font-size: 12px;
                    font-weight: 600;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background-color: rgba(58, 22, 26, {bg_a});
                    color: rgba(255, 118, 128, {fg_a});
                    border-color: rgba(255, 118, 128, {int(140 * a)});
                }}
                """
            )


class _OrbWindow(QWidget):
    """Standalone click-draggable circular potato orb with a vibrating wire ring and hover satellites."""

    stop_requested = Signal()
    cancel_requested = Signal()
    orb_moved = Signal(int, int)

    CANVAS_W = 148
    CANVAS_H = 108
    ORB_CX = 96
    ORB_CY = 54
    ORB_RADIUS = 26.0
    WIRE_BASE_RADIUS = 30.0

    def __init__(self, icon_path: Path | None) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self.setFixedSize(self.CANVAS_W, self.CANVAS_H)

        self._pixmap: QPixmap | None = None
        if icon_path and icon_path.is_file():
            self._pixmap = QPixmap(str(icon_path))

        self._target_gain = 0.0
        self._amp = 0.0
        self._phase = 0.0
        self._hovered = False
        self._sat_progress = 0.0
        self._drag_offset: QPoint | None = None

        self._cancel_btn = _SatelliteButton("✕", "cancel", "Cancel and clear recording", self)
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)

        self._stop_btn = _SatelliteButton("■", "stop", "Stop recording", self)
        self._stop_btn.clicked.connect(self.stop_requested.emit)

        self._wire_timer = QTimer(self)
        self._wire_timer.setInterval(16)
        self._wire_timer.timeout.connect(self._tick_wire)

        self._retract_timer = QTimer(self)
        self._retract_timer.setSingleShot(True)
        self._retract_timer.setInterval(240)
        self._retract_timer.timeout.connect(lambda: self._animate_satellites(False))

        self._sat_anim = QVariantAnimation(self)
        self._sat_anim.setDuration(180)
        self._sat_anim.valueChanged.connect(self._on_sat_anim_step)

        self._position_satellites(0.0)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _apply_win32_no_activate(self, focusable=False)

    def center_on(self, orb_cx: int, orb_cy: int) -> None:
        self.move(orb_cx - self.ORB_CX, orb_cy - self.ORB_CY)

    def orb_global_center(self) -> tuple[int, int]:
        return (self.x() + self.ORB_CX, self.y() + self.ORB_CY)

    def start_active(self) -> None:
        self._target_gain = 0.0
        self._amp = 0.0
        self._hovered = False
        self._sat_progress = 0.0
        self._position_satellites(0.0)
        self._wire_timer.start()
        self.show()

    def stop_active(self) -> None:
        self._wire_timer.stop()
        self._retract_timer.stop()
        self._sat_anim.stop()
        self._hovered = False
        self._sat_progress = 0.0
        self._position_satellites(0.0)
        self.hide()

    def set_rms(self, rms: float) -> None:
        clamped = max(0.0, float(rms))
        self._target_gain = min(1.0, (clamped ** 0.50) * 5.6)

    def _tick_wire(self) -> None:
        rate = 0.55 if self._target_gain > self._amp else 0.18
        self._amp += (self._target_gain - self._amp) * rate
        self._phase += 0.24 + self._amp * 0.14
        self.update()

    def _position_satellites(self, p: float) -> None:
        self._sat_progress = p
        c_cx = self.ORB_CX + (42.0 - self.ORB_CX) * p
        c_cy = self.ORB_CY + (27.0 - self.ORB_CY) * p
        s_cx = self.ORB_CX + (42.0 - self.ORB_CX) * p
        s_cy = self.ORB_CY + (81.0 - self.ORB_CY) * p
        self._cancel_btn.move(int(round(c_cx - 14)), int(round(c_cy - 14)))
        self._stop_btn.move(int(round(s_cx - 14)), int(round(s_cy - 14)))
        self._cancel_btn.set_progress(p)
        self._stop_btn.set_progress(p)

    def _on_sat_anim_step(self, value) -> None:
        self._position_satellites(float(value))

    def _animate_satellites(self, expand: bool) -> None:
        if self._hovered == expand:
            return
        self._hovered = expand
        self._sat_anim.stop()
        self._sat_anim.setEasingCurve(QEasingCurve.Type.OutBack if expand else QEasingCurve.Type.InCubic)
        self._sat_anim.setStartValue(self._sat_progress)
        self._sat_anim.setEndValue(1.0 if expand else 0.0)
        self._sat_anim.start()

    def _is_in_orb(self, pos: QPoint) -> bool:
        dx = pos.x() - self.ORB_CX
        dy = pos.y() - self.ORB_CY
        return (dx * dx + dy * dy) <= (36 * 36)

    def _is_in_hover_zone(self, pos: QPoint) -> bool:
        if self._is_in_orb(pos):
            return True
        if self._hovered or self._sat_progress > 0.05:
            return 16 <= pos.x() <= 134 and 6 <= pos.y() <= 102
        return False

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._retract_timer.stop()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        if self._drag_offset is None:
            self._retract_timer.start()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position().toPoint()
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            new_top_left = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_top_left)
            cx, cy = self.orb_global_center()
            self.orb_moved.emit(cx, cy)
            event.accept()
            return

        if self._is_in_hover_zone(pos):
            self._retract_timer.stop()
            if not self._hovered:
                self._animate_satellites(True)
        else:
            if self._hovered and not self._retract_timer.isActive():
                self._retract_timer.start()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._is_in_orb(event.position().toPoint()):
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        cx = float(self.ORB_CX)
        cy = float(self.ORB_CY)
        r = self.ORB_RADIUS

        # Feathered drop shadow beneath the circular orb
        for k in range(7, 0, -1):
            frac = k / 7.0
            sr = r + 9.0 * frac
            dy = 3.0 * frac
            alpha = int(20.0 * ((1.0 - frac * 0.85) ** 2))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawEllipse(QRectF(cx - sr, cy - sr + dy, sr * 2.0, sr * 2.0))

        # Vibrating polar wire ring driven by microphone RMS
        pts = 96
        wire_path = QPainterPath()
        eff_amp = 0.08 + self._amp * 0.92
        p1 = self._phase
        p2 = self._phase * 1.45
        p3 = self._phase * 2.1

        for idx in range(pts + 1):
            theta = (idx / float(pts)) * math.tau
            wave = (
                4.8 * math.sin(3.0 * theta + p1)
                + 3.1 * math.sin(5.0 * theta - p2)
                + 1.9 * math.sin(8.0 * theta + p3)
            )
            rad = self.WIRE_BASE_RADIUS + eff_amp * wave
            px = cx + rad * math.cos(theta)
            py = cy + rad * math.sin(theta)
            if idx == 0:
                wire_path.moveTo(px, py)
            else:
                wire_path.lineTo(px, py)
        wire_path.closeSubpath()

        halo_alpha = int(38 + 90 * self._amp)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, halo_alpha), 3.6))
        painter.drawPath(wire_path)

        wire_alpha = int(175 + 80 * self._amp)
        painter.setPen(QPen(QColor(255, 255, 255, wire_alpha), 1.5))
        painter.drawPath(wire_path)

        # Pure circular monochrome potato core
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 255))
        painter.drawEllipse(QRectF(cx - r, cy - r, r * 2.0, r * 2.0))

        if self._pixmap is not None:
            clip = QPainterPath()
            clip.addEllipse(QRectF(cx - r, cy - r, r * 2.0, r * 2.0))
            painter.save()
            painter.setClipPath(clip)
            painter.drawPixmap(QRectF(cx - r, cy - r, r * 2.0, r * 2.0).toRect(), self._pixmap)
            painter.restore()

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 48), 1.0))
        painter.drawEllipse(QRectF(cx - r + 0.5, cy - r + 0.5, r * 2.0 - 1.0, r * 2.0 - 1.0))


class _ScrollingTickerWidget(QWidget):
    """Right-anchored live transcript ticker with smooth 60 fps glide and left-edge fade."""

    clicked = Signal()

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

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _tick(self) -> None:
        diff = self._target_scroll - self._current_scroll
        if abs(diff) < 0.5:
            self._current_scroll = self._target_scroll
            self._glide_timer.stop()
        else:
            self._current_scroll += diff * 0.24
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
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


class _StreamWindow(QWidget):
    """Detached right-side frosted transcript capsule with deterministic exact expand/retract sizing."""

    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    copy_raw_requested = Signal(str)
    dismiss_requested = Signal()

    PAD = 14
    COMPACT_W = 310
    COMPACT_H = 40
    EXPANDED_W = 370
    EXPANDED_H = 224
    CONFIRM_W = 430
    CONFIRM_H = 236
    FLASH_W = 240
    FLASH_H = 38

    def __init__(self) -> None:
        super().__init__(None)
        self._focusable = False
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._state = "hidden"
        self._expanded = False
        self._avail_geo = QRect(0, 0, 1920, 1040)
        self._orb_center = (960, 44)
        self._hiding_after_fade = False

        self._size_anim = QVariantAnimation(self)
        self._size_anim.setDuration(190)
        self._size_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._size_anim.valueChanged.connect(self._on_size_anim_step)
        self._size_anim.finished.connect(self._on_size_anim_finished)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(150)
        self._fade_anim.finished.connect(self._on_fade_finished)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._fade_out_hide)

        self._build_ui()
        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)

        self._copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self)
        self._copy_shortcut.activated.connect(self._handle_ctrl_c)

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QLabel {
                color: #FFFFFF;
                background: transparent;
            }
            QPushButton {
                background-color: rgba(255, 255, 255, 0.08);
                color: #FFFFFF;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 12px;
                padding: 4px 11px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.17);
                border-color: rgba(255, 255, 255, 0.30);
            }
            QPushButton#GhostIconBtn {
                background-color: transparent;
                color: rgba(255, 255, 255, 0.72);
                border: none;
                border-radius: 12px;
                padding: 0px;
                font-size: 12px;
            }
            QPushButton#GhostIconBtn:hover {
                background-color: rgba(255, 255, 255, 0.14);
                color: #FFFFFF;
            }
            QPushButton#PrimaryBtn {
                background-color: #FFFFFF;
                color: #000000;
                border: none;
                border-radius: 12px;
                padding: 4px 13px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #E6E6EA;
            }
            QPlainTextEdit {
                background-color: rgba(0, 0, 0, 0.45);
                color: #F2F2F5;
                border: 1px solid rgba(255, 255, 255, 0.09);
                border-radius: 10px;
                padding: 7px;
                font-size: 12px;
                selection-background-color: #FFFFFF;
                selection-color: #000000;
            }
            """
        )

        p = self.PAD
        root = QVBoxLayout(self)
        root.setContentsMargins(p + 12, p + 6, p + 10, p + 6)
        root.setSpacing(0)

        # Compact single-line stream view
        self._compact_panel = QWidget(self)
        compact_row = QHBoxLayout(self._compact_panel)
        compact_row.setContentsMargins(0, 0, 0, 0)
        compact_row.setSpacing(6)

        self._ticker = _ScrollingTickerWidget(self._compact_panel)
        self._ticker.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ticker.setToolTip("Click to expand full raw transcript")
        self._ticker.clicked.connect(self.expand_drawer)
        compact_row.addWidget(self._ticker, 1)

        self._expand_btn = QPushButton("▾", self._compact_panel)
        self._expand_btn.setObjectName("GhostIconBtn")
        self._expand_btn.setFixedSize(24, 24)
        self._expand_btn.setToolTip("Expand full raw transcript")
        self._expand_btn.clicked.connect(self.expand_drawer)
        compact_row.addWidget(self._expand_btn)

        root.addWidget(self._compact_panel)

        # Expanded full raw transcript view
        self._expanded_panel = QWidget(self)
        exp_layout = QVBoxLayout(self._expanded_panel)
        exp_layout.setContentsMargins(0, 2, 0, 2)
        exp_layout.setSpacing(6)

        exp_head = QHBoxLayout()
        self._drawer_title = QLabel("Raw transcript · 00:00", self._expanded_panel)
        self._drawer_title.setStyleSheet("color: rgba(255,255,255,0.60); font-size: 11px; font-weight: 600;")
        exp_head.addWidget(self._drawer_title)
        exp_head.addStretch(1)

        self._copy_raw_btn = QPushButton("Copy", self._expanded_panel)
        self._copy_raw_btn.setFixedHeight(22)
        self._copy_raw_btn.setStyleSheet("padding: 1px 9px; font-size: 11px; border-radius: 11px;")
        self._copy_raw_btn.clicked.connect(lambda: self.copy_raw_requested.emit(self._raw_drawer.toPlainText()))
        exp_head.addWidget(self._copy_raw_btn)

        self._retract_btn = QPushButton("▴", self._expanded_panel)
        self._retract_btn.setObjectName("GhostIconBtn")
        self._retract_btn.setFixedSize(24, 24)
        self._retract_btn.setToolTip("Retract transcript")
        self._retract_btn.clicked.connect(self.retract_drawer)
        exp_head.addWidget(self._retract_btn)
        exp_layout.addLayout(exp_head)

        self._raw_drawer = QPlainTextEdit(self._expanded_panel)
        self._raw_drawer.setReadOnly(True)
        self._raw_drawer.setPlaceholderText("Live raw speech...")
        exp_layout.addWidget(self._raw_drawer, 1)

        self._expanded_panel.setVisible(False)
        root.addWidget(self._expanded_panel)

        # Confirm delivery view
        self._confirm_panel = QWidget(self)
        conf_layout = QVBoxLayout(self._confirm_panel)
        conf_layout.setContentsMargins(0, 4, 0, 4)
        conf_layout.setSpacing(7)

        self._confirm_title = QLabel("Choose paste target", self._confirm_panel)
        self._confirm_title.setStyleSheet("color: #FFFFFF; font-size: 12px; font-weight: 700;")
        conf_layout.addWidget(self._confirm_title)

        self._confirm_sub = QLabel("", self._confirm_panel)
        self._confirm_sub.setWordWrap(True)
        self._confirm_sub.setStyleSheet("color: rgba(255,255,255,0.65); font-size: 11px;")
        conf_layout.addWidget(self._confirm_sub)

        self._confirm_preview = QPlainTextEdit(self._confirm_panel)
        self._confirm_preview.setReadOnly(True)
        conf_layout.addWidget(self._confirm_preview, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        conf_layout.addLayout(btn_row)

        self._paste_orig_btn = QPushButton("Paste original", self._confirm_panel)
        self._paste_orig_btn.setObjectName("PrimaryBtn")
        self._paste_orig_btn.setFixedHeight(26)
        self._paste_orig_btn.clicked.connect(self.paste_original_requested.emit)
        btn_row.addWidget(self._paste_orig_btn)

        self._paste_curr_btn = QPushButton("Paste here", self._confirm_panel)
        self._paste_curr_btn.setFixedHeight(26)
        self._paste_curr_btn.clicked.connect(self.paste_current_requested.emit)
        btn_row.addWidget(self._paste_curr_btn)

        self._copy_btn = QPushButton("Copy", self._confirm_panel)
        self._copy_btn.setFixedHeight(26)
        self._copy_btn.clicked.connect(self.copy_requested.emit)
        btn_row.addWidget(self._copy_btn)

        self._dismiss_btn = QPushButton("Dismiss", self._confirm_panel)
        self._dismiss_btn.setFixedHeight(26)
        self._dismiss_btn.clicked.connect(self.dismiss_requested.emit)
        btn_row.addWidget(self._dismiss_btn)

        self._confirm_panel.setVisible(False)
        root.addWidget(self._confirm_panel)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _apply_win32_no_activate(self, focusable=self._focusable)

    def _set_focusable(self, focusable: bool) -> None:
        if self._focusable == focusable:
            _apply_win32_no_activate(self, focusable=focusable)
            return
        self._focusable = focusable
        self.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus, not focusable)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, not focusable)
        if self.isVisible():
            self.show()
        _apply_win32_no_activate(self, focusable=focusable)

    def _set_exact_content_size(self, w: int, h: int) -> None:
        self.setFixedSize(int(w) + 2 * self.PAD, int(h) + 2 * self.PAD)

    def _position_beside_orb(self) -> None:
        orb_cx, orb_cy = self._orb_center
        vis_w = self.width() - 2 * self.PAD
        vis_h = self.height() - 2 * self.PAD

        if self._state in ("confirm", "flash"):
            vis_x = orb_cx - vis_w // 2
            vis_y = orb_cy - (20 if self._state == "confirm" else vis_h // 2)
        else:
            vis_x = orb_cx + 42
            vis_y = orb_cy - (self.COMPACT_H // 2)

        geo = self._avail_geo
        max_x = max(geo.x() + 10, geo.x() + geo.width() - vis_w - 10)
        max_y = max(geo.y() + 10, geo.y() + geo.height() - vis_h - 10)
        vis_x = max(geo.x() + 10, min(vis_x, max_x))
        vis_y = max(geo.y() + 10, min(vis_y, max_y))
        self.move(vis_x - self.PAD, vis_y - self.PAD)

    def update_anchor(self, orb_cx: int, orb_cy: int, avail_geo: QRect | None = None) -> None:
        self._orb_center = (orb_cx, orb_cy)
        if avail_geo is not None:
            self._avail_geo = avail_geo
        self._position_beside_orb()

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

    def _on_size_anim_step(self, val) -> None:
        t = float(val)
        cur_w = int(round(self._anim_from[0] + (self._anim_to[0] - self._anim_from[0]) * t))
        cur_h = int(round(self._anim_from[1] + (self._anim_to[1] - self._anim_from[1]) * t))
        self._set_exact_content_size(cur_w, cur_h)
        self._position_beside_orb()

    def _on_size_anim_finished(self) -> None:
        self._set_exact_content_size(self._anim_to[0], self._anim_to[1])
        self._position_beside_orb()
        if self._state == "listening":
            self._compact_panel.setVisible(not self._expanded)
            self._expanded_panel.setVisible(self._expanded)

    def expand_drawer(self) -> None:
        if self._state != "listening" or self._expanded:
            return
        self._expanded = True
        self._compact_panel.setVisible(False)
        self._expanded_panel.setVisible(True)
        self._size_anim.stop()
        self._anim_from = (self.width() - 2 * self.PAD, self.height() - 2 * self.PAD)
        self._anim_to = (self.EXPANDED_W, self.EXPANDED_H)
        self._size_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._size_anim.setStartValue(0.0)
        self._size_anim.setEndValue(1.0)
        self._size_anim.start()

    def retract_drawer(self) -> None:
        if self._state != "listening" or not self._expanded:
            return
        self._expanded = False
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._size_anim.stop()
        self._anim_from = (self.width() - 2 * self.PAD, self.height() - 2 * self.PAD)
        self._anim_to = (self.COMPACT_W, self.COMPACT_H)
        self._size_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._size_anim.setStartValue(0.0)
        self._size_anim.setEndValue(1.0)
        self._size_anim.start()

    def _handle_ctrl_c(self) -> None:
        if self._state != "confirm":
            return
        cursor = self._confirm_preview.textCursor()
        if cursor.hasSelection():
            self._confirm_preview.copy()
        else:
            self.copy_requested.emit()

    def show_listening(self, orb_cx: int, orb_cy: int, avail_geo: QRect) -> None:
        self._flash_timer.stop()
        self._size_anim.stop()
        self._set_focusable(False)
        self._state = "listening"
        self._expanded = False
        self._avail_geo = avail_geo
        self._orb_center = (orb_cx, orb_cy)

        self._ticker.reset("Listening...")
        self._raw_drawer.clear()
        self._drawer_title.setText("Raw transcript · 00:00")
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._expand_btn.setVisible(True)

        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._position_beside_orb()
        self._fade_in()

    def update_elapsed(self, elapsed_s: float) -> None:
        mins = int(elapsed_s) // 60
        secs = int(elapsed_s) % 60
        self._drawer_title.setText(f"Raw transcript · {mins:02d}:{secs:02d}")

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        if self._state != "listening":
            return
        text = full_raw or ticker_tail
        if text:
            self._ticker.set_text(text, placeholder=False)
        self._raw_drawer.setPlainText(full_raw)
        sb = self._raw_drawer.verticalScrollBar()
        sb.setValue(sb.maximum())

    def show_processing(self, label: str) -> None:
        self._size_anim.stop()
        self._set_focusable(False)
        self._state = "processing"
        self._expanded = False
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._expand_btn.setVisible(False)
        self._ticker.set_text(label, placeholder=True)
        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._position_beside_orb()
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
        self._flash_timer.stop()
        self._size_anim.stop()
        self._set_focusable(True)
        self._state = "confirm"
        self._expanded = False
        self._compact_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._confirm_panel.setVisible(True)

        if can_paste_original and original_alive and can_paste_current:
            self._confirm_title.setText("Choose paste target")
            self._confirm_sub.setText(f'Started in "{original_label}"')
            self._paste_orig_btn.setVisible(True)
            short_curr = current_label if len(current_label) <= 20 else current_label[:17].rstrip() + "..."
            self._paste_curr_btn.setText(f"Paste ({short_curr})")
            self._paste_curr_btn.setVisible(True)
        elif can_paste_current and not can_paste_original:
            self._confirm_title.setText("Original closed")
            self._confirm_sub.setText(f'"{original_label}" is no longer open.')
            self._paste_orig_btn.setVisible(False)
            short_curr = current_label if len(current_label) <= 20 else current_label[:17].rstrip() + "..."
            self._paste_curr_btn.setText(f"Paste ({short_curr})")
            self._paste_curr_btn.setVisible(True)
        else:
            self._confirm_title.setText("Ready to copy")
            self._confirm_sub.setText("No editable text input focused. Copy or highlight text to press Ctrl+C.")
            self._paste_orig_btn.setVisible(False)
            self._paste_curr_btn.setVisible(False)

        self._confirm_preview.setPlainText(final_text)
        self._set_exact_content_size(self.CONFIRM_W, self.CONFIRM_H)
        self._position_beside_orb()
        self._fade_in()
        self.activateWindow()
        self._confirm_preview.setFocus()

    def show_status_flash(self, message: str, duration_ms: int = 850) -> None:
        self._flash_timer.stop()
        self._size_anim.stop()
        self._set_focusable(False)
        self._state = "flash"
        self._expanded = False
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._expand_btn.setVisible(False)
        self._ticker.set_text(message, placeholder=False)
        self._set_exact_content_size(self.FLASH_W, self.FLASH_H)
        self._position_beside_orb()
        self._fade_in()
        self._flash_timer.start(duration_ms)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pad = self.PAD
        rect = QRectF(pad, pad, self.width() - 2 * pad, self.height() - 2 * pad)
        if rect.width() <= 0 or rect.height() <= 0:
            return
        radius = min(20.0, rect.height() / 2.0)

        steps = 7
        for k in range(steps, 0, -1):
            frac = k / float(steps)
            expand = 9.0 * frac
            dy = 3.5 * frac
            alpha = int(17.0 * ((1.0 - frac * 0.85) ** 2))
            srect = rect.adjusted(-expand, -expand + dy, expand, expand + dy)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(srect, radius + expand * 0.5, radius + expand * 0.5)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 12, 14, 242))
        painter.drawRoundedRect(rect, radius, radius)

        sheen = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.top() + 16.0)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 16))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setBrush(sheen)
        painter.drawRoundedRect(rect, radius, radius)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)


class FloatingOverlay(QObject):
    """Coordinates the detached vibrating-wire potato orb and right-side expandable stream."""

    stop_requested = Signal()
    cancel_requested = Signal()
    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    copy_raw_requested = Signal(str)
    dismiss_requested = Signal()

    def __init__(self, icon_path: Path | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._orb = _OrbWindow(icon_path=icon_path)
        self._stream = _StreamWindow()

        self._orb.stop_requested.connect(self.stop_requested.emit)
        self._orb.cancel_requested.connect(self.cancel_requested.emit)
        self._orb.orb_moved.connect(lambda cx, cy: self._stream.update_anchor(cx, cy))

        self._stream.paste_original_requested.connect(self.paste_original_requested.emit)
        self._stream.paste_current_requested.connect(self.paste_current_requested.emit)
        self._stream.copy_requested.connect(self.copy_requested.emit)
        self._stream.copy_raw_requested.connect(self.copy_raw_requested.emit)
        self._stream.dismiss_requested.connect(self.dismiss_requested.emit)

    def window_handles(self) -> set[int]:
        handles: set[int] = set()
        for w in (self._orb, self._stream):
            try:
                handles.add(int(w.winId()))
            except Exception:
                pass
        return handles

    def show_listening(self, monitor_rect: tuple[int, int, int, int] | None = None) -> None:
        avail_geo = resolve_monitor_available_geometry(monitor_rect)
        orb_cx, orb_cy = compute_orb_center_for_rect(
            avail_geo.x(), avail_geo.y(), avail_geo.width(), avail_geo.height()
        )
        self._orb.center_on(orb_cx, orb_cy)
        self._orb.start_active()
        self._stream.show_listening(orb_cx, orb_cy, avail_geo)

    def update_live_audio(self, rms: float, elapsed_s: float) -> None:
        self._orb.set_rms(rms)
        self._stream.update_elapsed(elapsed_s)

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        self._stream.update_live_transcript(full_raw, ticker_tail)

    def show_processing(self, label: str = "Cleaning...") -> None:
        self._orb.set_rms(0.0)
        self._stream.show_processing(label)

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
        self._orb.stop_active()
        self._stream.show_confirm_delivery(
            final_text=final_text,
            original_label=original_label,
            original_alive=original_alive,
            current_label=current_label,
            can_paste_original=can_paste_original,
            can_paste_current=can_paste_current,
        )

    def show_status_flash(
        self,
        message: str,
        duration_ms: int = 850,
        monitor_rect: tuple[int, int, int, int] | None = None,
    ) -> None:
        self._orb.stop_active()
        if not self._stream.isVisible() and monitor_rect is not None:
            avail_geo = resolve_monitor_available_geometry(monitor_rect)
            orb_cx, orb_cy = compute_orb_center_for_rect(
                avail_geo.x(), avail_geo.y(), avail_geo.width(), avail_geo.height()
            )
            self._stream.update_anchor(orb_cx, orb_cy, avail_geo)
        self._stream.show_status_flash(message, duration_ms=duration_ms)

    def hide(self) -> None:
        self._orb.stop_active()
        self._stream.hide()

    def close(self) -> None:
        self._orb.close()
        self._stream.close()
