"""Detached live-waveform circular potato orb and right-side expandable text stream."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Callable

if os.name == "nt":
    from ctypes import wintypes


from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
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
    QTextCursor,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# Unified neutral monochrome palette shared across the entire overlay
BG_SURFACE = "#0A0A0A"
BG_ELEVATED = "#141414"
BG_HOVER = "#1E1E1E"
BG_PRESSED = "#282828"
BORDER_MAIN = "#262626"
BORDER_HOVER = "#3D3D3D"
DIVIDER_COLOR = "#1F1F1F"
TEXT_PRIMARY = "#D5D5D5"
TEXT_MUTED = "#7A7A7A"


def _clean_font(pt: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return a clean UI sans-serif font configured with grayscale antialiasing."""
    if os.name == "nt":
        font = QFont("Segoe UI")
    else:
        font = QFont("Inter")
        font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPointSizeF(pt)
    font.setWeight(weight)
    font.setStyleStrategy(
        QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.NoSubpixelAntialias
    )
    return font


def compute_wire_gain(
    rms: float,
    noise_floor: float = 0.0,
    speech_span: float = 0.025,
) -> float:
    """Map raw RMS above an adaptive noise floor into a normalized [0.0, 1.0] excitation gain."""
    val = max(0.0, float(rms))
    gate = max(0.0, float(noise_floor)) * 1.35 + 0.0012
    excess = val - gate
    if excess <= 0.0:
        return 0.0
    span = max(0.018, float(speech_span))
    norm = min(1.0, excess / (span * 2.2))
    return min(1.0, norm ** 0.85)


class _WireLevelNormalizer:
    """Adapts RMS gain to each microphone's ambient floor and speaking volume."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._initialized = False
        self._noise_floor = 0.0
        self._speech_span = 0.025

    def update(self, rms: float) -> float:
        val = max(0.0, float(rms))
        if not self._initialized:
            self._noise_floor = min(val, 0.020)
            self._initialized = True
        elif val < self._noise_floor:
            self._noise_floor = (self._noise_floor * 0.75) + (val * 0.25)
        elif val < (self._noise_floor * 1.4 + 0.002):
            self._noise_floor = (self._noise_floor * 0.985) + (val * 0.015)

        excess = max(0.0, val - (self._noise_floor * 1.35 + 0.0012))
        if excess > self._speech_span:
            self._speech_span = (self._speech_span * 0.88) + (excess * 0.12)
        elif excess > 0.0:
            self._speech_span = max(0.018, self._speech_span * 0.996)

        return compute_wire_gain(val, self._noise_floor, self._speech_span)


class _SpectrumNormalizer:
    """Normalizes 32 voice-frequency FFT bands against an adaptive per-band room noise floor."""

    def __init__(self, num_bands: int = 32) -> None:
        self._num_bands = num_bands
        self.reset()

    def reset(self) -> None:
        self._floors: list[float] | None = None
        self._peak = 0.006

    def update(self, bands: list[float]) -> tuple[list[float], float]:
        if not bands:
            return ([0.0] * self._num_bands, 0.0)

        vals = [max(0.0, float(b)) for b in bands[: self._num_bands]]
        if len(vals) < self._num_bands:
            vals.extend([0.0] * (self._num_bands - len(vals)))

        if self._floors is None:
            self._floors = [min(v, 0.015) for v in vals]
        else:
            for i, v in enumerate(vals):
                fl = self._floors[i]
                if v < fl:
                    self._floors[i] = (fl * 0.75) + (v * 0.25)
                elif v < (fl * 1.65 + 0.0005):
                    self._floors[i] = (fl * 0.96) + (v * 0.04)

        excess = [
            max(0.0, vals[i] - (self._floors[i] * 1.55 + 0.00035))
            for i in range(self._num_bands)
        ]
        cur_max = max(excess) if excess else 0.0
        active_bands = sum(1 for e in excess if e > 0.00025)
        if active_bands < 3 and cur_max < 0.0035:
            self._peak = max(0.0035, self._peak * 0.993)
            return ([0.0] * self._num_bands, 0.0)

        if cur_max > self._peak:
            self._peak = (self._peak * 0.80) + (cur_max * 0.20)
        else:
            self._peak = max(0.0035, self._peak * 0.993)

        denom = max(0.0035, self._peak * 0.95)
        norm_bands = [
            math.tanh(1.65 * ((e / denom) ** 0.65)) if e > 0.0 else 0.0
            for e in excess
        ]
        energy = min(1.0, max(norm_bands) if norm_bands else 0.0)
        return (norm_bands, energy)


def _nearest_screen_rect(x: int, y: int, screens: list[QRect]) -> QRect:
    """Return the screen containing (x, y), or the nearest screen by Euclidean distance."""
    for s in screens:
        if s.contains(x, y):
            return s
    best = screens[0]
    best_dist = float("inf")
    for s in screens:
        cx = max(s.x(), min(x, s.x() + s.width() - 1))
        cy = max(s.y(), min(y, s.y() + s.height() - 1))
        d = (x - cx) ** 2 + (y - cy) ** 2
        if d < best_dist:
            best_dist = d
            best = s
    return best


def resolve_all_screen_available_geometries() -> list[QRect]:
    """Return Qt availableGeometry for every attached monitor."""
    screens = QGuiApplication.screens()
    if not screens:
        return [QRect(0, 0, 1920, 1040)]
    return [s.availableGeometry() for s in screens]


def clamp_orb_to_screens(
    orb_cx: int,
    orb_cy: int,
    screens: list[QRect],
    *,
    stream_w: int = 0,
    stream_h: int = 0,
    compact_h: int = 40,
    margin: int = 10,
) -> tuple[int, int]:
    """Clamp (orb_cx, orb_cy) to true physical outer edges across multi-monitor layouts."""
    if not screens:
        return (int(orb_cx), int(orb_cy))

    gap_tol = 16
    left_ext = 64
    right_ext = (margin + 34 + max(0, int(stream_w))) if stream_w > 0 else 34
    top_ext = 44
    bot_ext = (
        max(44, margin + max(0, int(stream_h) - (compact_h // 2)))
        if stream_h > 0
        else 44
    )

    host = _nearest_screen_rect(int(orb_cx), int(orb_cy), screens)
    ref_y = max(host.y(), min(int(orb_cy), host.y() + host.height() - 1))

    # Expand horizontally connected monitor chain at ref_y so interior monitor seams stay free.
    h_chain: list[QRect] = [host]
    changed = True
    while changed:
        changed = False
        cur_left = min(s.x() for s in h_chain)
        cur_right = max(s.x() + s.width() for s in h_chain)
        for s in screens:
            if s in h_chain:
                continue
            if not (s.y() - gap_tol <= ref_y <= s.y() + s.height() + gap_tol):
                continue
            s_left, s_right = s.x(), s.x() + s.width()
            if s_left <= cur_right + gap_tol and s_right >= cur_left - gap_tol:
                h_chain.append(s)
                changed = True

    outer_left = min(s.x() for s in h_chain)
    outer_right = max(s.x() + s.width() for s in h_chain)
    min_cx = outer_left + left_ext
    max_cx = max(min_cx, outer_right - right_ext)
    cx = max(min_cx, min(int(orb_cx), max_cx))

    def _vertical_col_bounds(seed: QRect) -> tuple[int, int]:
        v_chain = [seed]
        v_changed = True
        while v_changed:
            v_changed = False
            c_top = min(v.y() for v in v_chain)
            c_bot = max(v.y() + v.height() for v in v_chain)
            s_l, s_r = seed.x(), seed.x() + seed.width()
            for v in screens:
                if v in v_chain:
                    continue
                if v.x() + v.width() <= s_l + 40 or v.x() >= s_r - 40:
                    continue
                if v.y() <= c_bot + gap_tol and (v.y() + v.height()) >= c_top - gap_tol:
                    v_chain.append(v)
                    v_changed = True
        return min(v.y() for v in v_chain), max(v.y() + v.height() for v in v_chain)

    foot_left = cx - (left_ext - margin)
    foot_right = cx + (right_ext - margin)
    overlapping = [
        s for s in h_chain if (s.x() + s.width()) > foot_left and s.x() < foot_right
    ] or [host]

    col_bounds = [_vertical_col_bounds(s) for s in overlapping]
    safe_top = max(tb[0] for tb in col_bounds)
    safe_bot = min(tb[1] for tb in col_bounds)
    if safe_top + top_ext > safe_bot - bot_ext:
        safe_top, safe_bot = _vertical_col_bounds(host)
        h_min_cx = host.x() + left_ext
        h_max_cx = max(h_min_cx, host.x() + host.width() - right_ext)
        cx = max(h_min_cx, min(cx, h_max_cx))

    min_cy = safe_top + top_ext
    max_cy = max(min_cy, safe_bot - bot_ext)
    cy = max(min_cy, min(int(orb_cy), max_cy))
    return (int(cx), int(cy))


def clamp_orb_center(
    orb_cx: int,
    orb_cy: int,
    avail_geo: QRect,
    stream_w: int = 310,
    stream_h: int = 40,
    compact_h: int = 40,
) -> tuple[int, int]:
    """Clamp (orb_cx, orb_cy) so orb and right-side stream stay locked cleanly inside avail_geo."""
    return clamp_orb_to_screens(
        orb_cx,
        orb_cy,
        [avail_geo],
        stream_w=stream_w,
        stream_h=stream_h,
        compact_h=compact_h,
    )


def _apply_win32_no_activate(widget: QWidget, focusable: bool) -> None:
    """Toggle Win32 WS_EX_NOACTIVATE cleanly on a top-level frameless widget."""
    if os.name != "nt":
        return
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


class _VectorCircleButton(QWidget):
    """Pure QPainter circular button emitting clean hover signals for embedded UI tooltips."""

    clicked = Signal()
    hover_changed = Signal(bool)

    def __init__(self, kind: str, tooltip: str, parent: QWidget, size: int = 24) -> None:
        super().__init__(parent)
        self._kind = kind
        self.tooltip_text = tooltip
        self._live_visible = True
        self._opacity = 1.0 if kind == "collapse" else 0.0
        self._hovered = False
        self._pressed = False
        self.setFixedSize(size, size)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def set_active_state(self, visible: bool) -> None:
        self._live_visible = bool(visible)
        self.tooltip_text = "Hide Live Text" if self._live_visible else "Show Live Text"
        self.update()

    def set_progress(self, progress: float) -> None:
        self._opacity = max(0.0, min(1.0, float(progress)))
        self.setVisible(self._opacity > 0.03)
        self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.hover_changed.emit(True)
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self._pressed = False
        self.hover_changed.emit(False)
        self.update()

    def hideEvent(self, event) -> None:
        if self._hovered or self._pressed:
            self._hovered = False
            self._pressed = False
            self.hover_changed.emit(False)
        super().hideEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.hover_changed.emit(False)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self.update()
        if was_pressed and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _paint_shape(self, p: QPainter, w: float, h: float) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = w / 2.0
        cy = h / 2.0
        circle = QRectF(1.0, 1.0, w - 2.0, h - 2.0)

        if self._kind == "stop":
            fill = QColor("#BDBDBD") if self._pressed else (QColor("#EAEAEA") if self._hovered else QColor(TEXT_PRIMARY))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawEllipse(circle)
            p.setBrush(QColor(BG_SURFACE))
            sq = 7.6
            p.drawRoundedRect(QRectF(cx - sq / 2.0, cy - sq / 2.0, sq, sq), 1.6, 1.6)
        elif self._kind == "cancel":
            if self._pressed:
                fill = QColor("#4A1B20")
                ring = QColor("#FF8C96")
                fg = QColor("#FFA4AC")
            elif self._hovered:
                fill = QColor("#3A161A")
                ring = QColor("#D9535F")
                fg = QColor("#FF8A93")
            else:
                fill = QColor(BG_SURFACE)
                ring = QColor(BORDER_MAIN)
                fg = QColor(TEXT_PRIMARY)
            p.setPen(QPen(ring, 1.0))
            p.setBrush(fill)
            p.drawEllipse(circle)
            pen = QPen(fg, 1.65)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            d = 3.5
            p.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
            p.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))
        elif self._kind == "live_toggle":
            if self._pressed:
                fill = QColor(BG_PRESSED)
                ring = QColor(BORDER_HOVER)
            elif self._hovered:
                fill = QColor(BG_HOVER)
                ring = QColor(BORDER_HOVER)
            else:
                fill = QColor(BG_SURFACE)
                ring = QColor(BORDER_MAIN)
            p.setPen(QPen(ring, 1.0))
            p.setBrush(fill)
            p.drawEllipse(circle)

            fg = QColor(TEXT_PRIMARY) if (self._live_visible or self._hovered) else QColor(TEXT_MUTED)
            bar_pen = QPen(fg, 1.5)
            bar_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(bar_pen)
            p.drawLine(QPointF(cx - 4.4, cy - 3.0), QPointF(cx + 4.4, cy - 3.0))
            p.drawLine(QPointF(cx - 4.4, cy), QPointF(cx + 4.4, cy))
            p.drawLine(QPointF(cx - 4.4, cy + 3.0), QPointF(cx + 1.6, cy + 3.0))

            if not self._live_visible:
                halo_pen = QPen(fill, 3.0)
                halo_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(halo_pen)
                p.drawLine(QPointF(cx - 4.8, cy + 4.8), QPointF(cx + 4.8, cy - 4.8))

                slash_pen = QPen(QColor(TEXT_PRIMARY), 1.5)
                slash_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(slash_pen)
                p.drawLine(QPointF(cx - 4.8, cy + 4.8), QPointF(cx + 4.8, cy - 4.8))
        else:
            if self._pressed:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(BG_PRESSED))
                p.drawEllipse(circle)
            elif self._hovered:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(BG_HOVER))
                p.drawEllipse(circle)
            fg = QColor(TEXT_PRIMARY) if (self._hovered or self._pressed) else QColor(TEXT_MUTED)
            pen = QPen(fg, 1.65)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            path.moveTo(cx - 4.0, cy + 1.8)
            path.lineTo(cx, cy - 2.2)
            path.lineTo(cx + 4.0, cy + 1.8)
            p.drawPath(path)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        if self._opacity <= 0.01:
            return
        w = float(self.width())
        h = float(self.height())
        if self._opacity >= 0.99:
            painter = QPainter(self)
            self._paint_shape(painter, w, h)
            return

        dpr = self.devicePixelRatioF() or 1.0
        buf = QImage(
            max(1, int(round(w * dpr))),
            max(1, int(round(h * dpr))),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        buf.setDevicePixelRatio(dpr)
        buf.fill(Qt.GlobalColor.transparent)
        bp = QPainter(buf)
        self._paint_shape(bp, w, h)
        bp.end()

        painter = QPainter(self)
        painter.setOpacity(self._opacity)
        painter.drawImage(0, 0, buf)


class _VectorPillButton(QWidget):
    """Crisp custom-painted monochrome pill button with grayscale-antialiased text."""

    clicked = Signal()

    def __init__(
        self,
        text: str,
        *,
        primary: bool = False,
        height: int = 24,
        font_pt: float = 9.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._text = text
        self._primary = primary
        self._height = height
        self._font = _clean_font(font_pt, QFont.Weight.DemiBold)
        self._hovered = False
        self._pressed = False
        self._base_text = text

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._restore_label)

        self.setFixedHeight(height)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._update_width()

    def setText(self, text: str) -> None:
        self._flash_timer.stop()
        self._base_text = text
        self._text = text
        self._update_width()
        self.update()

    def flash_label(self, temp_text: str, duration_ms: int = 1100) -> None:
        self._flash_timer.stop()
        self._text = temp_text
        self._update_width()
        self.update()
        self._flash_timer.start(duration_ms)

    def _restore_label(self) -> None:
        self._text = self._base_text
        self._update_width()
        self.update()

    def _update_width(self) -> None:
        fm = QFontMetrics(self._font)
        pad_x = 24 if self._primary else 20
        self.setFixedWidth(max(52, fm.horizontalAdvance(self._text) + pad_x))

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self._font)
        pad_x = 24 if self._primary else 20
        return QSize(max(52, fm.horizontalAdvance(self._text) + pad_x), self._height)

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self._pressed = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self.update()
        if was_pressed and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        radius = rect.height() / 2.0

        if self._primary:
            bg = QColor("#BDBDBD") if self._pressed else (QColor("#EAEAEA") if self._hovered else QColor(TEXT_PRIMARY))
            fg = QColor(BG_SURFACE)
            painter.setPen(Qt.PenStyle.NoPen)
        else:
            if self._pressed:
                bg = QColor(BG_PRESSED)
                border = QColor(BORDER_HOVER)
            elif self._hovered:
                bg = QColor(BG_HOVER)
                border = QColor(BORDER_HOVER)
            else:
                bg = QColor(BG_ELEVATED)
                border = QColor(BORDER_MAIN)
            fg = QColor(TEXT_PRIMARY)
            painter.setPen(QPen(border, 1.0))

        painter.setBrush(bg)
        painter.drawRoundedRect(rect, radius, radius)

        painter.setFont(self._font)
        painter.setPen(fg)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._text)


class _VectorTargetButton(QWidget):
    """Full-width monochrome target selector card wrapping window/input names cleanly without truncation."""

    clicked = Signal()

    def __init__(
        self,
        badge: str,
        label: str = "",
        *,
        primary: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._badge = badge.upper()
        self.target_label = label
        self._primary = primary
        self._hovered = False
        self._pressed = False
        self._badge_font = _clean_font(7.5, QFont.Weight.Bold)
        self._label_font = _clean_font(9.0, QFont.Weight.DemiBold)
        self.setFixedHeight(54)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def set_target(self, badge: str, label: str) -> None:
        self._badge = badge.upper()
        self.target_label = label
        self.update()

    def setText(self, text: str) -> None:
        self.target_label = text
        self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self._pressed = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self.update()
        if was_pressed and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        radius = 10.0

        if self._primary:
            bg = QColor("#BDBDBD") if self._pressed else (QColor("#EAEAEA") if self._hovered else QColor(TEXT_PRIMARY))
            badge_fg = QColor("#4A4A4A")
            label_fg = QColor(BG_SURFACE)
            painter.setPen(Qt.PenStyle.NoPen)
        else:
            if self._pressed:
                bg = QColor(BG_PRESSED)
                border = QColor(BORDER_HOVER)
            elif self._hovered:
                bg = QColor(BG_HOVER)
                border = QColor(BORDER_HOVER)
            else:
                bg = QColor(BG_ELEVATED)
                border = QColor(BORDER_MAIN)
            badge_fg = QColor(TEXT_MUTED)
            label_fg = QColor(TEXT_PRIMARY)
            painter.setPen(QPen(border, 1.0))

        painter.setBrush(bg)
        painter.drawRoundedRect(rect, radius, radius)

        inner = rect.adjusted(12.0, 5.0, -12.0, -5.0)
        badge_rect = QRectF(inner.left(), inner.top(), inner.width(), 12.0)
        label_rect = QRectF(inner.left(), inner.top() + 13.0, inner.width(), max(14.0, inner.height() - 13.0))

        painter.setFont(self._badge_font)
        painter.setPen(badge_fg)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._badge)

        display_label = self.target_label
        if len(display_label) > 120:
            display_label = display_label[:117].rstrip() + "..."
        painter.setFont(self._label_font)
        painter.setPen(label_fg)
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
            display_label,
        )


class _HairlineDivider(QWidget):
    """Crisp 1px horizontal divider separating content from the footer row."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.fillRect(0, 0, self.width(), 1, QColor(DIVIDER_COLOR))


class _InsetWell(QWidget):
    """Solid dark neutral container hosting borderless text without QSS border artifacts."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BG_ELEVATED))
        painter.drawRoundedRect(rect, 10.0, 10.0)


def _lerp_color(a: QColor, b: QColor, t: float) -> QColor:
    f = max(0.0, min(1.0, float(t)))
    return QColor(
        int(round(a.red() + (b.red() - a.red()) * f)),
        int(round(a.green() + (b.green() - a.green()) * f)),
        int(round(a.blue() + (b.blue() - a.blue()) * f)),
        int(round(a.alpha() + (b.alpha() - a.alpha()) * f)),
    )


class _OrbWindow(QWidget):
    """40px circular potato orb whose own border warbles with live voice FFT bands."""

    stop_requested = Signal()
    cancel_requested = Signal()
    toggle_live_requested = Signal()
    orb_moved = Signal(int, int)

    CANVAS_W = 256
    CANVAS_H = 104
    ORB_CX = 212
    ORB_CY = 52
    ORB_RADIUS = 20.0
    ICON_RADIUS = 16.0

    compute_wire_gain = staticmethod(compute_wire_gain)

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

        self._svg_renderer: QSvgRenderer | None = None
        self._pixmap: QPixmap | None = None
        if icon_path is not None:
            svg_candidate = icon_path.with_suffix(".svg")
            if svg_candidate.is_file():
                renderer = QSvgRenderer(str(svg_candidate))
                if renderer.isValid():
                    self._svg_renderer = renderer
            if icon_path.is_file():
                self._pixmap = QPixmap(str(icon_path))

        self._normalizer = _WireLevelNormalizer()
        self._spec_norm = _SpectrumNormalizer(32)
        self._has_live_spectrum = False
        self._rms_gain = 0.0
        self._target_bands = [0.0] * 32
        self._smooth_bands = [0.0] * 32
        self._target_energy = 0.0
        self._energy = 0.0
        self._phase = 0.0
        self._spin_angle = 0.0
        self._spin_boost = 0.0

        self._hovered = False
        self._sat_progress = 0.0
        self._drag_offset: QPoint | None = None
        self._screens: list[QRect] = [QRect(0, 0, 1920, 1040)]
        self._stream_size_provider: Callable[[], tuple[int, int]] | None = None

        self._tip_text = ""
        self._tip_cy = 52.0
        self._tip_right_base = 160.0
        self._tip_progress = 0.0
        self._tip_target = False
        self._tip_font = _clean_font(9.0, QFont.Weight.Medium)
        self._tip_anim = QVariantAnimation(self)
        self._tip_anim.valueChanged.connect(self._on_tip_anim_step)

        self._cancel_btn = _VectorCircleButton("cancel", "Cancel", self, size=24)
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        self._cancel_btn.hover_changed.connect(
            lambda h: self._on_satellite_hover("Cancel", 22.0, 160.0, h)
        )

        self._toggle_live_btn = _VectorCircleButton("live_toggle", "Hide Live Text", self, size=24)
        self._toggle_live_btn.clicked.connect(self.toggle_live_requested.emit)
        self._toggle_live_btn.hover_changed.connect(
            lambda h: self._on_satellite_hover(self._toggle_live_btn.tooltip_text, 52.0, 148.0, h)
        )

        self._stop_btn = _VectorCircleButton("stop", "Stop", self, size=24)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        self._stop_btn.hover_changed.connect(
            lambda h: self._on_satellite_hover("Stop", 82.0, 160.0, h)
        )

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

    def set_drag_bounds(
        self,
        avail_or_screens: QRect | list[QRect],
        stream_size_provider: Callable[[], tuple[int, int]] | None = None,
    ) -> None:
        if isinstance(avail_or_screens, QRect):
            self._screens = [avail_or_screens]
        elif avail_or_screens:
            self._screens = list(avail_or_screens)
        if stream_size_provider is not None:
            self._stream_size_provider = stream_size_provider

    def set_live_visible(self, visible: bool) -> None:
        self._toggle_live_btn.set_active_state(visible)
        if self._tip_target and abs(self._tip_cy - 52.0) < 1.0:
            self._tip_text = self._toggle_live_btn.tooltip_text
            self.update()

    def trigger_swirl_spin_boost(self) -> None:
        """Briefly boost waveform ring rotation while absorbing the closing live box."""
        self._spin_boost = 1.0

    def center_on(self, orb_cx: int, orb_cy: int) -> None:
        self.move(orb_cx - self.ORB_CX, orb_cy - self.ORB_CY)

    def orb_global_center(self) -> tuple[int, int]:
        return (self.x() + self.ORB_CX, self.y() + self.ORB_CY)

    def start_active(self) -> None:
        self._normalizer.reset()
        self._spec_norm.reset()
        self._has_live_spectrum = False
        self._rms_gain = 0.0
        self._target_bands = [0.0] * 32
        self._smooth_bands = [0.0] * 32
        self._target_energy = 0.0
        self._energy = 0.0
        self._spin_angle = 0.0
        self._spin_boost = 0.0
        self._hovered = False
        self._sat_progress = 0.0
        self._tip_text = ""
        self._tip_progress = 0.0
        self._tip_target = False
        self._tip_anim.stop()
        self._position_satellites(0.0)
        self._wire_timer.start()
        self.show()

    def stop_active(self) -> None:
        self._wire_timer.stop()
        self._retract_timer.stop()
        self._sat_anim.stop()
        self._tip_anim.stop()
        self._hovered = False
        self._sat_progress = 0.0
        self._spin_boost = 0.0
        self._tip_text = ""
        self._tip_progress = 0.0
        self._tip_target = False
        self._position_satellites(0.0)
        self.hide()

    def set_spectrum(self, bands: list[float]) -> None:
        self._has_live_spectrum = True
        norm_bands, energy = self._spec_norm.update(bands)
        self._target_bands = norm_bands
        self._target_energy = energy

    def set_rms(self, rms: float) -> None:
        gain = self._normalizer.update(rms)
        self._rms_gain = gain
        if not self._has_live_spectrum:
            self._target_energy = gain
            if gain <= 0.0:
                self._target_bands = [0.0] * 32
            else:
                self._target_bands = [
                    gain * (0.55 + 0.45 * math.sin(i * 0.45 + self._phase))
                    for i in range(32)
                ]

    def _tick_wire(self) -> None:
        for i in range(32):
            tgt = self._target_bands[i]
            cur = self._smooth_bands[i]
            rate = 0.48 if tgt > cur else 0.22
            nxt = cur + (tgt - cur) * rate
            if nxt < 0.004 and tgt <= 0.001:
                nxt = 0.0
            self._smooth_bands[i] = nxt

        e_rate = 0.42 if self._target_energy > self._energy else 0.20
        self._energy += (self._target_energy - self._energy) * e_rate
        if self._energy < 0.003 and self._target_energy <= 0.001:
            self._energy = 0.0
        self._phase += 0.10 + self._energy * 0.14
        if self._spin_boost > 0.001:
            self._spin_boost *= 0.90
        else:
            self._spin_boost = 0.0
        self._spin_angle = (
            self._spin_angle + 0.0025 + self._energy * 0.0045 + self._spin_boost * 0.055
        ) % math.tau
        self.update()

    def _on_tip_anim_step(self, value) -> None:
        self._tip_progress = float(value)
        if self._tip_progress <= 0.01 and not self._tip_target:
            self._tip_text = ""
        self.update()

    def _on_satellite_hover(self, label: str, cy: float, right_base: float, hovered: bool) -> None:
        if hovered:
            self._tip_text = label
            self._tip_cy = cy
            self._tip_right_base = right_base
            self._tip_target = True
            self._tip_anim.stop()
            self._tip_anim.setDuration(130)
            self._tip_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._tip_anim.setStartValue(self._tip_progress)
            self._tip_anim.setEndValue(1.0)
            self._tip_anim.start()
        elif self._tip_text == label:
            self._tip_target = False
            self._tip_anim.stop()
            self._tip_anim.setDuration(90)
            self._tip_anim.setEasingCurve(QEasingCurve.Type.InCubic)
            self._tip_anim.setStartValue(self._tip_progress)
            self._tip_anim.setEndValue(0.0)
            self._tip_anim.start()

    def _position_satellites(self, p: float) -> None:
        self._sat_progress = p
        c_cx = self.ORB_CX + (176.0 - self.ORB_CX) * p
        c_cy = self.ORB_CY + (22.0 - self.ORB_CY) * p
        t_cx = self.ORB_CX + (164.0 - self.ORB_CX) * p
        t_cy = self.ORB_CY + (52.0 - self.ORB_CY) * p
        s_cx = self.ORB_CX + (176.0 - self.ORB_CX) * p
        s_cy = self.ORB_CY + (82.0 - self.ORB_CY) * p
        half_c = self._cancel_btn.width() / 2.0
        half_t = self._toggle_live_btn.width() / 2.0
        half_s = self._stop_btn.width() / 2.0
        self._cancel_btn.move(int(round(c_cx - half_c)), int(round(c_cy - half_c)))
        self._toggle_live_btn.move(int(round(t_cx - half_t)), int(round(t_cy - half_t)))
        self._stop_btn.move(int(round(s_cx - half_s)), int(round(s_cy - half_s)))
        self._cancel_btn.set_progress(p)
        self._toggle_live_btn.set_progress(p)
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
        return (dx * dx + dy * dy) <= (28 * 28)

    def _is_in_hover_zone(self, pos: QPoint) -> bool:
        if self._is_in_orb(pos):
            return True
        if self._hovered or self._sat_progress > 0.05:
            return 146 <= pos.x() <= 246 and 6 <= pos.y() <= 98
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
            raw_cx = new_top_left.x() + self.ORB_CX
            raw_cy = new_top_left.y() + self.ORB_CY
            stream_w, stream_h = (
                self._stream_size_provider() if self._stream_size_provider is not None else (0, 0)
            )
            cx, cy = clamp_orb_to_screens(
                raw_cx, raw_cy, self._screens, stream_w=stream_w, stream_h=stream_h
            )
            self.center_on(cx, cy)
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

    def _paint_embedded_tooltip(self, painter: QPainter) -> None:
        p = self._tip_progress
        if p <= 0.02 or not self._tip_text:
            return

        fm = QFontMetrics(self._tip_font)
        tip_w = float(fm.horizontalAdvance(self._tip_text) + 18)
        tip_h = 24.0
        right_x = self._tip_right_base - 6.0 * p
        left_x = max(2.0, right_x - tip_w)
        top_y = self._tip_cy - tip_h / 2.0
        rect = QRectF(left_x + 0.5, top_y + 0.5, tip_w - 1.0, tip_h - 1.0)
        radius = (tip_h - 1.0) / 2.0

        def draw_pill(target: QPainter, target_rect: QRectF) -> None:
            target.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            target.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            target.setPen(Qt.PenStyle.NoPen)
            target.setBrush(QColor(BG_SURFACE))
            target.drawRoundedRect(target_rect, radius, radius)

            target.setBrush(Qt.BrushStyle.NoBrush)
            target.setPen(QPen(QColor(BORDER_MAIN), 1.0))
            target.drawRoundedRect(target_rect, radius, radius)

            target.setFont(self._tip_font)
            target.setPen(QColor(TEXT_PRIMARY))
            target.drawText(target_rect, Qt.AlignmentFlag.AlignCenter, self._tip_text)

        if p >= 0.99:
            draw_pill(painter, rect)
            return

        dpr = self.devicePixelRatioF() or 1.0
        iw = max(1, int(round((tip_w + 2.0) * dpr)))
        ih = max(1, int(round((tip_h + 2.0) * dpr)))
        buf = QImage(iw, ih, QImage.Format.Format_ARGB32_Premultiplied)
        buf.setDevicePixelRatio(dpr)
        buf.fill(Qt.GlobalColor.transparent)
        bp = QPainter(buf)
        draw_pill(bp, QRectF(1.0, 1.0, tip_w - 1.0, tip_h - 1.0))
        bp.end()

        painter.save()
        painter.setOpacity(p)
        painter.drawImage(QPointF(left_x - 0.5, top_y - 0.5), buf)
        painter.restore()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        cx = float(self.ORB_CX)
        cy = float(self.ORB_CY)
        r = self.ORB_RADIUS

        for k in range(7, 0, -1):
            frac = k / 7.0
            sr = r + 7.5 * frac
            dy = 2.5 * frac
            alpha = int(15.0 * ((1.0 - frac * 0.85) ** 2))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawEllipse(QRectF(cx - sr, cy - sr + dy, sr * 2.0, sr * 2.0))

        # Build continuous closed voice-frequency wire path folded symmetrically and spinning smoothly
        pts = 64
        b16 = [max(self._smooth_bands[2 * i], self._smooth_bands[2 * i + 1]) for i in range(16)]
        ring16 = b16 + list(reversed(b16)) + b16 + list(reversed(b16))
        ring_pts: list[QPointF] = []
        for k in range(pts):
            theta = (k / float(pts)) * math.tau + self._spin_angle
            env = (
                0.22 * ring16[(k - 1) % pts]
                + 0.56 * ring16[k]
                + 0.22 * ring16[(k + 1) % pts]
            )
            if env <= 0.0:
                disp = 0.0
            else:
                wave = (
                    math.sin(self._phase * 2.2 + k * 0.45) * 0.65
                    + math.cos(self._phase * 3.3 - k * 0.75) * 0.35
                )
                disp = max(-2.4, min(7.5, env * (2.6 + 4.9 * wave)))
            rad = r + disp
            ring_pts.append(QPointF(cx + rad * math.cos(theta), cy + rad * math.sin(theta)))

        wire_path = QPainterPath()
        start_mid = QPointF(
            0.5 * (ring_pts[-1].x() + ring_pts[0].x()),
            0.5 * (ring_pts[-1].y() + ring_pts[0].y()),
        )
        wire_path.moveTo(start_mid)
        for i in range(pts):
            nxt = ring_pts[(i + 1) % pts]
            mid = QPointF(
                0.5 * (ring_pts[i].x() + nxt.x()),
                0.5 * (ring_pts[i].y() + nxt.y()),
            )
            wire_path.quadTo(ring_pts[i], mid)
        wire_path.closeSubpath()

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BG_SURFACE))
        painter.drawPath(wire_path)

        if self._svg_renderer is not None:
            painter.save()
            painter.setClipPath(wire_path)
            self._svg_renderer.render(painter, QRectF(cx - 19.0, cy - 19.0, 38.0, 38.0))
            painter.restore()
        elif self._pixmap is not None:
            ir = self.ICON_RADIUS
            clip = QPainterPath()
            clip.addEllipse(QRectF(cx - ir, cy - ir, ir * 2.0, ir * 2.0))
            painter.save()
            painter.setClipPath(clip)
            painter.drawPixmap(QRectF(cx - ir, cy - ir, ir * 2.0, ir * 2.0).toRect(), self._pixmap)
            painter.restore()

        border_col = _lerp_color(QColor(BORDER_MAIN), QColor(TEXT_PRIMARY), self._energy)
        border_w = 1.0 + 0.55 * self._energy
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border_col, border_w))
        painter.drawPath(wire_path)

        self._paint_embedded_tooltip(painter)


class _ScrollingTickerWidget(QWidget):
    """Right-anchored live transcript ticker with smooth 60 fps glide and left-edge fade."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._text = "Listening..."
        self._is_placeholder = True
        self._font = _clean_font(10.0, QFont.Weight.Medium)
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
        text_color = QColor(TEXT_MUTED) if self._is_placeholder else QColor(TEXT_PRIMARY)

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


CLOSE_ANIMATION_STYLE = "swirl"


class _StreamTransitionOverlay(QWidget):
    """Frameless layered canvas rendering Slide-Out Reveal and Black-Hole Swirl Close transitions."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._mode = ""
        self._pixmap: QPixmap | None = None
        self._pad = 14
        self._start_top_left = QPoint(0, 0)
        self._orb_center_fn: Callable[[], tuple[int, int]] = lambda: (0, 0)
        self._on_finished: Callable[[], None] | None = None
        self._progress = 0.0

        self._anim = QVariantAnimation(self)
        self._anim.valueChanged.connect(self._on_step)
        self._anim.finished.connect(self._on_anim_finished)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _apply_win32_no_activate(self, focusable=False)

    def cancel(self) -> None:
        self._anim.stop()
        self._mode = ""
        self._pixmap = None
        self._on_finished = None
        self.hide()

    def _on_step(self, val) -> None:
        self._progress = float(val)
        self.update()

    def _on_anim_finished(self) -> None:
        cb = self._on_finished
        self._mode = ""
        self._pixmap = None
        self._on_finished = None
        self.hide()
        if cb is not None:
            cb()

    def play_reveal(
        self,
        pixmap: QPixmap,
        *,
        pad: int,
        orb_center_fn: Callable[[], tuple[int, int]],
        orb_start: tuple[int, int],
        orb_end: tuple[int, int],
        duration_ms: int = 220,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        self.cancel()
        self._mode = "reveal"
        self._pixmap = pixmap
        self._pad = pad
        self._orb_center_fn = orb_center_fn
        self._on_finished = on_finished
        self._progress = 0.0

        lw = int(round(pixmap.deviceIndependentSize().width()))
        lh = int(round(pixmap.deviceIndependentSize().height()))
        min_x = min(orb_start[0], orb_end[0]) - lw - 40
        max_x = max(orb_start[0], orb_end[0]) + 40 + lw
        min_y = min(orb_start[1], orb_end[1]) - lh - 40
        max_y = max(orb_start[1], orb_end[1]) + lh + 40
        self.setGeometry(min_x, min_y, max(120, max_x - min_x), max(80, max_y - min_y))
        self.show()

        self._anim.setDuration(duration_ms)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def play_swirl_close(
        self,
        pixmap: QPixmap,
        *,
        pad: int,
        start_top_left: QPoint,
        orb_center_fn: Callable[[], tuple[int, int]],
        orb_end: tuple[int, int],
        duration_ms: int = 260,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        self.cancel()
        self._mode = "slide_close" if CLOSE_ANIMATION_STYLE == "slide" else "swirl"
        self._pixmap = pixmap
        self._pad = pad
        self._start_top_left = start_top_left
        self._orb_center_fn = orb_center_fn
        self._on_finished = on_finished
        self._progress = 0.0

        lw = int(round(pixmap.deviceIndependentSize().width()))
        lh = int(round(pixmap.deviceIndependentSize().height()))
        stream_rect = QRect(start_top_left.x(), start_top_left.y(), lw, lh)
        ocx, ocy = orb_center_fn()
        max_r = int(math.hypot(lw, lh) + 80)
        orb_r1 = QRect(ocx - max_r, ocy - max_r, max_r * 2, max_r * 2)
        orb_r2 = QRect(orb_end[0] - max_r, orb_end[1] - max_r, max_r * 2, max_r * 2)
        bounds = stream_rect.united(orb_r1).united(orb_r2)
        self.setGeometry(bounds)
        self.show()

        self._anim.setDuration(duration_ms)
        self._anim.setEasingCurve(QEasingCurve.Type.Linear if self._mode == "swirl" else QEasingCurve.Type.InCubic)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def render_frame(
        self,
        painter: QPainter,
        *,
        origin_x: int,
        origin_y: int,
        mode: str,
        pixmap: QPixmap,
        t: float,
        orb_cx: int,
        orb_cy: int,
        start_top_left: QPoint,
        pad: int = 14,
    ) -> None:
        """Render a deterministic transition frame into painter (used live and for visual checks)."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        dpr = pixmap.devicePixelRatio() or 1.0
        lw = float(pixmap.width()) / dpr
        lh = float(pixmap.height()) / dpr
        vis_w = max(1.0, lw - 2.0 * pad)

        if mode == "reveal":
            loc_cx = float(orb_cx - origin_x)
            loc_cy = float(orb_cy - origin_y)
            vis_x = (loc_cx + 14.0 - vis_w) + ((vis_w + 20.0) * t)
            vis_y = loc_cy - 20.0
            painter.save()
            painter.setClipRect(QRectF(loc_cx + 6.0, vis_y - pad - 10.0, vis_w + 120.0, lh + 20.0))
            painter.setOpacity(max(0.0, min(1.0, 0.20 + 0.80 * t)))
            painter.drawPixmap(QPointF(vis_x - pad, vis_y - pad), pixmap)
            painter.restore()
            return

        if mode == "slide_close":
            loc_cx = float(orb_cx - origin_x)
            loc_cy = float(orb_cy - origin_y)
            vis_x = (loc_cx + 34.0) - (vis_w + 20.0) * t
            vis_y = loc_cy - 20.0
            painter.save()
            painter.setClipRect(QRectF(loc_cx + 6.0, vis_y - pad - 10.0, vis_w + 120.0, lh + 20.0))
            painter.setOpacity(max(0.0, min(1.0, 1.0 - t * 0.9)))
            painter.drawPixmap(QPointF(vis_x - pad, vis_y - pad), pixmap)
            painter.restore()
            return

        # Black-hole swirl suck-in: continuous 48-slice ribbon curving along spiral tangent into orb center
        slices = 48
        sw_log = lw / float(slices)
        sw_phys = float(pixmap.width()) / float(slices)
        loc_cx = float(orb_cx - origin_x)
        loc_cy = float(orb_cy - origin_y)
        start_x = float(start_top_left.x() - origin_x)
        start_y = float(start_top_left.y() - origin_y)

        pts: list[tuple[float, float, float, float]] = []
        for i in range(slices):
            u = i / float(max(1, slices - 1))
            p_i = max(0.0, min(1.0, (t * 1.42) - (u * 0.42)))
            sp = p_i * p_i * (3.0 - 2.0 * p_i)
            sx0 = start_x + (i + 0.5) * sw_log
            sy0 = start_y + (lh * 0.5)
            dx0 = sx0 - loc_cx
            dy0 = sy0 - loc_cy
            r0 = math.hypot(dx0, dy0)
            theta0 = math.atan2(dy0, dx0)

            r = r0 * max(0.0, (1.0 - sp) ** 1.45)
            theta = theta0 + (sp ** 1.15) * (0.85 * math.pi)
            pts.append((loc_cx + r * math.cos(theta), loc_cy + r * math.sin(theta), p_i, sp))

        for i in range(slices):
            cx_s, cy_s, p_i, sp = pts[i]
            if p_i >= 0.992:
                continue

            i_prev = max(0, i - 1)
            i_next = min(slices - 1, i + 1)
            tdx = pts[i_next][0] - pts[i_prev][0]
            tdy = pts[i_next][1] - pts[i_prev][1]
            tangent_deg = math.degrees(math.atan2(tdy, tdx)) if (abs(tdx) + abs(tdy)) > 0.25 else (p_i * 150.0)

            seg_next = min(slices - 1, i + 1) if i < slices - 1 else i - 1
            seg_len = math.hypot(pts[seg_next][0] - cx_s, pts[seg_next][1] - cy_s)
            dst_w = max(sw_log * 1.45, seg_len * 1.60)
            sy_scale = max(0.04, (1.0 - sp) ** 0.72)
            alpha = max(0.0, 1.0 - (p_i ** 2.6))

            src_rect = QRectF(i * sw_phys, 0.0, sw_phys, float(pixmap.height()))
            dst_rect = QRectF(-dst_w * 0.5, -lh * 0.5, dst_w, lh)

            painter.save()
            painter.setOpacity(alpha)
            painter.translate(cx_s, cy_s)
            painter.rotate(tangent_deg)
            painter.scale(1.0, sy_scale)
            painter.drawPixmap(dst_rect, pixmap, src_rect)
            painter.restore()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        if self._pixmap is None or not self._mode:
            return
        painter = QPainter(self)
        orb_cx, orb_cy = self._orb_center_fn()
        self.render_frame(
            painter,
            origin_x=self.x(),
            origin_y=self.y(),
            mode=self._mode,
            pixmap=self._pixmap,
            t=self._progress,
            orb_cx=orb_cx,
            orb_cy=orb_cy,
            start_top_left=self._start_top_left,
            pad=self._pad,
        )


class _StreamWindow(QWidget):
    """Detached right-side monochrome transcript capsule with deterministic expand/retract sizing."""

    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    copy_raw_requested = Signal(str)
    dismiss_requested = Signal()
    drawer_toggled = Signal(bool)

    PAD = 14
    COMPACT_W = 310
    COMPACT_H = 40
    EXPANDED_W = 370
    EXPANDED_H = 224
    CONFIRM_W = 460
    CONFIRM_H = 318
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
        self._follow_raw_bottom = True
        self._updating_raw_scroll = False
        self._last_raw_text = ""
        self._avail_geo = QRect(0, 0, 1920, 1040)
        self._all_screens: list[QRect] = [QRect(0, 0, 1920, 1040)]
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
            f"""
            QPlainTextEdit {{
                background: transparent;
                color: {TEXT_PRIMARY};
                border: none;
                padding: 0px;
                selection-background-color: {TEXT_PRIMARY};
                selection-color: {BG_SURFACE};
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 6px;
                margin: 2px 0px;
            }}
            QScrollBar::handle:vertical {{
                background: rgba(213, 213, 213, 48);
                border-radius: 3px;
                min-height: 20px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: transparent;
                height: 0px;
            }}
            """
        )

        p = self.PAD
        root = QVBoxLayout(self)
        root.setContentsMargins(p + 14, p + 7, p + 14, p + 7)
        root.setSpacing(0)

        # Compact single-line stream view
        self._compact_panel = QWidget(self)
        self._compact_panel.setCursor(Qt.CursorShape.PointingHandCursor)
        compact_row = QHBoxLayout(self._compact_panel)
        compact_row.setContentsMargins(0, 0, 0, 0)
        compact_row.setSpacing(0)

        self._ticker = _ScrollingTickerWidget(self._compact_panel)
        self._ticker.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ticker.clicked.connect(self.expand_drawer)
        compact_row.addWidget(self._ticker, 1)

        root.addWidget(self._compact_panel)

        # Expanded full raw transcript view
        self._expanded_panel = QWidget(self)
        exp_layout = QVBoxLayout(self._expanded_panel)
        exp_layout.setContentsMargins(0, 4, 0, 2)
        exp_layout.setSpacing(8)

        self._raw_drawer = QPlainTextEdit(self._expanded_panel)
        self._raw_drawer.setFrameShape(QPlainTextEdit.Shape.NoFrame)
        self._raw_drawer.setReadOnly(True)
        self._raw_drawer.setFont(_clean_font(10.0))
        self._raw_drawer.setPlaceholderText("Live raw speech...")
        self._raw_drawer.verticalScrollBar().valueChanged.connect(self._on_raw_scroll_changed)
        exp_layout.addWidget(self._raw_drawer, 1)

        exp_layout.addWidget(_HairlineDivider(self._expanded_panel))

        exp_foot = QHBoxLayout()
        exp_foot.setContentsMargins(0, 0, 0, 0)
        exp_foot.setSpacing(8)

        self._drawer_title = QLabel("Raw · 00:00", self._expanded_panel)
        self._drawer_title.setFont(_clean_font(9.0, QFont.Weight.DemiBold))
        self._drawer_title.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        exp_foot.addWidget(self._drawer_title)
        exp_foot.addStretch(1)

        self._copy_raw_btn = _VectorPillButton(
            "Copy", primary=False, height=24, font_pt=8.5, parent=self._expanded_panel
        )
        self._copy_raw_btn.clicked.connect(self._on_copy_raw_clicked)
        exp_foot.addWidget(self._copy_raw_btn)

        self._retract_btn = _VectorCircleButton(
            "collapse", "Collapse transcript", parent=self._expanded_panel, size=24
        )
        self._retract_btn.clicked.connect(self.retract_drawer)
        exp_foot.addWidget(self._retract_btn)
        exp_layout.addLayout(exp_foot)

        self._expanded_panel.setVisible(False)
        root.addWidget(self._expanded_panel)

        # Confirm delivery view
        self._confirm_panel = QWidget(self)
        conf_layout = QVBoxLayout(self._confirm_panel)
        conf_layout.setContentsMargins(0, 4, 0, 4)
        conf_layout.setSpacing(8)

        self._confirm_title = QLabel("Choose paste target", self._confirm_panel)
        self._confirm_title.setFont(_clean_font(10.0, QFont.Weight.Bold))
        self._confirm_title.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        conf_layout.addWidget(self._confirm_title)

        self._confirm_sub = QLabel("", self._confirm_panel)
        self._confirm_sub.setWordWrap(True)
        self._confirm_sub.setFont(_clean_font(9.0))
        self._confirm_sub.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        conf_layout.addWidget(self._confirm_sub)

        confirm_well = _InsetWell(self._confirm_panel)
        well_layout = QVBoxLayout(confirm_well)
        well_layout.setContentsMargins(10, 8, 10, 8)
        well_layout.setSpacing(0)

        self._confirm_preview = QPlainTextEdit(confirm_well)
        self._confirm_preview.setFrameShape(QPlainTextEdit.Shape.NoFrame)
        self._confirm_preview.setReadOnly(True)
        self._confirm_preview.setMinimumHeight(76)
        self._confirm_preview.setFont(_clean_font(9.5))
        well_layout.addWidget(self._confirm_preview, 1)
        conf_layout.addWidget(confirm_well, 1)

        targets_col = QVBoxLayout()
        targets_col.setContentsMargins(0, 2, 0, 2)
        targets_col.setSpacing(6)
        conf_layout.addLayout(targets_col)

        self._paste_orig_btn = _VectorTargetButton(
            "ORIGINAL INPUT", "", primary=True, parent=self._confirm_panel
        )
        self._paste_orig_btn.clicked.connect(self.paste_original_requested.emit)
        targets_col.addWidget(self._paste_orig_btn)

        self._paste_curr_btn = _VectorTargetButton(
            "CURRENT FOCUS", "", primary=False, parent=self._confirm_panel
        )
        self._paste_curr_btn.clicked.connect(self.paste_current_requested.emit)
        targets_col.addWidget(self._paste_curr_btn)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(6)
        conf_layout.addLayout(btn_row)

        self._copy_btn = _VectorPillButton(
            "Copy", primary=False, height=28, font_pt=9.0, parent=self._confirm_panel
        )
        self._copy_btn.clicked.connect(self.copy_requested.emit)
        btn_row.addWidget(self._copy_btn)
        btn_row.addStretch(1)

        self._dismiss_btn = _VectorPillButton(
            "Cancel", primary=False, height=28, font_pt=9.0, parent=self._confirm_panel
        )
        self._dismiss_btn.clicked.connect(self.dismiss_requested.emit)
        btn_row.addWidget(self._dismiss_btn)

        self._confirm_panel.setVisible(False)
        root.addWidget(self._confirm_panel)

    def _on_copy_raw_clicked(self) -> None:
        self.copy_raw_requested.emit(self._raw_drawer.toPlainText())
        self._copy_raw_btn.flash_label("Copied ✓", duration_ms=1100)

    def mouseReleaseEvent(self, event) -> None:
        if (
            self._state == "listening"
            and not self._expanded
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self.expand_drawer()
            event.accept()
            return
        super().mouseReleaseEvent(event)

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

    def visible_content_size(self) -> tuple[int, int]:
        return (self.width() - 2 * self.PAD, self.height() - 2 * self.PAD)

    def _set_exact_content_size(self, w: int, h: int) -> None:
        self.setFixedSize(int(w) + 2 * self.PAD, int(h) + 2 * self.PAD)

    def _position_beside_orb(self) -> None:
        orb_cx, orb_cy = self._orb_center
        vis_w, vis_h = self.visible_content_size()

        if self._state in ("confirm", "flash"):
            vis_x = orb_cx - vis_w // 2
            vis_y = orb_cy - (20 if self._state == "confirm" else vis_h // 2)
            geo = _nearest_screen_rect(orb_cx, orb_cy, self._all_screens) if self._all_screens else self._avail_geo
            max_x = max(geo.x() + 10, geo.x() + geo.width() - vis_w - 10)
            max_y = max(geo.y() + 10, geo.y() + geo.height() - vis_h - 10)
            vis_x = max(geo.x() + 10, min(vis_x, max_x))
            vis_y = max(geo.y() + 10, min(vis_y, max_y))
            self.move(vis_x - self.PAD, vis_y - self.PAD)
            return

        vis_x = orb_cx + 34
        vis_y = orb_cy - (self.COMPACT_H // 2)
        if not self._all_screens:
            geo = self._avail_geo
            max_x = max(geo.x() + 10, geo.x() + geo.width() - vis_w - 10)
            max_y = max(geo.y() + 10, geo.y() + geo.height() - vis_h - 10)
            vis_x = max(geo.x() + 10, min(vis_x, max_x))
            vis_y = max(geo.y() + 10, min(vis_y, max_y))
        self.move(vis_x - self.PAD, vis_y - self.PAD)

    def update_anchor(
        self,
        orb_cx: int,
        orb_cy: int,
        avail_geo: QRect | None = None,
        all_screens: list[QRect] | None = None,
    ) -> None:
        self._orb_center = (orb_cx, orb_cy)
        if avail_geo is not None:
            self._avail_geo = avail_geo
        if all_screens is not None:
            self._all_screens = list(all_screens)
        elif avail_geo is not None:
            self._all_screens = [avail_geo]
        self._position_beside_orb()

    def show_immediate(self) -> None:
        self._hiding_after_fade = False
        self._fade_anim.stop()
        self.setWindowOpacity(1.0)
        self.show()

    def collapse_silent(self) -> None:
        """Reset expanded drawer state cleanly without playing a resize animation."""
        self._size_anim.stop()
        self._expanded = False
        self._follow_raw_bottom = True
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._position_beside_orb()

    def prepare_compact_snapshot(self, orb_cx: int, orb_cy: int) -> QPixmap:
        """Lay out compact live capsule off-screen cleanly and return a high-DPI snapshot."""
        self._size_anim.stop()
        self._expanded = False
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._orb_center = (orb_cx, orb_cy)
        self._position_beside_orb()
        if self.layout() is not None:
            self.layout().activate()
        return self.grab()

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

    def _on_raw_scroll_changed(self, value: int) -> None:
        if (
            self._updating_raw_scroll
            or not self._expanded
            or self._size_anim.state() == QVariantAnimation.State.Running
        ):
            return
        sb = self._raw_drawer.verticalScrollBar()
        self._follow_raw_bottom = value >= max(0, sb.maximum() - 4)

    def _snap_raw_to_bottom(self) -> None:
        self._updating_raw_scroll = True
        try:
            sb = self._raw_drawer.verticalScrollBar()
            sb.setValue(sb.maximum())
        finally:
            self._updating_raw_scroll = False

    def _on_size_anim_finished(self) -> None:
        self._set_exact_content_size(self._anim_to[0], self._anim_to[1])
        self._position_beside_orb()
        if self._state == "listening":
            self._compact_panel.setVisible(not self._expanded)
            self._expanded_panel.setVisible(self._expanded)
            if self._expanded and self._follow_raw_bottom:
                self._snap_raw_to_bottom()

    def expand_drawer(self) -> None:
        if self._state != "listening" or self._expanded:
            return
        self._follow_raw_bottom = True
        self._expanded = True
        self._compact_panel.setVisible(False)
        self._expanded_panel.setVisible(True)
        self._snap_raw_to_bottom()
        QTimer.singleShot(0, self._snap_raw_to_bottom)
        self.drawer_toggled.emit(True)
        self._size_anim.stop()
        self._anim_from = self.visible_content_size()
        self._anim_to = (self.EXPANDED_W, self.EXPANDED_H)
        self._size_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._size_anim.setStartValue(0.0)
        self._size_anim.setEndValue(1.0)
        self._size_anim.start()

    def retract_drawer(self) -> None:
        if self._state != "listening" or not self._expanded:
            return
        self._expanded = False
        self._follow_raw_bottom = True
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self.drawer_toggled.emit(False)
        self._size_anim.stop()
        self._anim_from = self.visible_content_size()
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

    def show_listening(
        self,
        orb_cx: int,
        orb_cy: int,
        avail_geo: QRect,
        *,
        all_screens: list[QRect] | None = None,
        show_window: bool = True,
    ) -> None:
        self._flash_timer.stop()
        self._size_anim.stop()
        self._set_focusable(False)
        self._state = "listening"
        self._expanded = False
        self._follow_raw_bottom = True
        self._last_raw_text = ""
        self._avail_geo = avail_geo
        self._all_screens = list(all_screens) if all_screens else [avail_geo]
        self._orb_center = (orb_cx, orb_cy)

        self._ticker.reset("Listening...")
        self._raw_drawer.clear()
        self._drawer_title.setText("Raw · 00:00")
        self._copy_raw_btn.setText("Copy")
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)

        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._position_beside_orb()
        if show_window:
            self._fade_in()
        else:
            self.hide()

    def update_elapsed(self, elapsed_s: float) -> None:
        mins = int(elapsed_s) // 60
        secs = int(elapsed_s) % 60
        self._drawer_title.setText(f"Raw · {mins:02d}:{secs:02d}")

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        if self._state != "listening":
            return
        text = full_raw or ticker_tail
        if text:
            self._ticker.set_text(text, placeholder=False)
        if full_raw == self._last_raw_text:
            return

        sb = self._raw_drawer.verticalScrollBar()
        prev_val = sb.value()

        cursor = self._raw_drawer.textCursor()
        has_sel = cursor.hasSelection()
        sel_anchor = cursor.anchor()
        sel_pos = cursor.position()

        self._updating_raw_scroll = True
        try:
            self._last_raw_text = full_raw
            self._raw_drawer.setPlainText(full_raw)

            if has_sel:
                new_len = len(full_raw)
                c = self._raw_drawer.textCursor()
                c.setPosition(min(sel_anchor, new_len))
                c.setPosition(min(sel_pos, new_len), QTextCursor.MoveMode.KeepAnchor)
                self._raw_drawer.setTextCursor(c)

            if self._follow_raw_bottom:
                sb.setValue(sb.maximum())
            else:
                sb.setValue(min(prev_val, sb.maximum()))
        finally:
            self._updating_raw_scroll = False

    def show_processing(self, label: str) -> None:
        self._size_anim.stop()
        self._set_focusable(False)
        self._state = "processing"
        self._expanded = False
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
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
            self._confirm_title.setText("Choose where to paste")
            self._confirm_sub.setVisible(False)
            self._paste_orig_btn.set_target("ORIGINAL INPUT", original_label)
            self._paste_orig_btn.setVisible(True)
            self._paste_curr_btn.set_target("CURRENT FOCUS", current_label)
            self._paste_curr_btn.setVisible(True)
        elif can_paste_current and not can_paste_original:
            self._confirm_title.setText("Original input closed")
            self._confirm_sub.setText(f'"{original_label}" is no longer open.')
            self._confirm_sub.setVisible(True)
            self._paste_orig_btn.setVisible(False)
            self._paste_curr_btn.set_target("PASTE INTO CURRENT FOCUS", current_label)
            self._paste_curr_btn.setVisible(True)
        else:
            self._confirm_title.setText("Ready to copy")
            self._confirm_sub.setText("No editable text input focused. Copy or highlight text to press Ctrl+C.")
            self._confirm_sub.setVisible(True)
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
            expand = 7.5 * frac
            dy = 2.5 * frac
            alpha = int(15.0 * ((1.0 - frac * 0.85) ** 2))
            srect = rect.adjusted(-expand, -expand + dy, expand, expand + dy)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(srect, radius + expand * 0.5, radius + expand * 0.5)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BG_SURFACE))
        painter.drawRoundedRect(rect, radius, radius)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(BORDER_MAIN), 1.0))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), max(1.0, radius - 0.5), max(1.0, radius - 0.5))


class FloatingOverlay(QObject):
    """Coordinates the 40px live-waveform potato orb and right-side expandable stream."""

    stop_requested = Signal()
    cancel_requested = Signal()
    toggle_live_requested = Signal(bool)
    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    copy_raw_requested = Signal(str)
    dismiss_requested = Signal()

    def __init__(self, icon_path: Path | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._orb = _OrbWindow(icon_path=icon_path)
        self._stream = _StreamWindow()
        self._transition = _StreamTransitionOverlay()

        self._all_screens: list[QRect] = [QRect(0, 0, 1920, 1040)]
        self._avail_geo = QRect(0, 0, 1920, 1040)
        self._dead_center = (960, 44)
        self._user_anchor = (960, 44)
        self._user_dragged = False
        self._live_visible = True

        self._glide_from = (960, 44)
        self._glide_to = (960, 44)
        self._orb_glide_anim = QVariantAnimation(self)
        self._orb_glide_anim.valueChanged.connect(self._on_orb_glide_step)

        self._orb.set_drag_bounds(
            self._all_screens,
            stream_size_provider=self._active_stream_size,
        )

        self._orb.stop_requested.connect(self.stop_requested.emit)
        self._orb.cancel_requested.connect(self.cancel_requested.emit)
        self._orb.toggle_live_requested.connect(self._on_orb_toggle_live_clicked)
        self._orb.orb_moved.connect(self._on_orb_dragged)

        self._stream.drawer_toggled.connect(self._on_stream_drawer_toggled)
        self._stream.paste_original_requested.connect(self.paste_original_requested.emit)
        self._stream.paste_current_requested.connect(self.paste_current_requested.emit)
        self._stream.copy_requested.connect(self.copy_requested.emit)
        self._stream.copy_raw_requested.connect(self.copy_raw_requested.emit)
        self._stream.dismiss_requested.connect(self.dismiss_requested.emit)

    def window_handles(self) -> set[int]:
        handles: set[int] = set()
        for w in (self._orb, self._stream, self._transition):
            try:
                handles.add(int(w.winId()))
            except Exception:
                pass
        return handles

    def _active_stream_size(self) -> tuple[int, int]:
        if not self._live_visible:
            return (0, 0)
        if self._stream._expanded:
            return (self._stream.EXPANDED_W, self._stream.EXPANDED_H)
        return self._stream.visible_content_size()

    def _compute_target_orb_center(self, *, live_visible: bool, expanded: bool) -> tuple[int, int]:
        if not live_visible:
            sw, sh = 0, 0
        elif expanded:
            sw, sh = self._stream.EXPANDED_W, self._stream.EXPANDED_H
        else:
            sw, sh = self._stream.COMPACT_W, self._stream.COMPACT_H

        if self._user_dragged:
            ax, ay = self._user_anchor
        elif not live_visible:
            ax, ay = self._dead_center
        else:
            offset_x = (14 + self._stream.COMPACT_W) // 2
            ax, ay = (self._dead_center[0] - offset_x, self._dead_center[1])

        return clamp_orb_to_screens(
            ax,
            ay,
            self._all_screens,
            stream_w=sw,
            stream_h=sh,
            compact_h=self._stream.COMPACT_H,
        )

    def _glide_orb_to(self, target_cx: int, target_cy: int, *, duration_ms: int = 220, easing: QEasingCurve.Type = QEasingCurve.Type.OutCubic) -> None:
        cur_cx, cur_cy = self._orb.orb_global_center()
        self._orb_glide_anim.stop()
        if (cur_cx, cur_cy) == (target_cx, target_cy) or duration_ms <= 0:
            self._orb.center_on(target_cx, target_cy)
            self._stream.update_anchor(target_cx, target_cy)
            return
        self._glide_from = (cur_cx, cur_cy)
        self._glide_to = (target_cx, target_cy)
        self._orb_glide_anim.setDuration(duration_ms)
        self._orb_glide_anim.setEasingCurve(easing)
        self._orb_glide_anim.setStartValue(0.0)
        self._orb_glide_anim.setEndValue(1.0)
        self._orb_glide_anim.start()

    def _on_orb_glide_step(self, val) -> None:
        t = float(val)
        cx = int(round(self._glide_from[0] + (self._glide_to[0] - self._glide_from[0]) * t))
        cy = int(round(self._glide_from[1] + (self._glide_to[1] - self._glide_from[1]) * t))
        self._orb.center_on(cx, cy)
        self._stream.update_anchor(cx, cy)

    def _on_orb_dragged(self, cx: int, cy: int) -> None:
        self._orb_glide_anim.stop()
        self._user_dragged = True
        self._user_anchor = (cx, cy)
        self._stream.update_anchor(cx, cy)

    def _on_stream_drawer_toggled(self, expanded: bool) -> None:
        if not self._live_visible:
            return
        tgt_cx, tgt_cy = self._compute_target_orb_center(live_visible=True, expanded=expanded)
        self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=190, easing=QEasingCurve.Type.OutCubic)

    def _on_orb_toggle_live_clicked(self) -> None:
        self.set_live_visible(not self._live_visible, animate=True)

    def set_live_visible(self, visible: bool, *, animate: bool = True) -> None:
        want = bool(visible)
        if want == self._live_visible:
            return
        self._live_visible = want
        self._orb.set_live_visible(want)
        self._transition.cancel()
        self.toggle_live_requested.emit(want)

        if want:
            start_orb = self._orb.orb_global_center()
            tgt_cx, tgt_cy = self._compute_target_orb_center(live_visible=True, expanded=False)
            if not animate:
                self._orb_glide_anim.stop()
                self._orb.center_on(tgt_cx, tgt_cy)
                self._stream.update_anchor(tgt_cx, tgt_cy)
                self._stream.show_immediate()
                self._orb.raise_()
                return

            pixmap = self._stream.prepare_compact_snapshot(tgt_cx, tgt_cy)
            self._stream.hide()
            self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=220, easing=QEasingCurve.Type.OutCubic)
            self._transition.play_reveal(
                pixmap,
                pad=self._stream.PAD,
                orb_center_fn=self._orb.orb_global_center,
                orb_start=start_orb,
                orb_end=(tgt_cx, tgt_cy),
                duration_ms=220,
                on_finished=lambda: (
                    self._stream.show_immediate() if self._live_visible and self._stream._state == "listening" else None,
                    self._orb.raise_() if self._orb.isVisible() else None,
                ),
            )
            self._orb.raise_()
        else:
            tgt_cx, tgt_cy = self._compute_target_orb_center(live_visible=False, expanded=False)
            if not animate or not self._stream.isVisible():
                self._stream.collapse_silent()
                self._stream.hide()
                self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=200 if animate else 0, easing=QEasingCurve.Type.InOutCubic)
                return

            start_tl = self._stream.pos()
            pixmap = self._stream.grab()
            self._stream.collapse_silent()
            self._stream.hide()
            self._orb.trigger_swirl_spin_boost()
            self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=260, easing=QEasingCurve.Type.InOutCubic)
            self._transition.play_swirl_close(
                pixmap,
                pad=self._stream.PAD,
                start_top_left=start_tl,
                orb_center_fn=self._orb.orb_global_center,
                orb_end=(tgt_cx, tgt_cy),
                duration_ms=260,
            )
            self._orb.raise_()

    def show_listening(
        self,
        monitor_rect: tuple[int, int, int, int] | None = None,
        *,
        live_visible: bool = True,
    ) -> None:
        self._transition.cancel()
        self._orb_glide_anim.stop()

        avail_geo = resolve_monitor_available_geometry(monitor_rect)
        all_screens = resolve_all_screen_available_geometries()
        if avail_geo not in all_screens:
            all_screens.append(avail_geo)

        self._avail_geo = avail_geo
        self._all_screens = all_screens
        self._dead_center = compute_orb_center_for_rect(
            avail_geo.x(), avail_geo.y(), avail_geo.width(), avail_geo.height()
        )
        self._user_anchor = self._dead_center
        self._user_dragged = False
        self._live_visible = bool(live_visible)

        orb_cx, orb_cy = self._compute_target_orb_center(
            live_visible=self._live_visible, expanded=False
        )
        self._orb.set_live_visible(self._live_visible)
        self._orb.set_drag_bounds(all_screens, stream_size_provider=self._active_stream_size)
        self._orb.center_on(orb_cx, orb_cy)
        self._orb.start_active()
        self._stream.show_listening(
            orb_cx,
            orb_cy,
            avail_geo,
            all_screens=all_screens,
            show_window=self._live_visible,
        )
        self._orb.raise_()

    def update_live_audio(self, rms: float, elapsed_s: float) -> None:
        self._orb.set_rms(rms)
        self._stream.update_elapsed(elapsed_s)

    def update_live_spectrum(self, bands: list[float]) -> None:
        self._orb.set_spectrum(bands)

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        self._stream.update_live_transcript(full_raw, ticker_tail)

    def show_processing(self, label: str = "Cleaning...") -> None:
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.set_rms(0.0)
        self._orb.set_spectrum([0.0] * 32)
        if not self._live_visible:
            self._stream._state = "processing"
            self._stream.hide()
            return
        tgt_cx, tgt_cy = self._compute_target_orb_center(live_visible=True, expanded=False)
        self._orb.center_on(tgt_cx, tgt_cy)
        self._stream.update_anchor(tgt_cx, tgt_cy, self._avail_geo, self._all_screens)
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
        self._transition.cancel()
        self._orb_glide_anim.stop()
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
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.stop_active()
        if not self._stream.isVisible() and monitor_rect is not None:
            avail_geo = resolve_monitor_available_geometry(monitor_rect)
            all_screens = resolve_all_screen_available_geometries()
            orb_cx, orb_cy = compute_orb_center_for_rect(
                avail_geo.x(), avail_geo.y(), avail_geo.width(), avail_geo.height()
            )
            self._stream.update_anchor(orb_cx, orb_cy, avail_geo, all_screens)
        self._stream.show_status_flash(message, duration_ms=duration_ms)

    def hide(self) -> None:
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.stop_active()
        self._stream.hide()

    def close(self) -> None:
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.close()
        self._transition.close()
        self._stream.close()
