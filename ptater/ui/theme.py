"""Shared monochrome design system, QSS primitives, and vector widgets for P-Tater."""

from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# Unified neutral monochrome palette
BG_SURFACE = "#0A0A0A"
BG_ELEVATED = "#141414"
BG_HOVER = "#1E1E1E"
BG_PRESSED = "#282828"
BORDER_MAIN = "#262626"
BORDER_HOVER = "#3D3D3D"
DIVIDER_COLOR = "#1F1F1F"
TEXT_PRIMARY = "#D5D5D5"
TEXT_MUTED = "#7A7A7A"
CARD_BG = "#111111"
CARD_BORDER = "#222222"
ROW_DIVIDER = "#1C1C1C"

SCROLLBAR_QSS = """
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 4px 0px;
}
QScrollBar::handle:vertical {
    background: rgba(213, 213, 213, 45);
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
    height: 0px;
}
"""


def clean_font(pt: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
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


_clean_font = clean_font


def paint_drop_shadow(
    painter: QPainter,
    rect: QRectF,
    radius: float,
    *,
    is_circle: bool = False,
) -> None:
    """Paint a soft 7-step monochrome drop shadow around a circle or rounded rect."""
    steps = 7
    painter.setPen(Qt.PenStyle.NoPen)
    for k in range(steps, 0, -1):
        frac = k / float(steps)
        expand = 7.5 * frac
        dy = 2.5 * frac
        alpha = int(15.0 * ((1.0 - frac * 0.85) ** 2))
        srect = rect.adjusted(-expand, -expand + dy, expand, expand + dy)
        painter.setBrush(QColor(0, 0, 0, alpha))
        if is_circle:
            painter.drawEllipse(srect)
        else:
            painter.drawRoundedRect(srect, radius + expand * 0.5, radius + expand * 0.5)


class _InteractiveWidget(QWidget):
    """Shared hover, press, and click state handling for custom-painted controls."""

    clicked = Signal()
    hover_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None, *, clear_hover_on_press: bool = False) -> None:
        super().__init__(parent)
        self._hovered = False
        self._pressed = False
        self._clear_hover_on_press = clear_hover_on_press
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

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
        if not self.isEnabled():
            event.ignore()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            if self._clear_hover_on_press:
                self.hover_changed.emit(False)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self.update()
        if not self.isEnabled():
            event.ignore()
            return
        if (
            was_pressed
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _VectorCircleButton(_InteractiveWidget):
    """Pure QPainter circular button emitting clean hover signals for embedded UI tooltips."""

    def __init__(self, kind: str, tooltip: str, parent: QWidget, size: int = 24) -> None:
        super().__init__(parent, clear_hover_on_press=True)
        self._kind = kind
        self.tooltip_text = tooltip
        self._live_visible = True
        self._opacity = 1.0 if kind == "collapse" else 0.0
        self.setFixedSize(size, size)

    def set_active_state(self, visible: bool) -> None:
        self._live_visible = bool(visible)
        self.tooltip_text = "Hide Live Text" if self._live_visible else "Show Live Text"
        self.update()

    def set_progress(self, progress: float) -> None:
        self._opacity = max(0.0, min(1.0, float(progress)))
        self.setVisible(self._opacity > 0.03)
        self.update()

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


class _VectorPillButton(_InteractiveWidget):
    """Crisp custom-painted monochrome pill button with grayscale-antialiased text."""

    def __init__(
        self,
        text: str,
        *,
        primary: bool = False,
        accent: bool = False,
        subtle_danger: bool = False,
        height: int = 24,
        font_pt: float = 9.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._text = text
        self._primary = primary
        self._accent = accent
        self._subtle_danger = subtle_danger
        self._height = height
        self._font = clean_font(font_pt, QFont.Weight.DemiBold)
        self._base_text = text

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._restore_label)

        self.setFixedHeight(height)
        self._update_width()

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(bool(enabled))
        if not enabled:
            self._hovered = False
            self._pressed = False
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_accent(self, accent: bool) -> None:
        val = bool(accent)
        if val != self._accent:
            self._accent = val
            self.update()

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

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        if not self.isEnabled():
            painter.setOpacity(0.4)

        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        radius = rect.height() / 2.0

        if self._accent:
            bg = QColor("#23A4DE") if self._pressed else (QColor("#5CCCF9") if self._hovered else QColor("#38BDF8"))
            fg = QColor(BG_SURFACE)
            painter.setPen(Qt.PenStyle.NoPen)
        elif self._primary:
            bg = QColor("#BDBDBD") if self._pressed else (QColor("#EAEAEA") if self._hovered else QColor(TEXT_PRIMARY))
            fg = QColor(BG_SURFACE)
            painter.setPen(Qt.PenStyle.NoPen)
        elif self._subtle_danger:
            if self._pressed and self.isEnabled():
                bg = QColor("#32191C")
                border = QColor("#7A343C")
                fg = QColor("#F59CA3")
            elif self._hovered and self.isEnabled():
                bg = QColor("#231416")
                border = QColor("#5A2A30")
                fg = QColor("#F08A92")
            else:
                bg = QColor(CARD_BG)
                border = QColor(BORDER_MAIN)
                fg = QColor("#8A8A8A")
            painter.setPen(QPen(border, 1.0))
        else:
            if self._pressed and self.isEnabled():
                bg = QColor(BG_PRESSED)
                border = QColor(BORDER_HOVER)
            elif self._hovered and self.isEnabled():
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


class _VectorTargetButton(_InteractiveWidget):
    """Full-width monochrome target selector card wrapping window/input names cleanly."""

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
        self._badge_font = clean_font(7.5, QFont.Weight.Bold)
        self._label_font = clean_font(9.0, QFont.Weight.DemiBold)
        self.setFixedHeight(54)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_target(self, badge: str, label: str) -> None:
        self._badge = badge.upper()
        self.target_label = label
        self.update()

    def setText(self, text: str) -> None:
        self.target_label = text
        self.update()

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


class _ToggleSwitch(QWidget):
    """Custom-painted monochrome pill toggle switch."""

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checked = bool(checked)
        self._hovered = False
        self.setFixedSize(40, 22)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool) -> None:
        val = bool(checked)
        if val != self._checked:
            self._checked = val
            self.toggled.emit(self._checked)
            self.update()

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(bool(enabled))
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.setChecked(not self._checked)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            p.setOpacity(0.45)
        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        radius = rect.height() / 2.0

        if self._checked:
            track_bg = QColor("#EAEAEA") if (self._hovered and self.isEnabled()) else QColor(TEXT_PRIMARY)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(track_bg)
            p.drawRoundedRect(rect, radius, radius)
            knob_x = float(self.width()) - 19.0
            knob_col = QColor(BG_SURFACE)
        else:
            track_bg = QColor(BG_HOVER) if (self._hovered and self.isEnabled()) else QColor("#181818")
            track_border = QColor(BORDER_HOVER) if (self._hovered and self.isEnabled()) else QColor("#303030")
            p.setPen(QPen(track_border, 1.0))
            p.setBrush(track_bg)
            p.drawRoundedRect(rect, radius, radius)
            knob_x = 3.0
            knob_col = QColor("#8E8E8E") if (self._hovered and self.isEnabled()) else QColor(TEXT_MUTED)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(knob_col)
        p.drawEllipse(QRectF(knob_x, 3.0, 16.0, 16.0))


class _StepperControl(QWidget):
    """Crisp custom-painted numeric stepper with minus/plus buttons and formatted readout."""

    valueChanged = Signal(float)

    def __init__(
        self,
        minimum: float,
        maximum: float,
        step: float,
        *,
        decimals: int = 0,
        suffix: str = "",
        zero_label: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step)
        self._decimals = int(decimals)
        self._suffix = suffix
        self._zero_label = zero_label
        self._value = float(minimum)
        self._enabled = True
        self._hover_zone = ""
        self._pressed_zone = ""
        self._font = clean_font(9.5, QFont.Weight.Medium)

        self.setFixedHeight(34)
        self.setMinimumWidth(196)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def value(self) -> float | int:
        return int(round(self._value)) if self._decimals == 0 else round(self._value, self._decimals)

    def setValue(self, val: float) -> None:
        clamped = max(self._min, min(self._max, float(val)))
        if self._decimals == 0:
            clamped = float(int(round(clamped)))
        else:
            clamped = round(clamped, self._decimals)
        if clamped != self._value:
            self._value = clamped
            self.valueChanged.emit(self._value)
            self.update()

    def setRange(self, minimum: float, maximum: float) -> None:
        self._min = float(minimum)
        self._max = float(maximum)
        self.setValue(self._value)

    def setEnabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        super().setEnabled(self._enabled)
        self.setCursor(Qt.CursorShape.PointingHandCursor if self._enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def _zone_at(self, x: float) -> str:
        if x <= 32.0:
            return "minus"
        if x >= float(self.width()) - 32.0:
            return "plus"
        return ""

    def mouseMoveEvent(self, event) -> None:
        zone = self._zone_at(event.position().x()) if self._enabled else ""
        if zone != self._hover_zone:
            self._hover_zone = zone
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hover_zone = ""
        self._pressed_zone = ""
        self.update()

    def mousePressEvent(self, event) -> None:
        if self._enabled and event.button() == Qt.MouseButton.LeftButton:
            zone = self._zone_at(event.position().x())
            if zone:
                self._pressed_zone = zone
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        pressed = self._pressed_zone
        self._pressed_zone = ""
        self.update()
        if self._enabled and pressed and event.button() == Qt.MouseButton.LeftButton:
            if self._zone_at(event.position().x()) == pressed:
                delta = -self._step if pressed == "minus" else self._step
                self.setValue(self._value + delta)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        if not self._enabled:
            event.ignore()
            return
        dy = event.angleDelta().y()
        if dy > 0:
            self.setValue(self._value + self._step)
        elif dy < 0:
            self.setValue(self._value - self._step)
        event.accept()

    def _formatted_text(self) -> str:
        if self._zero_label is not None and abs(self._value) < 1e-9:
            return self._zero_label
        if self._decimals == 0:
            num = str(int(round(self._value)))
        else:
            num = f"{self._value:.{self._decimals}f}"
        return f"{num}{self._suffix}"

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        bg = QColor(BG_ELEVATED if self._enabled else "#101010")
        border = QColor(BORDER_HOVER if (self._enabled and self._hover_zone) else BORDER_MAIN)

        p.setPen(QPen(border, 1.0))
        p.setBrush(bg)
        p.drawRoundedRect(rect, 8.0, 8.0)

        btn_w = 32.0
        if self._enabled:
            if self._pressed_zone == "minus":
                p.fillRect(QRectF(1.0, 1.0, btn_w - 1.0, h - 2.0), QColor(BG_PRESSED))
            elif self._hover_zone == "minus":
                p.fillRect(QRectF(1.0, 1.0, btn_w - 1.0, h - 2.0), QColor(BG_HOVER))
            if self._pressed_zone == "plus":
                p.fillRect(QRectF(w - btn_w, 1.0, btn_w - 1.0, h - 2.0), QColor(BG_PRESSED))
            elif self._hover_zone == "plus":
                p.fillRect(QRectF(w - btn_w, 1.0, btn_w - 1.0, h - 2.0), QColor(BG_HOVER))

        p.fillRect(QRectF(btn_w, 6.0, 1.0, h - 12.0), QColor(DIVIDER_COLOR))
        p.fillRect(QRectF(w - btn_w - 1.0, 6.0, 1.0, h - 12.0), QColor(DIVIDER_COLOR))

        icon_fg = QColor(TEXT_PRIMARY if self._enabled else "#4A4A4A")
        pen = QPen(icon_fg, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)

        cy = h / 2.0
        mx = btn_w / 2.0
        p.drawLine(QPointF(mx - 4.0, cy), QPointF(mx + 4.0, cy))
        px = w - btn_w / 2.0
        p.drawLine(QPointF(px - 4.0, cy), QPointF(px + 4.0, cy))
        p.drawLine(QPointF(px, cy - 4.0), QPointF(px, cy + 4.0))

        text_rect = QRectF(btn_w + 4.0, 1.0, w - 2.0 * btn_w - 8.0, h - 2.0)
        p.setFont(self._font)
        p.setPen(QColor(TEXT_PRIMARY if self._enabled else TEXT_MUTED))
        p.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self._formatted_text())


class _CleanComboBox(QComboBox):
    """QComboBox with custom vector chevron painted cleanly inside its monochrome border."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(34)
        self.setFont(clean_font(9.5))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = float(self.width()) - 15.0
        cy = float(self.height()) / 2.0
        pen = QPen(QColor(TEXT_MUTED if not self.hasFocus() else TEXT_PRIMARY), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(cx - 4.0, cy - 1.8)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 4.0, cy - 1.8)
        p.drawPath(path)


class _DisclosureChevron(QWidget):
    """Crisp vector chevron indicating collapsed or expanded card state."""

    def __init__(self, expanded: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._expanded = bool(expanded)
        self.setFixedSize(16, 16)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = float(self.width()) / 2.0
        cy = float(self.height()) / 2.0
        pen = QPen(QColor(TEXT_MUTED), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        if self._expanded:
            path.moveTo(cx - 4.0, cy - 2.0)
            path.lineTo(cx, cy + 2.2)
            path.lineTo(cx + 4.0, cy - 2.0)
        else:
            path.moveTo(cx - 2.0, cy - 4.0)
            path.lineTo(cx + 2.2, cy)
            path.lineTo(cx - 2.0, cy + 4.0)
        p.drawPath(path)


class _SectionCard(QFrame):
    """Grouped monochrome settings card with header and clean hairline-separated rows."""

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        collapsible: bool = False,
        expanded: bool = True,
        subtitle: str = "",
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self._row_count = 0
        self._collapsible = bool(collapsible)
        self._expanded = bool(expanded) if self._collapsible else True
        self._entries: dict[QWidget, tuple[QWidget, QWidget | None, QLabel, QLabel | None]] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(0)

        self._header_widget = QWidget(self)
        self._header_widget.setStyleSheet("background: transparent; border: none;")
        hl = QHBoxLayout(self._header_widget)
        hl.setContentsMargins(0, 0, 0, 6 if (self._expanded or not self._collapsible) else 0)
        hl.setSpacing(8)
        self._header_layout = hl

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        head = QLabel(title.upper(), self._header_widget)
        head.setFont(clean_font(8.0, QFont.Weight.Bold))
        head.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        head.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        title_col.addWidget(head)
        if subtitle:
            sub = QLabel(subtitle, self._header_widget)
            sub.setWordWrap(True)
            sub.setFont(clean_font(8.5))
            sub.setStyleSheet("color: #626262; background: transparent; border: none;")
            title_col.addWidget(sub)
        hl.addLayout(title_col, 1)

        self._chevron: _DisclosureChevron | None = None
        if self._collapsible:
            self._chevron = _DisclosureChevron(self._expanded, self._header_widget)
            hl.addWidget(self._chevron, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._header_widget.setCursor(Qt.CursorShape.PointingHandCursor)
            self._header_widget.mouseReleaseEvent = self._on_header_release  # type: ignore[method-assign]

        outer.addWidget(self._header_widget)

        self._rows_container = QWidget(self)
        self._rows_container.setStyleSheet("background: transparent; border: none;")
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(0)
        self._rows_container.setVisible(self._expanded)
        outer.addWidget(self._rows_container)

    def _on_header_release(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._header_widget.rect().contains(
            event.position().toPoint()
        ):
            self.set_expanded(not self._expanded)
            event.accept()
            return
        event.ignore()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        val = bool(expanded) if self._collapsible else True
        if val == self._expanded:
            return
        self._expanded = val
        self._rows_container.setVisible(self._expanded)
        if self._chevron is not None:
            self._chevron.set_expanded(self._expanded)
        self._header_layout.setContentsMargins(0, 0, 0, 6 if self._expanded else 0)
        self.updateGeometry()

    def add_row(self, title: str, control: QWidget, hint: str = "") -> None:
        line: QWidget | None = None
        if self._row_count > 0:
            line = QWidget(self._rows_container)
            line.setFixedHeight(1)
            line.setStyleSheet(f"background-color: {ROW_DIVIDER}; border: none;")
            self._rows_layout.addWidget(line)

        row = QWidget(self._rows_container)
        row.setStyleSheet("background: transparent; border: none;")
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 7, 0, 7)
        rl.setSpacing(14)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(2)
        lbl = QLabel(title, row)
        lbl.setFont(clean_font(9.5, QFont.Weight.Medium))
        lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        left.addWidget(lbl)
        sub: QLabel | None = None
        if hint:
            sub = QLabel(hint, row)
            sub.setWordWrap(True)
            sub.setFont(clean_font(8.5))
            sub.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
            left.addWidget(sub)
        rl.addLayout(left, 1)

        if not isinstance(control, (_ToggleSwitch, _VectorPillButton)):
            control.setFixedWidth(230)
        rl.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._rows_layout.addWidget(row)
        self._entries[control] = (row, line, lbl, sub)
        self._row_count += 1

    def set_row_visible(self, control: QWidget, visible: bool) -> None:
        entry = self._entries.get(control)
        if entry is None:
            return
        row, line, _lbl, _sub = entry
        control.setVisible(visible)
        row.setVisible(visible)
        if line is not None:
            line.setVisible(visible)
        self.updateGeometry()

    def set_row_enabled(self, control: QWidget, enabled: bool) -> None:
        entry = self._entries.get(control)
        if entry is None:
            return
        _row, _line, lbl, sub = entry
        control.setEnabled(bool(enabled))
        lbl.setStyleSheet(
            f"color: {TEXT_PRIMARY if enabled else TEXT_MUTED}; background: transparent; border: none;"
        )
        if sub is not None:
            sub.setStyleSheet(
                f"color: {TEXT_MUTED if enabled else '#525252'}; background: transparent; border: none;"
            )

    def set_row_text(self, control: QWidget, title: str, hint: str | None = None) -> None:
        entry = self._entries.get(control)
        if entry is None:
            return
        _row, _line, lbl, sub = entry
        lbl.setText(title)
        if hint is not None and sub is not None:
            sub.setText(hint)


class _SegmentedToggle(QWidget):
    """Compact monochrome pill segmented control."""

    changed = Signal(int)

    def __init__(
        self,
        options: list[str],
        *,
        height: int = 26,
        font_pt: float = 8.5,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._options = list(options)
        self._current = 0
        self._hovered_index = -1
        self._height = int(height)
        self._font_active = clean_font(font_pt, QFont.Weight.DemiBold)
        self._font_inactive = clean_font(font_pt, QFont.Weight.Normal)
        self._seg_widths = self._compute_widths()
        self.setFixedSize(sum(self._seg_widths) + 4, self._height)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _compute_widths(self) -> list[int]:
        fm = QFontMetrics(self._font_active)
        return [max(54, fm.horizontalAdvance(label) + 22) for label in self._options]

    def current_index(self) -> int:
        return self._current

    def set_current_index(self, index: int, *, emit: bool = True) -> None:
        if not self._options:
            return
        clamped = max(0, min(len(self._options) - 1, int(index)))
        if clamped == self._current:
            return
        self._current = clamped
        self.update()
        if emit:
            self.changed.emit(self._current)

    def _index_at(self, x: float) -> int:
        cursor = 2.0
        for idx, width in enumerate(self._seg_widths):
            if cursor <= x <= cursor + width:
                return idx
            cursor += width
        return -1

    def mouseMoveEvent(self, event) -> None:
        idx = self._index_at(event.position().x())
        if idx != self._hovered_index:
            self._hovered_index = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        if self._hovered_index != -1:
            self._hovered_index = -1
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            idx = self._index_at(event.position().x())
            if idx >= 0:
                self.set_current_index(idx, emit=True)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        if not self.isEnabled():
            p.setOpacity(0.45)

        outer = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        p.setPen(QPen(QColor(BORDER_MAIN), 1.0))
        p.setBrush(QColor(BG_ELEVATED))
        p.drawRoundedRect(outer, outer.height() / 2.0, outer.height() / 2.0)

        x = 2.0
        seg_h = float(self.height()) - 4.0
        for idx, (label, width) in enumerate(zip(self._options, self._seg_widths)):
            seg_rect = QRectF(x, 2.0, float(width), seg_h)
            if idx == self._current:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#262626"))
                p.drawRoundedRect(seg_rect, seg_h / 2.0, seg_h / 2.0)
                p.setFont(self._font_active)
                p.setPen(QColor("#E2E2E2"))
            else:
                p.setFont(self._font_inactive)
                p.setPen(QColor("#B5B5B5" if idx == self._hovered_index else TEXT_MUTED))
            p.drawText(seg_rect, Qt.AlignmentFlag.AlignCenter, label)
            x += float(width)


class _SearchClearButton(QWidget):
    """Minimal vector X clear trigger inside _SearchInput."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hovered = False
        self.setFixedSize(18, 18)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = float(self.width()) / 2.0
        cy = float(self.height()) / 2.0
        if self._hovered:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#2A2A2A"))
            p.drawEllipse(QRectF(1.0, 1.0, 16.0, 16.0))
        pen = QPen(QColor("#D5D5D5" if self._hovered else TEXT_MUTED), 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        d = 3.2
        p.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
        p.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))


class _SearchIcon(QWidget):
    """Crisp vector magnifying glass icon inside _SearchInput."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._focused = False
        self.setFixedSize(14, 14)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_focused(self, focused: bool) -> None:
        self._focused = bool(focused)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#B5B5B5" if self._focused else TEXT_MUTED), 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QRectF(1.6, 1.6, 8.2, 8.2))
        p.drawLine(QPointF(8.7, 8.7), QPointF(12.2, 12.2))


class _SearchInput(QWidget):
    """Custom-painted monochrome search bar with vector icon and inline clear button."""

    textChanged = Signal(str)

    def __init__(
        self,
        placeholder: str = "Search...",
        *,
        height: int = 30,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._focused = False
        self.setFixedHeight(int(height))
        self.setMinimumWidth(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 7, 0)
        layout.setSpacing(7)

        self._icon = _SearchIcon(self)
        layout.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignVCenter)

        self._edit = QLineEdit(self)
        self._edit.setPlaceholderText(placeholder)
        self._edit.setFont(clean_font(9.0))
        self._edit.setFrame(False)
        self._edit.setStyleSheet(
            f"""
            QLineEdit {{
                background: transparent;
                color: #E2E2E2;
                border: none;
                padding: 0px;
                selection-background-color: {TEXT_PRIMARY};
                selection-color: {BG_SURFACE};
            }}
            """
        )
        palette = self._edit.palette()
        palette.setColor(palette.ColorRole.PlaceholderText, QColor("#686868"))
        self._edit.setPalette(palette)
        self._edit.textChanged.connect(self._on_text_changed)
        self._edit.installEventFilter(self)
        layout.addWidget(self._edit, 1)

        self._clear_btn = _SearchClearButton(self)
        self._clear_btn.setVisible(False)
        self._clear_btn.clicked.connect(self.clear)
        layout.addWidget(self._clear_btn, 0, Qt.AlignmentFlag.AlignVCenter)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._edit:
            etype = event.type()
            if etype == event.Type.FocusIn:
                self._focused = True
                self._icon.set_focused(True)
                self.update()
            elif etype == event.Type.FocusOut:
                self._focused = False
                self._icon.set_focused(False)
                self.update()
        return super().eventFilter(obj, event)

    def _on_text_changed(self, value: str) -> None:
        self._clear_btn.setVisible(bool(value))
        self.textChanged.emit(value)

    def text(self) -> str:
        return self._edit.text()

    def setText(self, text: str) -> None:
        self._edit.setText(text)

    def clear(self) -> None:
        self._edit.clear()
        self._edit.setFocus()

    def focus_and_select(self) -> None:
        self._edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self._edit.selectAll()

    def has_focus(self) -> bool:
        return self._edit.hasFocus()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        border = QColor(BORDER_HOVER if self._focused else BORDER_MAIN)
        p.setPen(QPen(border, 1.0))
        p.setBrush(QColor(BG_ELEVATED))
        p.drawRoundedRect(rect, 8.0, 8.0)
