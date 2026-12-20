"""Detached live-waveform circular potato orb and right-side expandable text stream."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Callable

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPoint,
    QPointF,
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
    QIcon,
    QImage,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QRegion,
    QShortcut,
    QTextCharFormat,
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

from ptater import win32_api
from ptater.ui.theme import (  # noqa: F401
    BG_ELEVATED,
    BG_HOVER,
    BG_PRESSED,
    BG_SURFACE,
    BORDER_HOVER,
    BORDER_MAIN,
    DIVIDER_COLOR,
    SCROLLBAR_QSS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    _HairlineDivider,
    _InsetWell,
    _VectorCircleButton,
    _VectorPillButton,
    _VectorTargetButton,
    _clean_font,
    paint_drop_shadow,
)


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
        win32_api.apply_no_activate(int(widget.winId()), focusable)
    except Exception:
        pass


def compute_orb_center_for_rect(avail_x: int, avail_y: int, avail_w: int, avail_h: int) -> tuple[int, int]:
    """Return top-center logical coordinates (orb_cx, orb_cy) for a monitor available rect."""
    del avail_h
    return (avail_x + avail_w // 2, avail_y + 44)


def resolve_monitor_available_geometry(
    monitor_phys_rect: tuple[int, int, int, int] | None,
) -> QRect:
    """Match platform monitor rect accurately to Qt logical availableGeometry."""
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
            dpr = (scr.devicePixelRatio() or 1.0) if os.name == "nt" else 1.0
            g = scr.geometry()
            if (
                g.x() <= cx <= g.x() + g.width() * dpr
                and g.y() <= cy <= g.y() + g.height() * dpr
            ):
                return scr.availableGeometry()
    primary = QGuiApplication.primaryScreen()
    return primary.availableGeometry() if primary is not None else QRect(0, 0, 1920, 1040)


def _lerp_color(a: QColor, b: QColor, t: float) -> QColor:
    f = max(0.0, min(1.0, float(t)))
    return QColor(
        int(round(a.red() + (b.red() - a.red()) * f)),
        int(round(a.green() + (b.green() - a.green()) * f)),
        int(round(a.blue() + (b.blue() - a.blue()) * f)),
        int(round(a.alpha() + (b.alpha() - a.alpha()) * f)),
    )


class _OverlayHostWindow(QWidget):
    """Single top-level OS window hosting the orb, stream, and transition widgets."""

    def __init__(self, icon_path: Path | None = None) -> None:
        super().__init__(None)
        self._focusable = False
        self._children: list[QWidget] = []
        self.setWindowTitle("P-Tater")
        if icon_path is not None and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def register_child(self, child: QWidget) -> None:
        if child not in self._children:
            self._children.append(child)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _apply_win32_no_activate(self, focusable=self._focusable)

    def set_focusable(self, focusable: bool) -> None:
        want = bool(focusable)
        if self._focusable == want:
            _apply_win32_no_activate(self, focusable=want)
            return
        was_visible = self.isVisible()
        self._focusable = want
        self.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus, not want)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, not want)
        if was_visible:
            self.show()
        _apply_win32_no_activate(self, focusable=want)

    def sync_layout(self) -> None:
        visible_rects = [
            child.global_rect()
            for child in self._children
            if child.isVisibleTo(self)
        ]
        if not visible_rects:
            if self.isVisible():
                self.hide()
            return
        union = visible_rects[0]
        for rect in visible_rects[1:]:
            union = union.united(rect)
        if self.geometry() != union:
            self.setGeometry(union)
        ox = union.x()
        oy = union.y()
        for child in self._children:
            gp = child.global_pos()
            lx = gp.x() - ox
            ly = gp.y() - oy
            if child.x() != lx or child.y() != ly:
                child.move(lx, ly)
        if not self.isVisible():
            self.show()


def compute_processing_spinner_state(elapsed_s: float) -> tuple[float, float, float]:
    """Compute (tail_deg, span_deg, dim_factor) for the Material-style orb processing spinner.

    The arc orbits clockwise while smoothly expanding from a dot (10 deg) to nearly meeting its
    tail (290 deg) and shrinking back to a dot every 1.45s. Independently, dim_factor oscillates
    smoothly from 0.0 -> 1.0 -> 0.0 over 4.0s (2s darken, 2s lighten).
    """
    t = max(0.0, float(elapsed_s))
    cycle_s = 1.45
    min_span = 10.0
    max_extra = 280.0
    base_spin_deg = t * 140.0
    cycle_idx = int(t // cycle_s)
    u = (t % cycle_s) / cycle_s

    def _ease(x: float) -> float:
        return x * x * (3.0 - 2.0 * x)

    if u < 0.5:
        head_local = min_span + max_extra * _ease(u * 2.0)
        tail_local = 0.0
    else:
        head_local = min_span + max_extra
        tail_local = max_extra * _ease((u - 0.5) * 2.0)

    tail_deg = (base_spin_deg + (cycle_idx * max_extra) + tail_local) % 360.0
    span_deg = head_local - tail_local
    dim_factor = 0.5 - 0.5 * math.cos(math.tau * (t / 4.0))
    return (tail_deg, span_deg, dim_factor)


class _OrbWindow(QWidget):
    """40px circular potato orb whose own border warbles with live voice FFT bands."""

    stop_requested = Signal()
    cancel_requested = Signal()
    toggle_live_requested = Signal()
    orb_moved = Signal(int, int)

    CANVAS_W = 246
    CANVAS_H = 104
    ORB_CX = 212
    ORB_CY = 52
    ORB_RADIUS = 20.0
    ICON_RADIUS = 16.0

    compute_wire_gain = staticmethod(compute_wire_gain)

    def __init__(self, icon_path: Path | None, parent: _OverlayHostWindow | None = None) -> None:
        super().__init__(parent)
        self._host = parent
        self._global_pos = QPoint(0, 0)
        if self._host is None:
            self.setWindowFlags(
                Qt.WindowType.Tool
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.WindowDoesNotAcceptFocus
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        else:
            self.setAutoFillBackground(False)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setMouseTracking(True)
        self.setFixedSize(self.CANVAS_W, self.CANVAS_H)

        self._svg_renderer: QSvgRenderer | None = None
        self._svg_pixmap_cache: dict[float, QPixmap] = {}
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
        self._target_bands = [0.0] * 32
        self._smooth_bands = [0.0] * 32
        self._target_energy = 0.0
        self._energy = 0.0
        self._phase = 0.0
        self._spin_angle = 0.0
        self._spin_boost = 0.0
        self._processing = False
        self._proc_angle = 0.0
        self._proc_elapsed_s = 0.0
        self._proc_last_tick_ts = 0.0
        self._exiting = False
        self._was_idle_flat = False

        self._hovered = False
        self._sat_progress = 0.0
        self._retract_lock_until = 0.0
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
        if self._host is None:
            _apply_win32_no_activate(self, focusable=False)

    def global_pos(self) -> QPoint:
        return QPoint(self._global_pos) if self._host is not None else self.pos()

    def global_rect(self) -> QRect:
        gp = self.global_pos()
        return QRect(gp.x(), gp.y(), self.width(), self.height())

    def _notify_host(self) -> None:
        if self._host is not None:
            self._host.sync_layout()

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
        gx = int(orb_cx) - self.ORB_CX
        gy = int(orb_cy) - self.ORB_CY
        self._global_pos = QPoint(gx, gy)
        if self._host is not None:
            self._notify_host()
        else:
            self.move(gx, gy)

    def orb_global_center(self) -> tuple[int, int]:
        gp = self.global_pos()
        return (gp.x() + self.ORB_CX, gp.y() + self.ORB_CY)

    def start_active(self) -> None:
        self._normalizer.reset()
        self._spec_norm.reset()
        self._has_live_spectrum = False
        self._target_bands = [0.0] * 32
        self._smooth_bands = [0.0] * 32
        self._target_energy = 0.0
        self._energy = 0.0
        self._was_idle_flat = False
        self._spin_angle = 0.0
        self._spin_boost = 0.0
        self._processing = False
        self._proc_angle = 0.0
        self._proc_elapsed_s = 0.0
        self._proc_last_tick_ts = 0.0
        self._exiting = False
        self._hovered = False
        self._sat_progress = 0.0
        self._retract_lock_until = 0.0
        self._tip_text = ""
        self._tip_progress = 0.0
        self._tip_target = False
        self._tip_anim.stop()
        self._position_satellites(0.0)
        self._wire_timer.start()
        if self._host is not None:
            self._host.setWindowOpacity(1.0)
        self.show()
        self._notify_host()

    def start_processing(self) -> None:
        """Switch the orb into a calm circular orbiting arc spinner with slow interior breathing."""
        self.collapse_satellites(lock_s=0.0)
        self._processing = True
        self._proc_angle = 0.0
        self._proc_elapsed_s = 0.0
        self._proc_last_tick_ts = time.monotonic()
        self._target_bands = [0.0] * 32
        self._smooth_bands = [0.0] * 32
        self._target_energy = 0.0
        self._energy = 0.0
        self._spin_boost = 0.0
        self._was_idle_flat = False
        if not self._wire_timer.isActive():
            self._wire_timer.start()
        if self._host is not None:
            self._host.setWindowOpacity(1.0)
        self.show()
        self._notify_host()

    def stop_active(self) -> None:
        self._wire_timer.stop()
        self._retract_timer.stop()
        self._sat_anim.stop()
        self._tip_anim.stop()
        self._processing = False
        self._proc_elapsed_s = 0.0
        self._proc_last_tick_ts = 0.0
        self._exiting = False
        self._hovered = False
        self._sat_progress = 0.0
        self._retract_lock_until = 0.0
        self._spin_boost = 0.0
        self._tip_text = ""
        self._tip_progress = 0.0
        self._tip_target = False
        self._position_satellites(0.0)
        self.hide()
        self._notify_host()

    def enter_calm_exit(self) -> None:
        """Stop active animations and leave a calm neutral orb visible for exit glide."""
        self._wire_timer.stop()
        self._retract_timer.stop()
        self._sat_anim.stop()
        self._tip_anim.stop()
        self._processing = False
        self._proc_elapsed_s = 0.0
        self._proc_last_tick_ts = 0.0
        self._hovered = False
        self._sat_progress = 0.0
        self._retract_lock_until = 0.0
        self._spin_boost = 0.0
        self._target_bands = [0.0] * 32
        self._smooth_bands = [0.0] * 32
        self._target_energy = 0.0
        self._energy = 0.0
        self._was_idle_flat = True
        self._tip_text = ""
        self._tip_progress = 0.0
        self._tip_target = False
        self._drag_offset = None
        self._exiting = True
        self.unsetCursor()
        self._position_satellites(0.0)
        self.update()

    def collapse_satellites(self, *, lock_s: float = 0.35) -> None:
        """Immediately retract the orbiting left menu and clear its tooltip."""
        self._retract_timer.stop()
        self._tip_anim.stop()
        self._tip_target = False
        self._tip_progress = 0.0
        self._tip_text = ""
        self._retract_lock_until = time.monotonic() + max(0.0, float(lock_s))
        self._animate_satellites(False)
        self.update()

    def set_spectrum(self, bands: list[float]) -> None:
        self._has_live_spectrum = True
        norm_bands, energy = self._spec_norm.update(bands)
        self._target_bands = norm_bands
        self._target_energy = energy

    def set_rms(self, rms: float) -> None:
        gain = self._normalizer.update(rms)
        if not self._has_live_spectrum:
            self._target_energy = gain
            if gain <= 0.0:
                self._target_bands = [0.0] * 32
            else:
                self._target_bands = [
                    gain * (0.55 + 0.45 * math.sin(i * 0.45 + self._phase))
                    for i in range(32)
                ]

    def _get_svg_pixmap(self, dpr: float) -> QPixmap | None:
        if self._svg_renderer is None:
            return None
        key = round(max(1.0, float(dpr)), 2)
        cached = self._svg_pixmap_cache.get(key)
        if cached is not None:
            return cached
        side = max(38, int(round(38.0 * key)))
        pix = QPixmap(side, side)
        pix.fill(Qt.GlobalColor.transparent)
        pix.setDevicePixelRatio(key)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._svg_renderer.render(p, QRectF(0.0, 0.0, 38.0, 38.0))
        p.end()
        self._svg_pixmap_cache[key] = pix
        return pix

    def _tick_wire(self) -> None:
        if self._processing:
            now = time.monotonic()
            dt = max(0.008, min(0.05, now - self._proc_last_tick_ts)) if self._proc_last_tick_ts > 0.0 else 0.016
            self._proc_last_tick_ts = now
            self._proc_elapsed_s += dt
            self._proc_angle = (self._proc_angle + dt * 2.5) % math.tau
            self.update()
            return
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

        all_zero = (
            self._energy == 0.0
            and self._spin_boost == 0.0
            and self._target_energy == 0.0
            and max(self._smooth_bands) == 0.0
            and self._tip_progress <= 0.01
            and not self._tip_target
        )
        if all_zero:
            if self._was_idle_flat:
                return
            self._was_idle_flat = True
        else:
            self._was_idle_flat = False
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
        if self._exiting:
            return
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
            if not self._processing and not self._hovered and time.monotonic() >= self._retract_lock_until:
                self._animate_satellites(True)
        else:
            if self._hovered and not self._retract_timer.isActive():
                self._retract_timer.start()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if self._exiting:
            return
        if event.button() == Qt.MouseButton.LeftButton and self._is_in_orb(event.position().toPoint()):
            self._drag_offset = event.globalPosition().toPoint() - self.global_pos()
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

        paint_drop_shadow(
            painter,
            QRectF(cx - r, cy - r, r * 2.0, r * 2.0),
            r,
            is_circle=True,
        )

        if self._processing:
            circle_rect = QRectF(cx - r, cy - r, r * 2.0, r * 2.0)
            circle_path = QPainterPath()
            circle_path.addEllipse(circle_rect)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(BG_SURFACE))
            painter.drawPath(circle_path)

            tail_deg, span_deg, dim_factor = compute_processing_spinner_state(self._proc_elapsed_s)
            icon_opacity = max(0.0, min(1.0, 1.0 - 0.40 * dim_factor))

            svg_pix = self._get_svg_pixmap(self.devicePixelRatioF() or 1.0)
            if svg_pix is not None:
                painter.save()
                painter.setClipPath(circle_path)
                painter.setOpacity(icon_opacity)
                painter.drawPixmap(QRectF(cx - 19.0, cy - 19.0, 38.0, 38.0), svg_pix, QRectF(svg_pix.rect()))
                painter.restore()
            elif self._pixmap is not None:
                ir = self.ICON_RADIUS
                clip = QPainterPath()
                clip.addEllipse(QRectF(cx - ir, cy - ir, ir * 2.0, ir * 2.0))
                painter.save()
                painter.setClipPath(clip)
                painter.setOpacity(icon_opacity)
                painter.drawPixmap(QRectF(cx - ir, cy - ir, ir * 2.0, ir * 2.0).toRect(), self._pixmap)
                painter.restore()

            # Restore full opacity so the border and spinner arc are never affected by interior darkening.
            painter.setOpacity(1.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(BORDER_MAIN), 1.0))
            painter.drawEllipse(circle_rect)

            arc_pen = QPen(QColor(TEXT_PRIMARY), 1.65)
            arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arc_pen)
            qt_start = int(round((90.0 - tail_deg) * 16.0))
            qt_span = -int(round(span_deg * 16.0))
            painter.drawArc(circle_rect, qt_start, qt_span)

            self._paint_embedded_tooltip(painter)
            return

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

        svg_pix = self._get_svg_pixmap(self.devicePixelRatioF() or 1.0)
        if svg_pix is not None:
            painter.save()
            painter.setClipPath(wire_path)
            painter.drawPixmap(QRectF(cx - 19.0, cy - 19.0, 38.0, 38.0), svg_pix, QRectF(svg_pix.rect()))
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
        self._settled_len: int | None = None
        self._font = _clean_font(10.0, QFont.Weight.Medium)
        self._fm = QFontMetrics(self._font)
        self._text_w = self._fm.horizontalAdvance(self._text)
        self._fade_buf: QImage | None = None
        self._target_scroll = 0.0
        self._current_scroll = 0.0
        self.setMinimumHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._glide_timer = QTimer(self)
        self._glide_timer.setInterval(16)
        self._glide_timer.timeout.connect(self._tick)

    def set_text(
        self,
        text: str,
        placeholder: bool = False,
        settled_len: int | None = None,
    ) -> None:
        cleaned = " ".join(text.split()) or "Listening..."
        norm_settled = (
            None
            if (placeholder or settled_len is None)
            else max(0, min(len(cleaned), int(settled_len)))
        )
        if (
            cleaned == self._text
            and placeholder == self._is_placeholder
            and norm_settled == self._settled_len
        ):
            return
        self._text = cleaned
        self._is_placeholder = placeholder
        self._settled_len = norm_settled
        self._text_w = self._fm.horizontalAdvance(self._text)
        avail = max(10, self.width() - 8)
        self._target_scroll = max(0.0, float(self._text_w - avail))
        if (self._target_scroll - self._current_scroll) > 36.0 or self._target_scroll == 0.0:
            self._current_scroll = self._target_scroll
        elif not self._glide_timer.isActive():
            self._glide_timer.start()
        self.update()

    def reset(self, placeholder: str = "Listening...") -> None:
        self._text = placeholder
        self._is_placeholder = True
        self._settled_len = None
        self._text_w = self._fm.horizontalAdvance(self._text)
        self._target_scroll = 0.0
        self._current_scroll = 0.0
        self._glide_timer.stop()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        avail = max(10, self.width() - 8)
        self._target_scroll = max(0.0, float(self._text_w - avail))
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

        fm = self._fm
        text_w = self._text_w
        avail = max(10, self.width() - 6)
        text_color = QColor(TEXT_MUTED) if self._is_placeholder else QColor(TEXT_PRIMARY)

        if text_w <= avail:
            draw_x = 2
        else:
            draw_x = int(round(avail - text_w + (self._target_scroll - self._current_scroll)))

        baseline_y = (self.height() + fm.ascent() - fm.descent()) // 2
        painter.setClipRect(self.rect())

        def _draw_styled(p: QPainter) -> None:
            if (
                not self._is_placeholder
                and self._settled_len is not None
                and 0 <= self._settled_len < len(self._text)
            ):
                settled_part = self._text[: self._settled_len]
                draft_part = self._text[self._settled_len :]
                cur_x = draw_x
                if settled_part:
                    p.setPen(QColor(TEXT_PRIMARY))
                    p.drawText(cur_x, baseline_y, settled_part)
                    cur_x += fm.horizontalAdvance(settled_part)
                p.setPen(QColor("#848484"))
                p.drawText(cur_x, baseline_y, draft_part)
            else:
                p.setPen(text_color)
                p.drawText(draw_x, baseline_y, self._text)

        if text_w > avail:
            grad = QLinearGradient(0, 0, self.width(), 0)
            fade_stop = min(0.35, 44.0 / max(1.0, float(self.width())))
            grad.setColorAt(0.0, QColor(255, 255, 255, 0))
            grad.setColorAt(fade_stop, QColor(255, 255, 255, 255))
            grad.setColorAt(1.0, QColor(255, 255, 255, 255))

            dpr = self.devicePixelRatioF() or 1.0
            bw = max(1, int(round(self.width() * dpr)))
            bh = max(1, int(round(self.height() * dpr)))
            if (
                self._fade_buf is None
                or self._fade_buf.width() != bw
                or self._fade_buf.height() != bh
                or abs(self._fade_buf.devicePixelRatio() - dpr) > 0.01
            ):
                self._fade_buf = QImage(bw, bh, QImage.Format.Format_ARGB32_Premultiplied)
                self._fade_buf.setDevicePixelRatio(dpr)
            self._fade_buf.fill(Qt.GlobalColor.transparent)
            bp = QPainter(self._fade_buf)
            bp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            bp.setFont(self._font)
            _draw_styled(bp)
            bp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            bp.fillRect(0, 0, self.width(), self.height(), grad)
            bp.end()
            painter.drawImage(0, 0, self._fade_buf)
        else:
            _draw_styled(painter)


class _StreamTransitionOverlay(QWidget):
    """Layered canvas rendering Slide-Out Reveal and Right-Center Suck-In Close transitions."""

    def __init__(self, parent: _OverlayHostWindow | None = None) -> None:
        super().__init__(parent)
        self._host = parent
        self._global_pos = QPoint(0, 0)
        if self._host is None:
            self.setWindowFlags(
                Qt.WindowType.Tool
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.WindowDoesNotAcceptFocus
                | Qt.WindowType.WindowTransparentForInput
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        else:
            self.setAutoFillBackground(False)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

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
        if self._host is None:
            _apply_win32_no_activate(self, focusable=False)

    def global_pos(self) -> QPoint:
        return QPoint(self._global_pos) if self._host is not None else self.pos()

    def global_rect(self) -> QRect:
        gp = self.global_pos()
        return QRect(gp.x(), gp.y(), self.width(), self.height())

    def _notify_host(self) -> None:
        if self._host is not None:
            self._host.sync_layout()

    def cancel(self) -> None:
        self._anim.stop()
        self._mode = ""
        self._pixmap = None
        self._on_finished = None
        self.hide()
        self._notify_host()

    def _on_step(self, val) -> None:
        self._progress = float(val)
        self.update()

    def _on_anim_finished(self) -> None:
        cb = self._on_finished
        self._mode = ""
        self._pixmap = None
        self._on_finished = None
        self.hide()
        self._notify_host()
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
        start_top_left: QPoint | None = None,
        duration_ms: int = 240,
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
        if start_top_left is None:
            start_top_left = QPoint(orb_end[0] + 34 - pad, orb_end[1] - 20 - pad)
        self._start_top_left = start_top_left
        stream_rect = QRect(start_top_left.x(), start_top_left.y(), lw, lh)
        orb_r1 = QRect(orb_start[0] - 32, orb_start[1] - 32, 64, 64)
        orb_r2 = QRect(orb_end[0] - 32, orb_end[1] - 32, 64, 64)
        bounds = stream_rect.united(orb_r1).united(orb_r2).adjusted(-12, -12, 12, 12)
        self._global_pos = bounds.topLeft()
        if self._host is not None:
            self.setFixedSize(bounds.width(), bounds.height())
            self.show()
            self._notify_host()
        else:
            self.setGeometry(bounds)
            self.show()

        self._anim.setDuration(duration_ms)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def play_suck_close(
        self,
        pixmap: QPixmap,
        *,
        pad: int,
        start_top_left: QPoint,
        orb_center_fn: Callable[[], tuple[int, int]],
        orb_end: tuple[int, int],
        duration_ms: int = 230,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        self.cancel()
        self._mode = "suck_close"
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
        orb_r1 = QRect(ocx - 32, ocy - 32, 64, 64)
        orb_r2 = QRect(orb_end[0] - 32, orb_end[1] - 32, 64, 64)
        bounds = stream_rect.united(orb_r1).united(orb_r2).adjusted(-12, -12, 12, 12)
        self._global_pos = bounds.topLeft()
        if self._host is not None:
            self.setFixedSize(bounds.width(), bounds.height())
            self.show()
            self._notify_host()
        else:
            self.setGeometry(bounds)
            self.show()

        self._anim.setDuration(duration_ms)
        self._anim.setEasingCurve(QEasingCurve.Type.Linear)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    play_swirl_close = play_suck_close

    @staticmethod
    def _render_genie_slurp(
        painter: QPainter,
        *,
        origin_x: int,
        origin_y: int,
        pixmap: QPixmap,
        s: float,
        orb_cx: int,
        orb_cy: int,
        start_top_left: QPoint,
        pad: int,
    ) -> None:
        """Render a fluid horizontal Genie S-curve suction/inflation anchored to the orb's right rim."""
        dpr = pixmap.devicePixelRatio() or 1.0
        lw = float(pixmap.width()) / dpr
        lh = float(pixmap.height()) / dpr
        vis_w = max(1.0, lw - 2.0 * pad)

        clamped_s = max(0.0, min(1.0, float(s)))
        slices = max(64, int(round(lw / 2.0)))
        sw_log = lw / float(slices)
        sw_phys = float(pixmap.width()) / float(slices)
        loc_cx = float(orb_cx - origin_x)
        loc_cy = float(orb_cy - origin_y)
        intake_x = loc_cx + 18.0
        intake_y = loc_cy
        start_x = float(start_top_left.x() - origin_x)
        start_y = float(start_top_left.y() - origin_y)

        painter.save()
        painter.setClipRect(QRectF(loc_cx + 6.0, -4000.0, 8000.0, 8000.0))

        xs: list[tuple[float, float, float]] = []
        for i in range(slices):
            u = i / float(max(1, slices - 1))
            local_t = max(0.0, min(1.0, (clamped_s * 1.38) - (u * 0.38)))
            slide = local_t ** 2.15
            sx0 = start_x + (i + 0.5) * sw_log
            sy0 = start_y + (lh * 0.5)
            cx_s = sx0 + (intake_x - sx0) * slide
            dist_norm = max(0.0, min(1.0, (cx_s - intake_x) / max(1.0, vis_w)))
            throat = max(0.0, min(1.0, dist_norm / 0.58))
            bell = 0.5 - 0.5 * math.cos(math.pi * throat)
            pinch_strength = min(1.0, clamped_s * 1.75)
            sy_scale = 1.0 - (1.0 - max(0.05, bell)) * pinch_strength
            cy_s = sy0 + (intake_y - sy0) * (1.0 - sy_scale)
            xs.append((cx_s, cy_s, sy_scale))

        for i in range(slices):
            cx_s, cy_s, sy_scale = xs[i]
            if cx_s <= loc_cx + 4.0:
                continue
            seg_next = min(slices - 1, i + 1) if i < slices - 1 else i - 1
            seg_dx = abs(xs[seg_next][0] - cx_s)
            dst_w = max(1.0, max(sw_log, seg_dx) + 0.65)
            dst_h = lh * sy_scale
            alpha = max(0.0, min(1.0, (cx_s - intake_x) / 28.0)) if cx_s < intake_x + 28.0 else 1.0
            if alpha <= 0.01:
                continue

            src_rect = QRectF(i * sw_phys, 0.0, sw_phys, float(pixmap.height()))
            dst_rect = QRectF(cx_s - dst_w * 0.5, cy_s - dst_h * 0.5, dst_w, dst_h)
            painter.setOpacity(alpha)
            painter.drawPixmap(dst_rect, pixmap, src_rect)
        painter.restore()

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
        s = (1.0 - max(0.0, min(1.0, float(t)))) if mode == "reveal" else max(0.0, min(1.0, float(t)))
        self._render_genie_slurp(
            painter,
            origin_x=origin_x,
            origin_y=origin_y,
            pixmap=pixmap,
            s=s,
            orb_cx=orb_cx,
            orb_cy=orb_cy,
            start_top_left=start_top_left,
            pad=pad,
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        if self._pixmap is None or not self._mode:
            return
        painter = QPainter(self)
        orb_cx, orb_cy = self._orb_center_fn()
        gp = self.global_pos()
        self.render_frame(
            painter,
            origin_x=gp.x(),
            origin_y=gp.y(),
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

    def __init__(self, parent: _OverlayHostWindow | None = None) -> None:
        super().__init__(parent)
        self._host = parent
        self._global_pos = QPoint(0, 0)
        self._focusable = False
        if self._host is None:
            self.setWindowFlags(
                Qt.WindowType.Tool
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.WindowDoesNotAcceptFocus
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        else:
            self.setAutoFillBackground(False)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        self._state = "hidden"
        self._expanded = False
        self._follow_raw_bottom = True
        self._updating_raw_scroll = False
        self._last_raw_text = ""
        self._last_committed_len = -1
        self._last_formatted_committed_len = -1
        self._last_elapsed_label = ""
        self._avail_geo = QRect(0, 0, 1920, 1040)
        self._all_screens: list[QRect] = [QRect(0, 0, 1920, 1040)]
        self._orb_center = (960, 44)
        self._hiding_after_fade = False
        self._fade_opacity = 1.0

        self._size_anim = QVariantAnimation(self)
        self._size_anim.setDuration(190)
        self._size_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._size_anim.valueChanged.connect(self._on_size_anim_step)
        self._size_anim.finished.connect(self._on_size_anim_finished)

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(150)
        self._fade_anim.valueChanged.connect(self._on_fade_step)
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
            QWidget#StreamPanel {{
                background: transparent;
            }}
            QPlainTextEdit {{
                background: transparent;
                color: {TEXT_PRIMARY};
                border: none;
                padding: 0px;
                selection-background-color: {TEXT_PRIMARY};
                selection-color: {BG_SURFACE};
            }}
            {SCROLLBAR_QSS}
            """
        )

        p = self.PAD
        root = QVBoxLayout(self)
        root.setContentsMargins(p + 14, p + 7, p + 14, p + 7)
        root.setSpacing(0)

        # Compact single-line stream view
        self._compact_panel = QWidget(self)
        self._compact_panel.setObjectName("StreamPanel")
        self._compact_panel.setAutoFillBackground(False)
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
        self._expanded_panel.setObjectName("StreamPanel")
        self._expanded_panel.setAutoFillBackground(False)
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
        self._confirm_panel.setObjectName("StreamPanel")
        self._confirm_panel.setAutoFillBackground(False)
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
        if self._host is None:
            _apply_win32_no_activate(self, focusable=self._focusable)

    def global_pos(self) -> QPoint:
        return QPoint(self._global_pos) if self._host is not None else self.pos()

    def global_rect(self) -> QRect:
        gp = self.global_pos()
        return QRect(gp.x(), gp.y(), self.width(), self.height())

    def _notify_host(self) -> None:
        if self._host is not None:
            self._host.sync_layout()

    def hide(self) -> None:
        super().hide()
        self._notify_host()

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    @property
    def state(self) -> str:
        return self._state

    def set_processing_hidden(self) -> None:
        self._state = "processing"
        self.hide()

    def _set_focusable(self, focusable: bool) -> None:
        if self._host is not None:
            self._focusable = bool(focusable)
            self._host.set_focusable(self._focusable)
            return
        if self._focusable == focusable:
            _apply_win32_no_activate(self, focusable=focusable)
            return
        was_visible = self.isVisible()
        self._focusable = focusable
        self.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus, not focusable)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, not focusable)
        if was_visible:
            self.show()
        _apply_win32_no_activate(self, focusable=focusable)

    def visible_content_size(self) -> tuple[int, int]:
        return (self.width() - 2 * self.PAD, self.height() - 2 * self.PAD)

    def _set_exact_content_size(self, w: int, h: int) -> None:
        self.setFixedSize(int(w) + 2 * self.PAD, int(h) + 2 * self.PAD)
        self._notify_host()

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
            gx, gy = vis_x - self.PAD, vis_y - self.PAD
            self._global_pos = QPoint(gx, gy)
            if self._host is not None:
                self._notify_host()
            else:
                self.move(gx, gy)
            return

        vis_x = orb_cx + 34
        vis_y = orb_cy - (self.COMPACT_H // 2)
        if not self._all_screens:
            geo = self._avail_geo
            max_x = max(geo.x() + 10, geo.x() + geo.width() - vis_w - 10)
            max_y = max(geo.y() + 10, geo.y() + geo.height() - vis_h - 10)
            vis_x = max(geo.x() + 10, min(vis_x, max_x))
            vis_y = max(geo.y() + 10, min(vis_y, max_y))
        gx, gy = vis_x - self.PAD, vis_y - self.PAD
        self._global_pos = QPoint(gx, gy)
        if self._host is not None:
            self._notify_host()
        else:
            self.move(gx, gy)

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

    def _set_fade_opacity(self, alpha: float) -> None:
        clamped = max(0.0, min(1.0, float(alpha)))
        self._fade_opacity = clamped
        if self._host is not None:
            self._host.setWindowOpacity(clamped)
        else:
            self.setWindowOpacity(clamped)

    def _on_fade_step(self, val) -> None:
        self._set_fade_opacity(float(val))

    def show_immediate(self) -> None:
        self._hiding_after_fade = False
        self._fade_anim.stop()
        if self._host is not None:
            self._host.setWindowOpacity(1.0)
        self._set_fade_opacity(1.0)
        self.show()
        self._notify_host()

    def collapse_silent(self) -> None:
        """Reset expanded drawer state cleanly without playing a resize animation."""
        self._size_anim.stop()
        self._expanded = False
        self._follow_raw_bottom = True
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)
        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._position_beside_orb()

    def grab_transparent(self) -> QPixmap:
        """Render this widget onto a transparent DPR-scaled pixmap without QPalette background fill."""
        dpr = self.devicePixelRatioF() or 1.0
        pix = QPixmap(
            max(1, int(round(self.width() * dpr))),
            max(1, int(round(self.height() * dpr))),
        )
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        self.render(pix, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
        return pix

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
        return self.grab_transparent()

    def _fade_in(self) -> None:
        self._hiding_after_fade = False
        self._fade_anim.stop()
        if not self.isVisible() or self._fade_opacity < 0.98:
            self._set_fade_opacity(0.0)
            self.show()
            self._notify_host()
            self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._fade_anim.setStartValue(0.0)
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        else:
            self.show()
            self._notify_host()

    def _fade_out_hide(self) -> None:
        if not self.isVisible():
            return
        self._hiding_after_fade = True
        self._fade_anim.stop()
        self._fade_anim.setEasingCurve(QEasingCurve.Type.InCubic)
        self._fade_anim.setStartValue(self._fade_opacity)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        if self._hiding_after_fade:
            self._hiding_after_fade = False
            self.hide()
        self._set_fade_opacity(1.0)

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
        self._follow_raw_bottom = value >= sb.maximum()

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
        fade: bool = True,
    ) -> None:
        self._flash_timer.stop()
        self._size_anim.stop()
        self._set_focusable(False)
        self._state = "listening"
        self._expanded = False
        self._follow_raw_bottom = True
        self._last_raw_text = ""
        self._last_committed_len = -1
        self._last_formatted_committed_len = -1
        self._avail_geo = avail_geo
        self._all_screens = list(all_screens) if all_screens else [avail_geo]
        self._orb_center = (orb_cx, orb_cy)

        self._ticker.reset("Listening...")
        self._raw_drawer.clear()
        self._last_elapsed_label = "Raw · 00:00"
        self._drawer_title.setText(self._last_elapsed_label)
        self._copy_raw_btn.setText("Copy")
        self._confirm_panel.setVisible(False)
        self._expanded_panel.setVisible(False)
        self._compact_panel.setVisible(True)

        self._set_exact_content_size(self.COMPACT_W, self.COMPACT_H)
        self._position_beside_orb()
        if show_window:
            if fade:
                self._fade_in()
            else:
                self._hiding_after_fade = False
                self._fade_anim.stop()
                self._fade_opacity = 1.0
                self.show()
                self._notify_host()
        else:
            self.hide()

    def update_elapsed(self, elapsed_s: float) -> None:
        mins = int(elapsed_s) // 60
        secs = int(elapsed_s) % 60
        label = f"Raw · {mins:02d}:{secs:02d}"
        if label != self._last_elapsed_label:
            self._last_elapsed_label = label
            self._drawer_title.setText(label)

    @staticmethod
    def _bound_ticker_text(full_raw: str, ticker_tail: str, max_chars: int = 220) -> str:
        bounded, _ = _StreamWindow._bound_ticker_text_with_offset(full_raw, ticker_tail, -1, max_chars)
        return bounded

    @staticmethod
    def _bound_ticker_text_with_offset(
        full_raw: str,
        ticker_tail: str,
        committed_len: int,
        max_chars: int = 220,
    ) -> tuple[str, int | None]:
        text = full_raw or ticker_tail
        if len(text) <= max_chars:
            if full_raw and committed_len >= 0:
                return text, max(0, min(len(text), int(committed_len)))
            return text, None
        tail_start = len(text) - max_chars
        tail = text[tail_start:]
        sp = tail.find(" ")
        if 0 < sp < len(tail) - 1:
            cut = tail_start + sp + 1
            bounded = "..." + text[cut:]
            if full_raw and committed_len >= 0:
                mapped = 3 + max(0, int(committed_len) - cut)
                return bounded, min(len(bounded), mapped)
            return bounded, None
        if full_raw and committed_len >= 0:
            return tail, max(0, min(len(tail), int(committed_len) - tail_start))
        return tail, None

    def _apply_raw_two_tone_formatting(
        self,
        total_len: int,
        committed_len: int,
        *,
        full_reset: bool = False,
    ) -> None:
        if committed_len < 0 or total_len <= 0:
            return
        split = max(0, min(total_len, int(committed_len)))
        prev_split = 0 if full_reset or self._last_formatted_committed_len < 0 else min(
            self._last_formatted_committed_len, total_len
        )
        doc = self._raw_drawer.document()
        cur = QTextCursor(doc)
        if split > prev_split:
            settled_fmt = QTextCharFormat()
            settled_fmt.setForeground(QColor(TEXT_PRIMARY))
            cur.setPosition(prev_split)
            cur.setPosition(split, QTextCursor.MoveMode.KeepAnchor)
            cur.setCharFormat(settled_fmt)
        elif split < prev_split:
            draft_fmt = QTextCharFormat()
            draft_fmt.setForeground(QColor("#848484"))
            cur.setPosition(split)
            cur.setPosition(prev_split, QTextCursor.MoveMode.KeepAnchor)
            cur.setCharFormat(draft_fmt)
        if split < total_len:
            draft_start = split if (full_reset or self._last_formatted_committed_len < 0) else max(split, prev_split)
            if draft_start < total_len:
                draft_fmt = QTextCharFormat()
                draft_fmt.setForeground(QColor("#848484"))
                cur.setPosition(draft_start)
                cur.setPosition(total_len, QTextCursor.MoveMode.KeepAnchor)
                cur.setCharFormat(draft_fmt)
        self._last_formatted_committed_len = split

    def update_live_transcript(
        self,
        full_raw: str,
        ticker_tail: str,
        committed_len: int = -1,
    ) -> None:
        if self._state != "listening":
            return
        text, ticker_settled = self._bound_ticker_text_with_offset(full_raw, ticker_tail, committed_len)
        if text:
            self._ticker.set_text(text, placeholder=False, settled_len=ticker_settled)
        if full_raw == self._last_raw_text and committed_len == self._last_committed_len:
            return

        sb = self._raw_drawer.verticalScrollBar()
        prev_val = sb.value()

        cursor = self._raw_drawer.textCursor()
        has_sel = cursor.hasSelection()
        sel_anchor = cursor.anchor()
        sel_pos = cursor.position()

        self._updating_raw_scroll = True
        try:
            prev_text = self._last_raw_text
            text_changed = full_raw != prev_text
            self._last_raw_text = full_raw
            self._last_committed_len = committed_len
            appended = False
            if text_changed:
                if prev_text and full_raw.startswith(prev_text):
                    delta = full_raw[len(prev_text) :]
                    if delta:
                        append_cur = QTextCursor(self._raw_drawer.document())
                        append_cur.movePosition(QTextCursor.MoveOperation.End)
                        append_cur.insertText(delta)
                    appended = True
                else:
                    self._raw_drawer.setPlainText(full_raw)
                    self._last_formatted_committed_len = -1

            if committed_len >= 0:
                self._apply_raw_two_tone_formatting(
                    len(full_raw),
                    committed_len,
                    full_reset=(text_changed and not appended),
                )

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
        if self._host is not None:
            self._host.setWindowOpacity(1.0)
        self.show()
        self._notify_host()

    def show_confirm_delivery(
        self,
        *,
        final_text: str,
        original_label: str,
        original_alive: bool,
        current_label: str,
        can_paste_original: bool = True,
        can_paste_current: bool = True,
        copied_to_clipboard: bool = False,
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
            if copied_to_clipboard:
                self._confirm_sub.setText(f'"{original_label}" is no longer available. Copied to clipboard.')
            else:
                self._confirm_sub.setText(f'"{original_label}" is no longer open.')
            self._confirm_sub.setVisible(True)
            self._paste_orig_btn.setVisible(False)
            self._paste_curr_btn.set_target("PASTE INTO CURRENT FOCUS", current_label)
            self._paste_curr_btn.setVisible(True)
        else:
            if copied_to_clipboard:
                self._confirm_title.setText("Copied to clipboard")
                self._confirm_sub.setText(
                    f'"{original_label}" is no longer available. Your text is already copied and saved in History.'
                )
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
        if self._host is not None:
            self._host.raise_()
            self._host.activateWindow()
        else:
            self.raise_()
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

        paint_drop_shadow(painter, rect, radius, is_circle=False)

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

    def __init__(
        self,
        icon_path: Path | None = None,
        parent: QObject | None = None,
        window_icon_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._host = _OverlayHostWindow(icon_path=window_icon_path or icon_path)
        self._stream = _StreamWindow(parent=self._host)
        self._transition = _StreamTransitionOverlay(parent=self._host)
        self._orb = _OrbWindow(icon_path=icon_path, parent=self._host)
        self._host.register_child(self._stream)
        self._host.register_child(self._transition)
        self._host.register_child(self._orb)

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

        self._lifecycle_mode = ""  # "", "enter", "exit"
        self._lifecycle_from = (960, 44)
        self._lifecycle_to = (960, 44)
        self._exiting = False
        self._pending_exit_after_suck = False
        self._lifecycle_anim = QVariantAnimation(self)
        self._lifecycle_anim.valueChanged.connect(self._on_lifecycle_step)
        self._lifecycle_anim.finished.connect(self._on_lifecycle_finished)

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
        try:
            return {int(self._host.winId())}
        except Exception:
            return set()

    def _active_stream_size(self) -> tuple[int, int]:
        if not self._live_visible:
            return (0, 0)
        if self._stream.is_expanded:
            return (self._stream.EXPANDED_W, self._stream.EXPANDED_H)
        return self._stream.visible_content_size()

    def _compute_target_orb_center(self, *, live_visible: bool, expanded: bool) -> tuple[int, int]:
        if not live_visible:
            sw, sh = 0, 0
        elif expanded:
            sw, sh = self._stream.EXPANDED_W, self._stream.EXPANDED_H
        else:
            sw, sh = self._stream.COMPACT_W, self._stream.COMPACT_H

        ax, ay = self._user_anchor if self._user_dragged else self._dead_center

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

    def _cancel_lifecycle_anim(self, *, snap_enter_target: bool = False) -> None:
        self._lifecycle_anim.stop()
        self._pending_exit_after_suck = False
        self._exiting = False
        was_enter = self._lifecycle_mode == "enter"
        self._lifecycle_mode = ""
        if snap_enter_target and was_enter:
            self._orb.center_on(*self._lifecycle_to)
            if self._stream.isVisible():
                self._stream.update_anchor(*self._lifecycle_to)
        self._host.setWindowOpacity(1.0)

    def _start_enter_glide(
        self,
        cx: int,
        start_cy: int,
        target_cy: int,
        *,
        duration_ms: int = 240,
    ) -> None:
        self._lifecycle_mode = "enter"
        self._lifecycle_from = (cx, start_cy)
        self._lifecycle_to = (cx, target_cy)
        self._host.setWindowOpacity(0.0)
        self._lifecycle_anim.setDuration(duration_ms)
        self._lifecycle_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._lifecycle_anim.setStartValue(0.0)
        self._lifecycle_anim.setEndValue(1.0)
        self._lifecycle_anim.start()

    def _start_exit_glide(self, *, duration_ms: int = 210) -> None:
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._lifecycle_anim.stop()
        self._pending_exit_after_suck = False
        self._exiting = True
        self._stream.collapse_silent()
        self._stream.hide()
        self._orb.enter_calm_exit()
        cur_cx, cur_cy = self._orb.orb_global_center()
        scr = _nearest_screen_rect(cur_cx, cur_cy, self._all_screens)
        off_top_y = scr.y() - 32
        exit_cy = off_top_y if (cur_cy - off_top_y) <= 120 else (cur_cy - 96)
        self._lifecycle_mode = "exit"
        self._lifecycle_from = (cur_cx, cur_cy)
        self._lifecycle_to = (cur_cx, exit_cy)
        self._lifecycle_anim.setDuration(duration_ms)
        self._lifecycle_anim.setEasingCurve(QEasingCurve.Type.InCubic)
        self._lifecycle_anim.setStartValue(0.0)
        self._lifecycle_anim.setEndValue(1.0)
        self._lifecycle_anim.start()

    def _on_lifecycle_step(self, val) -> None:
        t = float(val)
        cx = int(round(self._lifecycle_from[0] + (self._lifecycle_to[0] - self._lifecycle_from[0]) * t))
        cy = int(round(self._lifecycle_from[1] + (self._lifecycle_to[1] - self._lifecycle_from[1]) * t))
        self._orb.center_on(cx, cy)
        if self._lifecycle_mode == "enter":
            if self._stream.isVisible():
                self._stream.update_anchor(cx, cy)
            self._host.setWindowOpacity(min(1.0, t / 0.55))
        elif self._lifecycle_mode == "exit":
            self._host.setWindowOpacity(max(0.0, min(1.0, (1.0 - t) / 0.55)))

    def _on_lifecycle_finished(self) -> None:
        mode = self._lifecycle_mode
        self._lifecycle_mode = ""
        if mode == "enter":
            self._orb.center_on(*self._lifecycle_to)
            if self._stream.isVisible():
                self._stream.update_anchor(*self._lifecycle_to)
            self._host.setWindowOpacity(1.0)
        elif mode == "exit":
            self._exiting = False
            self._orb.stop_active()
            self._stream.hide()
            self._host.setWindowOpacity(1.0)
            self._host.hide()

    def _on_processing_suck_finished(self) -> None:
        if self._pending_exit_after_suck:
            self._pending_exit_after_suck = False
            if self._orb.isVisible():
                self._start_exit_glide()

    def _on_orb_dragged(self, cx: int, cy: int) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=False)
        self._orb_glide_anim.stop()
        self._user_dragged = True
        self._user_anchor = (cx, cy)
        self._stream.update_anchor(cx, cy)

    def _on_stream_drawer_toggled(self, expanded: bool) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=True)
        if not self._live_visible:
            return
        tgt_cx, tgt_cy = self._compute_target_orb_center(live_visible=True, expanded=expanded)
        self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=190, easing=QEasingCurve.Type.OutCubic)

    def _on_orb_toggle_live_clicked(self) -> None:
        self.set_live_visible(not self._live_visible, animate=True)

    def set_live_visible(self, visible: bool, *, animate: bool = True) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=True)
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
            start_tl = self._stream.global_pos()
            self._stream.hide()
            self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=240, easing=QEasingCurve.Type.OutCubic)
            self._transition.play_reveal(
                pixmap,
                pad=self._stream.PAD,
                orb_center_fn=self._orb.orb_global_center,
                orb_start=start_orb,
                orb_end=(tgt_cx, tgt_cy),
                start_top_left=start_tl,
                duration_ms=240,
                on_finished=lambda: (
                    self._stream.show_immediate() if self._live_visible and self._stream.state == "listening" else None,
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

            start_tl = self._stream.global_pos()
            pixmap = self._stream.grab_transparent()
            self._stream.collapse_silent()
            self._stream.hide()
            self._glide_orb_to(tgt_cx, tgt_cy, duration_ms=220, easing=QEasingCurve.Type.InOutCubic)
            self._transition.play_suck_close(
                pixmap,
                pad=self._stream.PAD,
                start_top_left=start_tl,
                orb_center_fn=self._orb.orb_global_center,
                orb_end=(tgt_cx, tgt_cy),
                duration_ms=220,
            )
            self._orb.raise_()

    def show_listening(
        self,
        monitor_rect: tuple[int, int, int, int] | None = None,
        *,
        live_visible: bool = True,
        animate: bool = True,
    ) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=False)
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
        if animate:
            entry_cy = avail_geo.y() - 28
            self._orb.center_on(orb_cx, entry_cy)
            self._orb.start_active()
            self._stream.show_listening(
                orb_cx,
                entry_cy,
                avail_geo,
                all_screens=all_screens,
                show_window=self._live_visible,
                fade=False,
            )
            self._orb.raise_()
            self._start_enter_glide(orb_cx, entry_cy, orb_cy)
        else:
            self._orb.center_on(orb_cx, orb_cy)
            self._orb.start_active()
            self._stream.show_listening(
                orb_cx,
                orb_cy,
                avail_geo,
                all_screens=all_screens,
                show_window=self._live_visible,
                fade=True,
            )
            self._orb.raise_()

    def update_live_audio(self, rms: float, elapsed_s: float) -> None:
        self._orb.set_rms(rms)
        self._stream.update_elapsed(elapsed_s)

    def update_live_spectrum(self, bands: list[float]) -> None:
        self._orb.set_spectrum(bands)

    def update_live_transcript(
        self,
        full_raw: str,
        ticker_tail: str,
        committed_len: int = -1,
    ) -> None:
        self._stream.update_live_transcript(full_raw, ticker_tail, committed_len)

    def show_processing(self, label: str = "Cleaning...") -> None:
        del label
        self._cancel_lifecycle_anim(snap_enter_target=True)
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.start_processing()
        if self._live_visible and self._stream.isVisible():
            start_tl = self._stream.global_pos()
            pixmap = self._stream.grab_transparent()
            orb_cx, orb_cy = self._orb.orb_global_center()
            self._stream.collapse_silent()
            self._stream.set_processing_hidden()
            self._transition.play_suck_close(
                pixmap,
                pad=self._stream.PAD,
                start_top_left=start_tl,
                orb_center_fn=self._orb.orb_global_center,
                orb_end=(orb_cx, orb_cy),
                duration_ms=230,
                on_finished=self._on_processing_suck_finished,
            )
            self._orb.raise_()
        else:
            self._stream.set_processing_hidden()

    def show_confirm_delivery(
        self,
        *,
        final_text: str,
        original_label: str,
        original_alive: bool,
        current_label: str,
        can_paste_original: bool = True,
        can_paste_current: bool = True,
        copied_to_clipboard: bool = False,
    ) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=True)
        self._transition.cancel()
        self._orb_glide_anim.stop()
        # WHY: Sync the stream anchor to the orb's live position before hiding the orb;
        # when live preview is hidden, the stream otherwise stays anchored to the off-screen
        # entry coordinate.
        self._stream.update_anchor(*self._orb.orb_global_center())
        self._orb.stop_active()
        self._stream.show_confirm_delivery(
            final_text=final_text,
            original_label=original_label,
            original_alive=original_alive,
            current_label=current_label,
            can_paste_original=can_paste_original,
            can_paste_current=can_paste_current,
            copied_to_clipboard=copied_to_clipboard,
        )

    def show_status_flash(
        self,
        message: str,
        duration_ms: int = 850,
        monitor_rect: tuple[int, int, int, int] | None = None,
    ) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=False)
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

    def hide(self, *, animate: bool = False) -> None:
        if animate:
            if self._exiting or self._pending_exit_after_suck:
                return
            if self._orb.isVisible():
                if self._transition.isVisible() and self._transition._mode == "suck_close":
                    self._pending_exit_after_suck = True
                    return
                self._start_exit_glide()
                return
        self._cancel_lifecycle_anim(snap_enter_target=False)
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.stop_active()
        self._stream.hide()
        self._host.hide()

    def close(self) -> None:
        self._cancel_lifecycle_anim(snap_enter_target=False)
        self._transition.cancel()
        self._orb_glide_anim.stop()
        self._orb.stop_active()
        self._host.close()
