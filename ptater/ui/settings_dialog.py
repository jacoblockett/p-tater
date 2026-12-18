"""Settings dialog for P-Tater matching the monochrome overlay design system."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys

if os.name == "nt":
    import winreg

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ptater import __version__
from ptater.audio import list_input_devices
from ptater.config import AppConfig, normalize_asr_engine
from ptater.hotkey import (
    MAX_CHORD_KEYS,
    evdev_code_to_key_name,
    format_key_chip,
    join_hotkey_keys,
    normalize_hotkey_mode,
    split_hotkey_keys,
    vk_to_key_name,
)
from ptater.ui.overlay import (
    BG_ELEVATED,
    BG_HOVER,
    BG_PRESSED,
    BG_SURFACE,
    BORDER_HOVER,
    BORDER_MAIN,
    DIVIDER_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    _clean_font,
    _HairlineDivider,
    _VectorPillButton,
)

RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE_NAME = "P-Tater"

_CARD_BG = "#111111"
_CARD_BORDER = "#222222"
_ROW_DIVIDER = "#1C1C1C"


def _linux_autostart_file() -> Path:
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    return base / "autostart" / "p-tater.desktop"


def set_autostart(enabled: bool, project_root: Path) -> None:
    """Register or remove sign-in autostart for Windows (HKCU Run) or Linux (XDG desktop file)."""
    if sys.platform == "win32":
        if getattr(sys, "frozen", False):
            cmd = f'"{Path(sys.executable)}"'
        else:
            exe_path = project_root / "P-Tater.exe"
            if exe_path.is_file():
                cmd = f'"{exe_path}"'
            else:
                pyw = Path(sys.executable).with_name("pythonw.exe")
                runner = pyw if pyw.is_file() else Path(sys.executable)
                cmd = f'"{runner}" -m ptater'

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, RUN_VALUE_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, RUN_VALUE_NAME)
                except FileNotFoundError:
                    pass
        return

    if sys.platform.startswith("linux"):
        desktop_file = _linux_autostart_file()
        if not enabled:
            desktop_file.unlink(missing_ok=True)
            return

        desktop_file.parent.mkdir(parents=True, exist_ok=True)
        if getattr(sys, "frozen", False):
            exec_cmd = f'"{sys.executable}"' if " " in sys.executable else sys.executable
        else:
            sys_bin = Path("/usr/bin/p-tater")
            local_bin = Path.home() / ".local" / "bin" / "p-tater"
            if sys_bin.is_file():
                exec_cmd = str(sys_bin)
            elif local_bin.is_file():
                exec_cmd = str(local_bin)
            else:
                exec_cmd = f'"{sys.executable}" -m ptater'
        icon_file = project_root / "assets" / "potato.png"
        icon_val = str(icon_file) if icon_file.is_file() else "p-tater"
        desktop_file.write_text(
            "\n".join(
                [
                    "[Desktop Entry]",
                    "Type=Application",
                    "Name=P-Tater",
                    "Comment=Local voice dictation",
                    f"Exec={exec_cmd}",
                    f"Icon={icon_val}",
                    "Terminal=false",
                    "Categories=AudioVideo;Utility;",
                    "X-GNOME-Autostart-enabled=true",
                    "",
                ]
            ),
            encoding="utf-8",
        )


set_windows_startup = set_autostart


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
            self.setChecked(not self._checked)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        radius = rect.height() / 2.0

        if self._checked:
            track_bg = QColor("#EAEAEA") if self._hovered else QColor(TEXT_PRIMARY)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(track_bg)
            p.drawRoundedRect(rect, radius, radius)
            knob_x = float(self.width()) - 19.0
            knob_col = QColor(BG_SURFACE)
        else:
            track_bg = QColor(BG_HOVER) if self._hovered else QColor("#181818")
            track_border = QColor(BORDER_HOVER) if self._hovered else QColor("#303030")
            p.setPen(QPen(track_border, 1.0))
            p.setBrush(track_bg)
            p.drawRoundedRect(rect, radius, radius)
            knob_x = 3.0
            knob_col = QColor("#8E8E8E") if self._hovered else QColor(TEXT_MUTED)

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
        self._font = _clean_font(9.5, QFont.Weight.Medium)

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

        # Crisp 1px vertical dividers inside stepper
        p.fillRect(QRectF(btn_w, 6.0, 1.0, h - 12.0), QColor(DIVIDER_COLOR))
        p.fillRect(QRectF(w - btn_w - 1.0, 6.0, 1.0, h - 12.0), QColor(DIVIDER_COLOR))

        icon_fg = QColor(TEXT_PRIMARY if self._enabled else "#4A4A4A")
        pen = QPen(icon_fg, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)

        cy = h / 2.0
        # Minus icon
        mx = btn_w / 2.0
        p.drawLine(QPointF(mx - 4.0, cy), QPointF(mx + 4.0, cy))
        # Plus icon
        px = w - btn_w / 2.0
        p.drawLine(QPointF(px - 4.0, cy), QPointF(px + 4.0, cy))
        p.drawLine(QPointF(px, cy - 4.0), QPointF(px, cy + 4.0))

        # Center readout
        text_rect = QRectF(btn_w + 4.0, 1.0, w - 2.0 * btn_w - 8.0, h - 2.0)
        p.setFont(self._font)
        p.setPen(QColor(TEXT_PRIMARY if self._enabled else TEXT_MUTED))
        p.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self._formatted_text())


class _CleanComboBox(QComboBox):
    """QComboBox with custom vector chevron painted cleanly inside its monochrome border."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(34)
        self.setFont(_clean_font(9.5))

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


def _is_win_vk_down(vk: int) -> bool:
    """Query Win32 asynchronous key state to distinguish left and right modifiers reliably."""
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


_PAIRED_MODIFIER_MAP: dict[int, tuple[str, int, str, int, bool]] = {
    0x11: ("rctrl", 0xA3, "lctrl", 0xA2, True),
    0x12: ("ralt", 0xA5, "lalt", 0xA4, True),
    0x10: ("rshift", 0xA1, "lshift", 0xA0, False),
}


def _resolve_qt_key_press(
    vk: int,
    scan: int,
    held_keys: list[str],
    is_vk_down=_is_win_vk_down,
) -> str | None:
    """Resolve exact left/right key name on press using Win32 key state + scan code."""
    pair = _PAIRED_MODIFIER_MAP.get(int(vk))
    if pair is not None:
        r_name, r_vk, l_name, l_vk, uses_ext_bit = pair
        r_down = is_vk_down(r_vk)
        l_down = is_vk_down(l_vk)
        if r_down and (r_name not in held_keys or not l_down):
            return r_name
        if l_down:
            return l_name
        if uses_ext_bit:
            return r_name if (scan & 0x100) else l_name
        return r_name if (scan & 0xFF) == 0x36 else l_name

    if vk in (0x5B, 0x5C):
        return "rwin" if vk == 0x5C else "lwin"
    return vk_to_key_name(vk)


def _resolve_qt_key_release(
    vk: int,
    scan: int,
    held_keys: list[str],
    is_vk_down=_is_win_vk_down,
) -> str | None:
    """Resolve exact left/right key name on release based on which side is no longer held."""
    pair = _PAIRED_MODIFIER_MAP.get(int(vk))
    if pair is not None:
        r_name, r_vk, l_name, l_vk, _uses_ext = pair
        if r_name in held_keys and not is_vk_down(r_vk):
            return r_name
        if l_name in held_keys and not is_vk_down(l_vk):
            return l_name
        if r_name in held_keys:
            return r_name
        if l_name in held_keys:
            return l_name
    return _resolve_qt_key_press(vk, scan, held_keys, is_vk_down=is_vk_down)


_QT_KEY_TO_NAME: dict[int, str] = {
    int(Qt.Key.Key_Space): "space",
    int(Qt.Key.Key_Tab): "tab",
    int(Qt.Key.Key_CapsLock): "capslock",
    int(Qt.Key.Key_Return): "enter",
    int(Qt.Key.Key_Enter): "enter",
    int(Qt.Key.Key_Backspace): "backspace",
    int(Qt.Key.Key_Insert): "insert",
    int(Qt.Key.Key_Delete): "delete",
    int(Qt.Key.Key_Home): "home",
    int(Qt.Key.Key_End): "end",
    int(Qt.Key.Key_PageUp): "pageup",
    int(Qt.Key.Key_PageDown): "pagedown",
    int(Qt.Key.Key_Up): "up",
    int(Qt.Key.Key_Down): "down",
    int(Qt.Key.Key_Left): "left",
    int(Qt.Key.Key_Right): "right",
    int(Qt.Key.Key_Print): "printscreen",
    int(Qt.Key.Key_ScrollLock): "scrolllock",
    int(Qt.Key.Key_Pause): "pause",
    int(Qt.Key.Key_QuoteLeft): "grave",
    int(Qt.Key.Key_Minus): "minus",
    int(Qt.Key.Key_Equal): "equal",
    int(Qt.Key.Key_BracketLeft): "lbracket",
    int(Qt.Key.Key_BracketRight): "rbracket",
    int(Qt.Key.Key_Backslash): "backslash",
    int(Qt.Key.Key_Semicolon): "semicolon",
    int(Qt.Key.Key_Apostrophe): "apostrophe",
    int(Qt.Key.Key_Comma): "comma",
    int(Qt.Key.Key_Period): "period",
    int(Qt.Key.Key_Slash): "slash",
    int(Qt.Key.Key_Control): "ctrl",
    int(Qt.Key.Key_Alt): "alt",
    int(Qt.Key.Key_Shift): "shift",
    int(Qt.Key.Key_Super_L): "lwin",
    int(Qt.Key.Key_Super_R): "rwin",
    int(Qt.Key.Key_Meta): "lwin",
    **{(int(Qt.Key.Key_A) + i): chr(ord("a") + i) for i in range(26)},
    **{(int(Qt.Key.Key_0) + i): str(i) for i in range(10)},
    **{(int(Qt.Key.Key_F1) + i): f"f{i + 1}" for i in range(24)},
}


def resolve_linux_qt_key(qt_key: int, native_scan_code: int) -> str | None:
    """Resolve Linux X11/Wayland Qt key events cleanly using XKB evdev scan codes first."""
    if native_scan_code >= 8:
        by_scan = evdev_code_to_key_name(int(native_scan_code) - 8)
        if by_scan is not None:
            return by_scan
    return _QT_KEY_TO_NAME.get(int(qt_key))


class _HotkeyCaptureInput(QWidget):
    """Interactive keycap recorder supporting single-key and ordered up-to-3-key chord capture."""

    hotkey_changed = Signal(str)
    capture_state_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = "double_tap"
        self._keys: list[str] = ["rctrl"]
        self._held_keys: list[str] = []
        self._pre_capture_keys: list[str] = ["rctrl"]
        self._capturing = False
        self._hovered = False
        self._chip_font = _clean_font(9.0, QFont.Weight.DemiBold)
        self._hint_font = _clean_font(8.0)

        self.setFixedHeight(34)
        self.setMinimumWidth(196)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        norm = normalize_hotkey_mode(mode)
        self._mode = norm
        self._held_keys.clear()
        if norm in ("double_tap", "single_key") and len(self._keys) > 1:
            self._keys = self._keys[:1]
        elif len(self._keys) > MAX_CHORD_KEYS:
            self._keys = self._keys[:MAX_CHORD_KEYS]
        self.update()

    def value(self) -> str:
        return join_hotkey_keys(self._keys)

    def set_value(self, spec: str) -> None:
        parsed = split_hotkey_keys(spec)
        if not parsed:
            parsed = ["rctrl"]
        if self._mode in ("double_tap", "single_key"):
            self._keys = parsed[:1]
        else:
            self._keys = parsed[:MAX_CHORD_KEYS]
        self._held_keys.clear()
        self.update()

    def handle_key_press(self, key_name: str) -> None:
        """Record a normalized key press into the active hotkey/chord state machine."""
        k = key_name.strip().lower()
        if not k:
            return
        if not self._held_keys:
            self._keys = [k]
            self._held_keys = [k]
        elif self._mode == "chord":
            if k not in self._held_keys:
                self._held_keys.append(k)
            if k not in self._keys and len(self._keys) < MAX_CHORD_KEYS:
                self._keys.append(k)
        else:
            self._keys = [k]
            self._held_keys = [k]
        self.hotkey_changed.emit(self.value())
        self.update()

    def handle_key_release(self, key_name: str) -> None:
        """Track key releases so the next press after full release overwrites the binding."""
        k = key_name.strip().lower()
        if k in self._held_keys:
            self._held_keys.remove(k)

    def _begin_capture(self) -> None:
        if not self._capturing:
            self._capturing = True
            self._pre_capture_keys = list(self._keys)
            self._held_keys.clear()
            self.capture_state_changed.emit(True)
            self.update()

    def _end_capture(self, restore: bool = False) -> None:
        if restore:
            self._keys = list(self._pre_capture_keys)
            self.hotkey_changed.emit(self.value())
        self._held_keys.clear()
        if self._capturing:
            self._capturing = False
            self.capture_state_changed.emit(False)
            self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._begin_capture()
            event.accept()
            return
        super().mousePressEvent(event)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self._begin_capture()

    def focusOutEvent(self, event) -> None:
        self._end_capture(restore=False)
        super().focusOutEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.isAutoRepeat():
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and not self._held_keys:
            self._end_capture(restore=True)
            self.clearFocus()
            event.accept()
            return
        if os.name == "nt":
            name = _resolve_qt_key_press(
                int(event.nativeVirtualKey() or 0),
                int(event.nativeScanCode() or 0),
                self._held_keys,
            )
        else:
            name = resolve_linux_qt_key(
                int(event.key()),
                int(event.nativeScanCode() or 0),
            )
        if name is not None:
            if not self._capturing:
                self._begin_capture()
            self.handle_key_press(name)
        event.accept()

    def keyReleaseEvent(self, event) -> None:
        if event.isAutoRepeat():
            event.accept()
            return
        if os.name == "nt":
            name = _resolve_qt_key_release(
                int(event.nativeVirtualKey() or 0),
                int(event.nativeScanCode() or 0),
                self._held_keys,
            )
        else:
            name = resolve_linux_qt_key(
                int(event.key()),
                int(event.nativeScanCode() or 0),
            )
        if name is not None:
            self.handle_key_release(name)
        event.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        border = QColor(TEXT_PRIMARY) if self._capturing else QColor(BORDER_HOVER if self._hovered else BORDER_MAIN)
        p.setPen(QPen(border, 1.0))
        p.setBrush(QColor(BG_ELEVATED))
        p.drawRoundedRect(rect, 8.0, 8.0)

        hint_text = ""
        if self._capturing:
            hint_text = "Press..." if self._mode != "chord" else "Up to 3"
        hint_fm = QFontMetrics(self._hint_font)
        hint_w = float(hint_fm.horizontalAdvance(hint_text) + 10) if hint_text else 0.0
        max_chip_right = w - 8.0 - hint_w

        fm = QFontMetrics(self._chip_font)
        plus_fm = QFontMetrics(self._hint_font)
        x = 8.0
        chip_h = 22.0
        chip_y = (h - chip_h) / 2.0

        for idx, k in enumerate(self._keys):
            if idx > 0:
                plus_w = float(plus_fm.horizontalAdvance("+") + 6)
                if x + plus_w > max_chip_right:
                    break
                p.setFont(self._hint_font)
                p.setPen(QColor(TEXT_MUTED))
                p.drawText(QRectF(x, 0.0, plus_w, h), Qt.AlignmentFlag.AlignCenter, "+")
                x += plus_w

            label = format_key_chip(k)
            chip_w = float(max(24, fm.horizontalAdvance(label) + 14))
            if x + chip_w > max_chip_right:
                break
            chip_rect = QRectF(x, chip_y, chip_w, chip_h)
            p.setPen(QPen(QColor("#303030"), 1.0))
            p.setBrush(QColor(BG_HOVER))
            p.drawRoundedRect(chip_rect, 5.0, 5.0)
            p.setFont(self._chip_font)
            p.setPen(QColor(TEXT_PRIMARY))
            p.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, label)
            x += chip_w

        if hint_text:
            p.setFont(self._hint_font)
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(QRectF(w - hint_w - 6.0, 0.0, hint_w, h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, hint_text)


class _SectionCard(QFrame):
    """Grouped monochrome settings card with header and clean hairline-separated rows."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self._row_count = 0
        self._entries: dict[QWidget, tuple[QWidget, QWidget | None, QLabel, QLabel | None]] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(0)

        head = QLabel(title.upper(), self)
        head.setFont(_clean_font(8.0, QFont.Weight.Bold))
        head.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        head.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none; padding-bottom: 8px;")
        outer.addWidget(head)

        self._rows_layout = QVBoxLayout()
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(0)
        outer.addLayout(self._rows_layout)

    def add_row(self, title: str, control: QWidget, hint: str = "") -> None:
        line: QWidget | None = None
        if self._row_count > 0:
            line = QWidget(self)
            line.setFixedHeight(1)
            line.setStyleSheet(f"background-color: {_ROW_DIVIDER}; border: none;")
            self._rows_layout.addWidget(line)

        row = QWidget(self)
        row.setStyleSheet("background: transparent; border: none;")
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 7, 0, 7)
        rl.setSpacing(14)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(2)
        lbl = QLabel(title, row)
        lbl.setFont(_clean_font(9.5, QFont.Weight.Medium))
        lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        left.addWidget(lbl)
        sub: QLabel | None = None
        if hint:
            sub = QLabel(hint, row)
            sub.setWordWrap(True)
            sub.setFont(_clean_font(8.5))
            sub.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
            left.addWidget(sub)
        rl.addLayout(left, 1)

        if not isinstance(control, _ToggleSwitch):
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

    def set_row_text(self, control: QWidget, title: str, hint: str | None = None) -> None:
        entry = self._entries.get(control)
        if entry is None:
            return
        _row, _line, lbl, sub = entry
        lbl.setText(title)
        if hint is not None and sub is not None:
            sub.setText(hint)


class SettingsDialog(QDialog):
    """Non-modal monochrome configuration dialog for P-Tater."""

    config_saved = Signal(object)
    capture_active_changed = Signal(bool)

    def __init__(
        self,
        config: AppConfig,
        project_root: Path,
        icon_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._project_root = project_root
        self._current_mode = normalize_hotkey_mode(config.hotkey_mode)
        self._mode_keys: dict[str, str] = {
            "double_tap": "rctrl",
            "single_key": "f9",
            "chord": "ctrl+alt+space",
        }
        self._mode_keys[self._current_mode] = config.hotkey_key or self._mode_keys[self._current_mode]
        self._populating = False
        self.setWindowTitle(f"P-Tater Settings v{__version__}")
        if icon_path and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(580, 740)
        self.setMinimumSize(520, 520)

        self._build_ui()
        self._apply_styles()
        self._populate()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {BG_SURFACE};
                color: {TEXT_PRIMARY};
            }}
            QFrame#SettingsCard {{
                background-color: {_CARD_BG};
                border: 1px solid {_CARD_BORDER};
                border-radius: 12px;
            }}
            QScrollArea {{
                background-color: {BG_SURFACE};
                border: none;
            }}
            QScrollArea > QWidget > QWidget {{
                background-color: {BG_SURFACE};
            }}
            QLineEdit, QComboBox {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                border-radius: 8px;
                padding: 4px 10px;
            }}
            QComboBox QLineEdit {{
                background: transparent;
                border: none;
                padding: 0px;
                margin: 0px;
            }}
            QLineEdit:focus, QComboBox:focus {{
                border-color: {BORDER_HOVER};
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 28px;
                border: none;
                background: transparent;
            }}
            QComboBox::down-arrow {{
                image: none;
                width: 0px;
                height: 0px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                selection-background-color: {BG_HOVER};
                selection-color: {TEXT_PRIMARY};
                padding: 4px;
                outline: 0;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 6px;
                margin: 4px 0px;
            }}
            QScrollBar::handle:vertical {{
                background: rgba(213, 213, 213, 45);
                border-radius: 3px;
                min-height: 24px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: transparent;
                height: 0px;
            }}
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        header = QWidget(self)
        hl = QVBoxLayout(header)
        hl.setContentsMargins(24, 18, 24, 14)
        hl.setSpacing(3)
        title = QLabel("Settings", header)
        title.setFont(_clean_font(13.5, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        hl.addWidget(title)
        sub = QLabel("Hotkey activation, audio cleanup, speech engine, and startup behavior", header)
        sub.setFont(_clean_font(9.0))
        sub.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        hl.addWidget(sub)
        root.addWidget(header)
        root.addWidget(_HairlineDivider(self))

        # Scrollable cards body
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        body = QWidget(scroll)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(22, 16, 22, 16)
        bl.setSpacing(12)

        # 1. Hotkey
        self._hotkey_card = _SectionCard("Hotkey", body)
        self._hotkey_mode = _CleanComboBox(self._hotkey_card)
        self._hotkey_mode.addItem("Double Tap", "double_tap")
        self._hotkey_mode.addItem("Single Key", "single_key")
        self._hotkey_mode.addItem("Chord", "chord")
        self._hotkey_mode.currentIndexChanged.connect(self._on_mode_changed)
        self._hotkey_card.add_row("Activation Mode", self._hotkey_mode)

        self._hotkey_input = _HotkeyCaptureInput(self._hotkey_card)
        self._hotkey_input.capture_state_changed.connect(self.capture_active_changed.emit)
        self._hotkey_card.add_row(
            "Key",
            self._hotkey_input,
            "Click and press any single key",
        )

        self._double_tap_ms = _StepperControl(
            180, 900, 20, decimals=0, suffix=" ms", parent=self._hotkey_card
        )
        self._hotkey_card.add_row("Double-Tap Window", self._double_tap_ms, "Maximum gap between taps")
        bl.addWidget(self._hotkey_card)

        # 2. Audio & Noise Cancellation
        audio_card = _SectionCard("Audio & Noise Cancellation", body)
        self._mic_combo = _CleanComboBox(audio_card)
        audio_card.add_row("Microphone", self._mic_combo)

        self._noise_combo = _CleanComboBox(audio_card)
        self._noise_combo.addItem("Off", "off")
        self._noise_combo.addItem("Low", "low")
        self._noise_combo.addItem("Medium (Recommended)", "medium")
        self._noise_combo.addItem("High", "high")
        audio_card.add_row(
            "Noise Cancellation",
            self._noise_combo,
            "Local DeepFilterNet3 CPU speech isolation",
        )
        bl.addWidget(audio_card)

        # 3. Cleanup & Timing
        cleanup_card = _SectionCard("Cleanup & Timing", body)
        self._cleanup_enabled = _ToggleSwitch(True, cleanup_card)
        cleanup_card.add_row(
            "Stage 2 Verbatim Cleanup",
            self._cleanup_enabled,
            "Removes filler words and tightens pause punctuation via spaCy",
        )

        self._gpu_context_cleanup = _ToggleSwitch(True, cleanup_card)
        cleanup_card.add_row(
            "Context Cleanup",
            self._gpu_context_cleanup,
            'Uses "S1-mini" by "Superwhisper" and Qwen2.5-14B on 16GB+ GPUs',
        )

        self._hide_live_transcription = _ToggleSwitch(False, cleanup_card)
        cleanup_card.add_row(
            "Hide Live Transcription",
            self._hide_live_transcription,
            "Show only the audio orb while speaking; toggle anytime from orb hover",
        )

        self._pause_s = _StepperControl(0.30, 3.00, 0.05, decimals=2, suffix=" s", parent=cleanup_card)
        cleanup_card.add_row("Sentence Pause Cue", self._pause_s)

        self._long_pause_s = _StepperControl(0.80, 6.00, 0.10, decimals=2, suffix=" s", parent=cleanup_card)
        cleanup_card.add_row("Long Pause Break", self._long_pause_s)
        bl.addWidget(cleanup_card)

        # 4. Model & Startup
        self._model_card = _SectionCard("Model & Startup", body)
        self._asr_engine = _CleanComboBox(self._model_card)
        self._asr_engine.addItem("Parakeet TDT 0.6B (Fast, English)", "parakeet")
        self._asr_engine.addItem("Whisper (Multilingual)", "whisper")
        self._asr_engine.currentIndexChanged.connect(self._on_asr_engine_changed)
        self._model_card.add_row(
            "Speech Engine",
            self._asr_engine,
            "Parakeet is recommended for fast English dictation",
        )

        self._whisper_model = QLineEdit(self._model_card)
        self._whisper_model.setFixedHeight(34)
        self._whisper_model.setFont(_clean_font(9.5))
        self._model_card.add_row("Whisper Model", self._whisper_model)

        self._idle_unload_min = _StepperControl(
            0, 120, 5, decimals=0, suffix=" min", zero_label="Keep loaded", parent=self._model_card
        )
        self._model_card.add_row(
            "Unload Memory After Idle",
            self._idle_unload_min,
            "Frees GPU model memory automatically when idle or launching games",
        )

        self._preload_whisper = _ToggleSwitch(False, self._model_card)
        self._model_card.add_row(
            "Preload Speech Model at Startup",
            self._preload_whisper,
            "Off keeps 0 GB VRAM when idle and loads lazily on hotkey",
        )

        self._start_with_windows = _ToggleSwitch(False, self._model_card)
        self._model_card.add_row("Launch at Sign-In", self._start_with_windows)
        bl.addWidget(self._model_card)
        bl.addStretch(1)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Sticky footer bar
        root.addWidget(_HairlineDivider(self))
        footer = QWidget(self)
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(24, 12, 24, 14)
        fl.setSpacing(10)
        fl.addStretch(1)

        cancel_btn = _VectorPillButton("Cancel", primary=False, height=32, font_pt=9.5, parent=footer)
        cancel_btn.clicked.connect(self.reject)
        fl.addWidget(cancel_btn)

        save_btn = _VectorPillButton("Save Changes", primary=True, height=32, font_pt=9.5, parent=footer)
        save_btn.clicked.connect(self._on_save)
        fl.addWidget(save_btn)
        root.addWidget(footer)

    def hideEvent(self, event) -> None:
        self.capture_active_changed.emit(False)
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self.capture_active_changed.emit(False)
        super().closeEvent(event)

    def _apply_mode_ui(self, mode: str) -> None:
        norm = normalize_hotkey_mode(mode)
        self._hotkey_card.set_row_visible(self._double_tap_ms, norm == "double_tap")
        if norm == "chord":
            self._hotkey_card.set_row_text(
                self._hotkey_input,
                "Key Combination",
                "Click and press up to 3 keys in order",
            )
        else:
            self._hotkey_card.set_row_text(
                self._hotkey_input,
                "Key",
                "Click and press any single key",
            )

    def _apply_engine_ui(self, engine: str) -> None:
        is_whisper = normalize_asr_engine(engine) == "whisper"
        self._model_card.set_row_visible(self._whisper_model, is_whisper)

    def _on_asr_engine_changed(self) -> None:
        if self._populating:
            return
        engine = normalize_asr_engine(self._asr_engine.currentData())
        self._apply_engine_ui(engine)

    def _on_mode_changed(self) -> None:
        if self._populating:
            return
        new_mode = normalize_hotkey_mode(str(self._hotkey_mode.currentData() or "double_tap"))
        self._mode_keys[self._current_mode] = self._hotkey_input.value() or self._mode_keys.get(self._current_mode, "rctrl")
        self._current_mode = new_mode
        self._hotkey_input.set_mode(new_mode)
        self._hotkey_input.set_value(self._mode_keys.get(new_mode, "rctrl"))
        self._apply_mode_ui(new_mode)

    def _populate(self) -> None:
        self._populating = True
        try:
            norm_mode = normalize_hotkey_mode(self._config.hotkey_mode)
            self._current_mode = norm_mode
            self._mode_keys[norm_mode] = self._config.hotkey_key or self._mode_keys.get(norm_mode, "rctrl")
            idx = self._hotkey_mode.findData(norm_mode)
            self._hotkey_mode.setCurrentIndex(max(0, idx))
            self._hotkey_input.set_mode(norm_mode)
            self._hotkey_input.set_value(self._mode_keys[norm_mode])
            self._apply_mode_ui(norm_mode)
            self._double_tap_ms.setValue(self._config.double_tap_ms)
            self._cleanup_enabled.setChecked(self._config.cleanup_enabled)
            self._gpu_context_cleanup.setChecked(self._config.gpu_context_cleanup)
            self._hide_live_transcription.setChecked(self._config.hide_live_transcription)
        finally:
            self._populating = False

        self._mic_combo.clear()
        self._mic_combo.addItem("System Default Microphone", None)
        for dev_idx, dev_name in list_input_devices():
            self._mic_combo.addItem(f"[{dev_idx}] {dev_name}", dev_idx)
        if self._config.input_device is not None:
            mic_idx = self._mic_combo.findData(self._config.input_device)
            if mic_idx >= 0:
                self._mic_combo.setCurrentIndex(mic_idx)

        noise_idx = self._noise_combo.findData(self._config.noise_suppression)
        self._noise_combo.setCurrentIndex(max(0, noise_idx))

        self._pause_s.setValue(self._config.pause_threshold_s)
        self._long_pause_s.setValue(self._config.long_pause_threshold_s)
        engine = normalize_asr_engine(self._config.asr_engine)
        eng_idx = self._asr_engine.findData(engine)
        self._asr_engine.setCurrentIndex(max(0, eng_idx))
        self._apply_engine_ui(engine)
        self._idle_unload_min.setValue(self._config.idle_unload_minutes)
        self._whisper_model.setText(self._config.whisper_model)
        self._preload_whisper.setChecked(self._config.preload_whisper)
        self._start_with_windows.setChecked(self._config.start_with_windows)

    def _on_save(self) -> None:
        self.capture_active_changed.emit(False)
        mode = normalize_hotkey_mode(str(self._hotkey_mode.currentData() or "double_tap"))
        self._config.hotkey_mode = mode
        self._config.hotkey_key = self._hotkey_input.value() or "rctrl"
        self._config.double_tap_ms = int(self._double_tap_ms.value())
        self._config.cleanup_enabled = bool(self._cleanup_enabled.isChecked())
        self._config.gpu_context_cleanup = bool(self._gpu_context_cleanup.isChecked())
        self._config.hide_live_transcription = bool(self._hide_live_transcription.isChecked())
        self._config.input_device = self._mic_combo.currentData()
        self._config.noise_suppression = str(self._noise_combo.currentData() or "medium")
        self._config.pause_threshold_s = float(self._pause_s.value())
        self._config.long_pause_threshold_s = float(self._long_pause_s.value())
        self._config.asr_engine = normalize_asr_engine(self._asr_engine.currentData())
        self._config.idle_unload_minutes = int(self._idle_unload_min.value())
        self._config.whisper_model = self._whisper_model.text().strip() or "large-v3-turbo"
        self._config.preload_whisper = bool(self._preload_whisper.isChecked())
        self._config.start_with_windows = bool(self._start_with_windows.isChecked())

        try:
            set_autostart(self._config.start_with_windows, self._project_root)
        except Exception:
            pass

        self.config_saved.emit(self._config)
        self.accept()
