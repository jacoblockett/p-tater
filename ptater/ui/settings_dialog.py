"""Settings dialog for P-Tater matching the monochrome overlay design system."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

if os.name == "nt":
    import winreg

from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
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

from ptater import __version__, win32_api
from ptater.audio import list_input_devices
from ptater.config import AppConfig, normalize_asr_engine
from ptater.hotkey import (
    MAX_CHORD_KEYS,
    evdev_code_to_key_name,
    format_key_chip,
    join_hotkey_keys,
    normalize_hotkey_mode,
    normalize_win32_vk,
    split_hotkey_keys,
    vk_to_key_name,
)
from ptater.ui.theme import (  # noqa: F401
    BG_ELEVATED,
    BG_HOVER,
    BG_PRESSED,
    BG_SURFACE,
    BORDER_HOVER,
    BORDER_MAIN,
    CARD_BG as _CARD_BG,
    CARD_BORDER as _CARD_BORDER,
    DIVIDER_COLOR,
    ROW_DIVIDER as _ROW_DIVIDER,
    SCROLLBAR_QSS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    _CleanComboBox,
    _HairlineDivider,
    _SectionCard,
    _StepperControl,
    _ToggleSwitch,
    _VectorPillButton,
    _clean_font,
)

_LOG = logging.getLogger("ptater")

RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_APPROVED_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"
RUN_VALUE_NAME = "P-Tater"


def _linux_autostart_file() -> Path:
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    return base / "autostart" / "p-tater.desktop"


def is_windows_startup_disabled_by_os() -> bool:
    """Return True when Windows Startup Apps explicitly disabled the P-Tater Run entry."""
    if sys.platform != "win32":
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, STARTUP_APPROVED_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _reg_type = winreg.QueryValueEx(key, RUN_VALUE_NAME)
        if isinstance(val, (bytes, bytearray)) and len(val) > 0:
            return val[0] not in (0x02, 0x06)
    except OSError:
        return False
    return False


def is_autostart_enabled() -> bool:
    """Return True when OS-level autostart is registered and not disabled by Startup Apps."""
    if sys.platform == "win32":
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_READ) as key:
                val, _reg_type = winreg.QueryValueEx(key, RUN_VALUE_NAME)
            if not isinstance(val, str) or not val.strip():
                return False
        except OSError:
            return False
        return not is_windows_startup_disabled_by_os()
    if sys.platform.startswith("linux"):
        return _linux_autostart_file().is_file()
    return False


def _windows_startup_command(project_root: Path) -> str:
    if getattr(sys, "frozen", False):
        return f'"{Path(sys.executable).resolve()}"'
    exe_path = project_root / "P-Tater.exe"
    if exe_path.is_file():
        return f'"{exe_path}"'
    pyw = Path(sys.executable).with_name("pythonw.exe")
    runner = pyw if pyw.is_file() else Path(sys.executable)
    return f'"{runner}" -m ptater'


def set_autostart(enabled: bool, project_root: Path, *, clear_startup_disabled: bool = False) -> None:
    """Register or remove sign-in autostart for Windows (HKCU Run) or Linux (XDG desktop file)."""
    if sys.platform == "win32":
        cmd = _windows_startup_command(project_root)
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, RUN_VALUE_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, RUN_VALUE_NAME)
                except FileNotFoundError:
                    pass
        if enabled and clear_startup_disabled and is_windows_startup_disabled_by_os():
            with winreg.CreateKeyEx(
                winreg.HKEY_CURRENT_USER, STARTUP_APPROVED_REG_PATH, 0, winreg.KEY_SET_VALUE
            ) as key:
                winreg.SetValueEx(key, RUN_VALUE_NAME, 0, winreg.REG_BINARY, bytes([0x02] + [0x00] * 11))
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


def reconcile_autostart(config: AppConfig, project_root: Path, save_fn=None) -> bool:
    """Repair missing/stale OS startup registration or adopt installer-enabled startup."""
    if config.start_with_windows:
        set_autostart(True, project_root, clear_startup_disabled=False)
        return True
    if is_autostart_enabled():
        config.start_with_windows = True
        if save_fn is not None:
            save_fn(config)
        return True
    return False


set_windows_startup = set_autostart


def _is_win_vk_down(vk: int) -> bool:
    """Query Win32 asynchronous key state to distinguish left and right modifiers reliably."""
    return win32_api.is_vk_down(vk)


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
    name = vk_to_key_name(vk)
    if name is not None:
        return name
    # WHY: Korean 101-key layouts remap RCtrl/RAlt to VK_HANJA/VK_HANGUL and Japanese/UK layouts
    # map CapsLock/Grave to IME or OEM_8 VKs; fall back to scan-code normalization for those.
    norm_vk = normalize_win32_vk(int(vk), int(scan), 0)
    return vk_to_key_name(norm_vk) if norm_vk is not None else None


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
    int(Qt.Key.Key_Backtab): "tab",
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

    def event(self, ev) -> bool:
        if (
            self.hasFocus()
            and ev.type() == QEvent.Type.KeyPress
            and ev.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
        ):
            self.keyPressEvent(ev)
            return True
        return super().event(ev)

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


class SettingsDialog(QDialog):
    """Non-modal monochrome configuration dialog for P-Tater."""

    config_saved = Signal(object)
    capture_active_changed = Signal(bool)
    check_updates_requested = Signal()
    restart_to_update_requested = Signal()
    open_history_requested = Signal()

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
        self._update_ready_version: str | None = None
        self.setWindowTitle(f"P-Tater Settings v{__version__}")
        if icon_path and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(560, 660)
        self.setMinimumSize(520, 500)

        self._build_ui()
        self._apply_styles()
        self._populate()

    def reload_from_config(self, config: AppConfig) -> None:
        """Refresh controls from an updated AppConfig instance when reusing this dialog."""
        self._config = config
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
            {SCROLLBAR_QSS}
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        header = QWidget(self)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 18, 24, 14)
        hl.setSpacing(12)
        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(3)
        title = QLabel("Settings", header)
        title.setFont(_clean_font(13.5, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        title_col.addWidget(title)
        sub = QLabel("Updates, hotkey activation, audio, speech engine, and startup", header)
        sub.setWordWrap(True)
        sub.setFont(_clean_font(9.0))
        sub.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        title_col.addWidget(sub)
        hl.addLayout(title_col, 1)

        self._history_btn = _VectorPillButton(
            "History",
            primary=False,
            height=30,
            font_pt=9.0,
            parent=header,
        )
        self._history_btn.clicked.connect(self.open_history_requested.emit)
        hl.addWidget(self._history_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(header)
        root.addWidget(_HairlineDivider(self))

        # Scrollable cards body
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        body = QWidget(scroll)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(22, 16, 22, 16)
        bl.setSpacing(12)

        # 1. Updates (top for immediate visibility)
        self._updates_card = _SectionCard("Updates", body)
        self._check_updates_btn = _VectorPillButton(
            "Check for Updates",
            primary=False,
            height=30,
            font_pt=9.0,
            parent=self._updates_card,
        )
        self._check_updates_btn.clicked.connect(self._on_check_updates_clicked)
        self._updates_card.add_row(
            "Software Updates",
            self._check_updates_btn,
            f"Current version v{__version__}",
        )
        self._auto_update = _ToggleSwitch(True, self._updates_card)
        self._updates_card.add_row(
            "Automatic Updates",
            self._auto_update,
            "Check and download updates quietly when idle",
        )
        bl.addWidget(self._updates_card)

        # 2. Hotkey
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

        # 3. Audio & Display
        audio_card = _SectionCard("Audio & Display", body)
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
            "Reduces background noise while you speak",
        )

        self._hide_live_transcription = _ToggleSwitch(False, audio_card)
        audio_card.add_row(
            "Hide Live Transcription",
            self._hide_live_transcription,
            "Show only the audio orb while speaking; toggle anytime on hover",
        )
        bl.addWidget(audio_card)

        # 4. Speech Engine & Startup
        self._model_card = _SectionCard("Speech Engine & Startup", body)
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
            "Unload AI Models After Idle",
            self._idle_unload_min,
            "Frees GPU memory automatically when idle or launching games",
        )

        self._preload_whisper = _ToggleSwitch(False, self._model_card)
        self._model_card.add_row(
            "Preload Speech Model at Startup",
            self._preload_whisper,
            "Keeps speech recognition ready immediately at launch",
        )

        self._start_with_windows = _ToggleSwitch(False, self._model_card)
        startup_title = "Start at Windows Startup" if sys.platform == "win32" else "Start at Sign-In"
        startup_hint = (
            "Automatically open P-Tater in the system tray when Windows starts"
            if sys.platform == "win32"
            else "Automatically open P-Tater in the system tray when you sign in"
        )
        self._startup_default_title = startup_title
        self._startup_default_hint = startup_hint
        self._model_card.add_row(startup_title, self._start_with_windows, startup_hint)
        bl.addWidget(self._model_card)

        # 5. Advanced (collapsed by default)
        self._cleanup_card = _SectionCard(
            "Advanced",
            body,
            collapsible=True,
            expanded=False,
            subtitle="Developer cleanup and pause timing overrides",
        )
        self._cleanup_enabled = _ToggleSwitch(True, self._cleanup_card)
        self._cleanup_enabled.toggled.connect(self._apply_cleanup_ui)
        self._cleanup_card.add_row(
            "Verbatim Cleanup",
            self._cleanup_enabled,
            "Removes filler words, stutters, and restores punctuation",
        )

        self._gpu_context_cleanup = _ToggleSwitch(True, self._cleanup_card)
        self._cleanup_card.add_row(
            "AI Context Cleanup",
            self._gpu_context_cleanup,
            "Uses local GPU cleanup when available, or fast CPU cleanup otherwise",
        )

        self._pause_s = _StepperControl(0.30, 3.00, 0.05, decimals=2, suffix=" s", parent=self._cleanup_card)
        self._cleanup_card.add_row("Sentence Pause Cue", self._pause_s)

        self._long_pause_s = _StepperControl(0.80, 6.00, 0.10, decimals=2, suffix=" s", parent=self._cleanup_card)
        self._cleanup_card.add_row("Long Pause Break", self._long_pause_s)
        bl.addWidget(self._cleanup_card)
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

    def _apply_cleanup_ui(self, enabled: bool) -> None:
        on = bool(enabled)
        self._cleanup_card.set_row_enabled(self._gpu_context_cleanup, on)
        self._cleanup_card.set_row_enabled(self._pause_s, on)
        self._cleanup_card.set_row_enabled(self._long_pause_s, on)

    def _on_check_updates_clicked(self) -> None:
        if self._update_ready_version:
            self.restart_to_update_requested.emit()
        else:
            self.check_updates_requested.emit()

    def set_update_status(
        self,
        status_text: str,
        *,
        checking: bool = False,
        ready_version: str | None = None,
    ) -> None:
        """Update the Settings Updates card button and status line."""
        self._updates_card.set_row_text(self._check_updates_btn, "Software Updates", status_text)
        if ready_version:
            self._update_ready_version = ready_version
            self._check_updates_btn.setText("Restart to Update")
            self._check_updates_btn.set_accent(True)
            self._check_updates_btn.setEnabled(True)
        elif checking:
            self._update_ready_version = None
            self._check_updates_btn.setText("Checking...")
            self._check_updates_btn.set_accent(False)
            self._check_updates_btn.setEnabled(False)
        else:
            self._update_ready_version = None
            self._check_updates_btn.setText("Check for Updates")
            self._check_updates_btn.set_accent(False)
            self._check_updates_btn.setEnabled(True)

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
            self._pause_s.setValue(self._config.pause_threshold_s)
            self._long_pause_s.setValue(self._config.long_pause_threshold_s)
            self._apply_cleanup_ui(self._config.cleanup_enabled)
        finally:
            self._populating = False

        self._mic_combo.clear()
        self._mic_combo.addItem("System Default Microphone", None)
        devices = list_input_devices()
        for dev_idx, dev_name in devices:
            self._mic_combo.addItem(f"[{dev_idx}] {dev_name}", dev_name)
        saved_dev = self._config.input_device
        if isinstance(saved_dev, int):
            matched_name = next((name for idx, name in devices if idx == saved_dev), None)
            if matched_name is not None:
                mic_idx = self._mic_combo.findData(matched_name)
                if mic_idx >= 0:
                    self._mic_combo.setCurrentIndex(mic_idx)
        elif isinstance(saved_dev, str) and saved_dev.strip():
            mic_idx = self._mic_combo.findData(saved_dev)
            if mic_idx >= 0:
                self._mic_combo.setCurrentIndex(mic_idx)
            else:
                self._mic_combo.addItem(f"{saved_dev} (Disconnected)", saved_dev)
                self._mic_combo.setCurrentIndex(self._mic_combo.count() - 1)

        noise_idx = self._noise_combo.findData(self._config.noise_suppression)
        self._noise_combo.setCurrentIndex(max(0, noise_idx))

        engine = normalize_asr_engine(self._config.asr_engine)
        eng_idx = self._asr_engine.findData(engine)
        self._asr_engine.setCurrentIndex(max(0, eng_idx))
        self._apply_engine_ui(engine)
        self._idle_unload_min.setValue(self._config.idle_unload_minutes)
        self._whisper_model.setText(self._config.whisper_model)
        self._preload_whisper.setChecked(self._config.preload_whisper)
        self._start_with_windows.setChecked(self._config.start_with_windows)
        if self._config.start_with_windows and is_windows_startup_disabled_by_os():
            self._model_card.set_row_text(
                self._start_with_windows,
                self._startup_default_title,
                "Disabled in Windows Startup Apps; save to re-enable",
            )
        else:
            self._model_card.set_row_text(
                self._start_with_windows,
                self._startup_default_title,
                self._startup_default_hint,
            )
        self._auto_update.setChecked(self._config.auto_update)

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
        pause_s = float(self._pause_s.value())
        long_pause_s = max(round(pause_s + 0.1, 2), float(self._long_pause_s.value()))
        if long_pause_s != float(self._long_pause_s.value()):
            self._long_pause_s.setValue(long_pause_s)
        self._config.pause_threshold_s = pause_s
        self._config.long_pause_threshold_s = long_pause_s
        self._config.asr_engine = normalize_asr_engine(self._asr_engine.currentData())
        self._config.idle_unload_minutes = int(self._idle_unload_min.value())
        self._config.whisper_model = self._whisper_model.text().strip() or "large-v3-turbo"
        self._config.preload_whisper = bool(self._preload_whisper.isChecked())
        self._config.start_with_windows = bool(self._start_with_windows.isChecked())
        self._config.auto_update = bool(self._auto_update.isChecked())

        try:
            set_autostart(
                self._config.start_with_windows,
                self._project_root,
                clear_startup_disabled=True,
            )
        except Exception as exc:
            _LOG.warning("Failed to update startup setting: %s", exc)
            self._config.start_with_windows = not self._config.start_with_windows
            self._start_with_windows.setChecked(self._config.start_with_windows)

        self.config_saved.emit(self._config)
        self.accept()
