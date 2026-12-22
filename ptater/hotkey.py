"""Global hotkey detection (double-tap modifier and chord modes) for Windows and Linux."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from typing import Callable

from ptater.win32_api import is_vk_down as _win_is_vk_down

HOTKEY_MODES = ("double_tap", "single_key", "chord")
MAX_CHORD_KEYS = 3

VK_CODE_MAP: dict[str, int] = {
    "rctrl": 0xA3,
    "lctrl": 0xA2,
    "ralt": 0xA5,
    "lalt": 0xA4,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "ctrl": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "space": 0x20,
    "tab": 0x09,
    "capslock": 0x14,
    "enter": 0x0D,
    "backspace": 0x08,
    "insert": 0x2D,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "printscreen": 0x2C,
    "scrolllock": 0x91,
    "pause": 0x13,
    "grave": 0xC0,
    "minus": 0xBD,
    "equal": 0xBB,
    "lbracket": 0xDB,
    "rbracket": 0xDD,
    "backslash": 0xDC,
    "semicolon": 0xBA,
    "apostrophe": 0xDE,
    "comma": 0xBC,
    "period": 0xBE,
    "slash": 0xBF,
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
    **{f"num{i}": 0x60 + i for i in range(10)},
}

_VK_TO_NAME: dict[int, str] = {
    0xA3: "rctrl",
    0xA2: "lctrl",
    0xA5: "ralt",
    0xA4: "lalt",
    0xA0: "lshift",
    0xA1: "rshift",
    0x11: "ctrl",
    0x12: "alt",
    0x10: "shift",
    0x5B: "lwin",
    0x5C: "rwin",
    0x20: "space",
    0x09: "tab",
    0x14: "capslock",
    0x0D: "enter",
    0x08: "backspace",
    0x2D: "insert",
    0x2E: "delete",
    0x24: "home",
    0x23: "end",
    0x21: "pageup",
    0x22: "pagedown",
    0x26: "up",
    0x28: "down",
    0x25: "left",
    0x27: "right",
    0x2C: "printscreen",
    0x91: "scrolllock",
    0x13: "pause",
    0xC0: "grave",
    0xBD: "minus",
    0xBB: "equal",
    0xDB: "lbracket",
    0xDD: "rbracket",
    0xDC: "backslash",
    0xBA: "semicolon",
    0xDE: "apostrophe",
    0xBC: "comma",
    0xBE: "period",
    0xBF: "slash",
    **{0x6F + i: f"f{i}" for i in range(1, 25)},
    **{0x60 + i: f"num{i}" for i in range(10)},
    **{ord(c): c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{ord(c): c for c in "0123456789"},
}

_CHIP_LABELS: dict[str, str] = {
    "rctrl": "RCtrl",
    "lctrl": "LCtrl",
    "ctrl": "Ctrl",
    "ralt": "RAlt",
    "lalt": "LAlt",
    "alt": "Alt",
    "rshift": "RShift",
    "lshift": "LShift",
    "shift": "Shift",
    "rwin": "RWin",
    "lwin": "LWin",
    "win": "Win",
    "capslock": "CapsLock",
    "printscreen": "PrtSc",
    "scrolllock": "ScrollLock",
    "pageup": "PgUp",
    "pagedown": "PgDn",
    "grave": "`",
    "minus": "-",
    "equal": "=",
    "lbracket": "[",
    "rbracket": "]",
    "backslash": "\\",
    "semicolon": ";",
    "apostrophe": "'",
    "comma": ",",
    "period": ".",
    "slash": "/",
}

MODIFIER_ALIAS_GROUPS: dict[str, tuple[int, ...]] = {
    "ctrl": (0xA2, 0xA3, 0x11),
    "alt": (0xA4, 0xA5, 0x12),
    "shift": (0xA0, 0xA1, 0x10),
    "win": (0x5B, 0x5C),
}

# Standard Linux input-event-codes.h keycodes mapped to canonical Win32 VK codes.
EVDEV_KEY_TO_VK: dict[int, int] = {
    29: 0xA2,    # KEY_LEFTCTRL
    97: 0xA3,    # KEY_RIGHTCTRL
    56: 0xA4,    # KEY_LEFTALT
    100: 0xA5,   # KEY_RIGHTALT
    42: 0xA0,    # KEY_LEFTSHIFT
    54: 0xA1,    # KEY_RIGHTSHIFT
    125: 0x5B,   # KEY_LEFTMETA
    126: 0x5C,   # KEY_RIGHTMETA
    57: 0x20,    # KEY_SPACE
    15: 0x09,    # KEY_TAB
    58: 0x14,    # KEY_CAPSLOCK
    28: 0x0D,    # KEY_ENTER
    14: 0x08,    # KEY_BACKSPACE
    110: 0x2D,   # KEY_INSERT
    111: 0x2E,   # KEY_DELETE
    102: 0x24,   # KEY_HOME
    107: 0x23,   # KEY_END
    104: 0x21,   # KEY_PAGEUP
    109: 0x22,   # KEY_PAGEDOWN
    103: 0x26,   # KEY_UP
    108: 0x28,   # KEY_DOWN
    105: 0x25,   # KEY_LEFT
    106: 0x27,   # KEY_RIGHT
    99: 0x2C,    # KEY_SYSRQ
    70: 0x91,    # KEY_SCROLLLOCK
    119: 0x13,   # KEY_PAUSE
    41: 0xC0,    # KEY_GRAVE
    12: 0xBD,    # KEY_MINUS
    13: 0xBB,    # KEY_EQUAL
    26: 0xDB,    # KEY_LEFTBRACE
    27: 0xDD,    # KEY_RIGHTBRACE
    43: 0xDC,    # KEY_BACKSLASH
    39: 0xBA,    # KEY_SEMICOLON
    40: 0xDE,    # KEY_APOSTROPHE
    51: 0xBC,    # KEY_COMMA
    52: 0xBE,    # KEY_DOT
    53: 0xBF,    # KEY_SLASH
    **{(2 + idx): ord(str(idx + 1)) for idx in range(9)},
    11: ord("0"),
    **{code: ord(ch) for code, ch in zip(range(16, 26), "QWERTYUIOP")},
    **{code: ord(ch) for code, ch in zip(range(30, 39), "ASDFGHJKL")},
    **{code: ord(ch) for code, ch in zip(range(44, 51), "ZXCVBNM")},
    **{(59 + idx): (0x70 + idx) for idx in range(10)},
    87: 0x7A,    # KEY_F11
    88: 0x7B,    # KEY_F12
    **{(183 + idx): (0x7C + idx) for idx in range(12)},
    82: 0x60,    # KEY_KP0
    79: 0x61,    # KEY_KP1
    80: 0x62,    # KEY_KP2
    81: 0x63,    # KEY_KP3
    75: 0x64,    # KEY_KP4
    76: 0x65,    # KEY_KP5
    77: 0x66,    # KEY_KP6
    71: 0x67,    # KEY_KP7
    72: 0x68,    # KEY_KP8
    73: 0x69,    # KEY_KP9
}


def evdev_code_to_vk(code: int) -> int | None:
    """Convert a Linux evdev keycode to P-Tater's canonical virtual key code."""
    return EVDEV_KEY_TO_VK.get(int(code))


def evdev_code_to_key_name(code: int) -> str | None:
    """Convert a Linux evdev keycode directly to P-Tater's canonical lowercase key name."""
    vk = evdev_code_to_vk(code)
    return _VK_TO_NAME.get(vk) if vk is not None else None


# Canonical PS/2 Set 1 (scan_code, extended) -> Win32 VK table matching kbdus.dll.
# Used as a fallback when an IME or layout maps a standard physical key to an unmapped/IME VK.
# Dedicated CJK scan codes (0xF1, 0xF2, 0x70, 0x79, 0x7B) and non-extended numpad codes (0x47..0x53)
# are intentionally excluded so native CJK keys and NumLock keep working untouched.
_WIN_SCAN_TO_VK: dict[tuple[int, bool], int] = {
    # Modifiers & controls
    (0x1D, False): 0xA2,  # lctrl
    (0x1D, True): 0xA3,   # rctrl
    (0x38, False): 0xA4,  # lalt
    (0x38, True): 0xA5,   # ralt
    (0x2A, False): 0xA0,  # lshift
    (0x36, False): 0xA1,  # rshift
    (0x36, True): 0xA1,   # rshift (some drivers/Qt report extended bit)
    (0x5B, True): 0x5B,   # lwin
    (0x5C, True): 0x5C,   # rwin
    (0x3A, False): 0x14,  # capslock
    (0x39, False): 0x20,  # space
    (0x0F, False): 0x09,  # tab
    (0x1C, False): 0x0D,  # enter
    (0x1C, True): 0x0D,   # numpad enter
    (0x0E, False): 0x08,  # backspace
    (0x46, False): 0x91,  # scrolllock
    (0x37, True): 0x2C,   # printscreen
    (0x54, False): 0x2C,  # printscreen (SysRq)
    # Extended navigation keys (E0 only so non-extended numpad keys respect NumLock)
    (0x52, True): 0x2D,   # insert
    (0x53, True): 0x2E,   # delete
    (0x47, True): 0x24,   # home
    (0x4F, True): 0x23,   # end
    (0x49, True): 0x21,   # pageup
    (0x51, True): 0x22,   # pagedown
    (0x48, True): 0x26,   # up
    (0x50, True): 0x28,   # down
    (0x4B, True): 0x25,   # left
    (0x4D, True): 0x27,   # right
    # Function keys F1-F24
    (0x3B, False): 0x70,  # f1
    (0x3C, False): 0x71,  # f2
    (0x3D, False): 0x72,  # f3
    (0x3E, False): 0x73,  # f4
    (0x3F, False): 0x74,  # f5
    (0x40, False): 0x75,  # f6
    (0x41, False): 0x76,  # f7
    (0x42, False): 0x77,  # f8
    (0x43, False): 0x78,  # f9
    (0x44, False): 0x79,  # f10
    (0x57, False): 0x7A,  # f11
    (0x58, False): 0x7B,  # f12
    (0x64, False): 0x7C,  # f13
    (0x65, False): 0x7D,  # f14
    (0x66, False): 0x7E,  # f15
    (0x67, False): 0x7F,  # f16
    (0x68, False): 0x80,  # f17
    (0x69, False): 0x81,  # f18
    (0x6A, False): 0x82,  # f19
    (0x6B, False): 0x83,  # f20
    (0x6C, False): 0x84,  # f21
    (0x6D, False): 0x85,  # f22
    (0x6E, False): 0x86,  # f23
    (0x76, False): 0x87,  # f24
    # Main-block digits
    (0x02, False): 0x31,  # 1
    (0x03, False): 0x32,  # 2
    (0x04, False): 0x33,  # 3
    (0x05, False): 0x34,  # 4
    (0x06, False): 0x35,  # 5
    (0x07, False): 0x36,  # 6
    (0x08, False): 0x37,  # 7
    (0x09, False): 0x38,  # 8
    (0x0A, False): 0x39,  # 9
    (0x0B, False): 0x30,  # 0
    # Main-block letters
    (0x10, False): 0x51,  # q
    (0x11, False): 0x57,  # w
    (0x12, False): 0x45,  # e
    (0x13, False): 0x52,  # r
    (0x14, False): 0x54,  # t
    (0x15, False): 0x59,  # y
    (0x16, False): 0x55,  # u
    (0x17, False): 0x49,  # i
    (0x18, False): 0x4F,  # o
    (0x19, False): 0x50,  # p
    (0x1E, False): 0x41,  # a
    (0x1F, False): 0x53,  # s
    (0x20, False): 0x44,  # d
    (0x21, False): 0x46,  # f
    (0x22, False): 0x47,  # g
    (0x23, False): 0x48,  # h
    (0x24, False): 0x4A,  # j
    (0x25, False): 0x4B,  # k
    (0x26, False): 0x4C,  # l
    (0x2C, False): 0x5A,  # z
    (0x2D, False): 0x58,  # x
    (0x2E, False): 0x43,  # c
    (0x2F, False): 0x56,  # v
    (0x30, False): 0x42,  # b
    (0x31, False): 0x4E,  # n
    (0x32, False): 0x4D,  # m
    # OEM punctuation
    (0x29, False): 0xC0,  # grave
    (0x0C, False): 0xBD,  # minus
    (0x0D, False): 0xBB,  # equal
    (0x1A, False): 0xDB,  # lbracket
    (0x1B, False): 0xDD,  # rbracket
    (0x2B, False): 0xDC,  # backslash
    (0x27, False): 0xBA,  # semicolon
    (0x28, False): 0xDE,  # apostrophe
    (0x33, False): 0xBC,  # comma
    (0x34, False): 0xBE,  # period
    (0x35, False): 0xBF,  # slash
}


def normalize_win32_vk(vk_code: int, scan_code: int = 0, flags: int = 0) -> int | None:
    """Normalize a Win32 keyboard event VK using physical scan code when layout/IME remaps it."""
    # WHY: Windows IME/layout drivers remap standard physical keys to IME VKs (e.g. Korean
    # 101-key Type 1/2 maps E0+1D/E0+38 to VK_HANJA/VK_HANGUL, Japanese 106/109 maps CapsLock/
    # Grave to 0xF0/0xF3/0xF4, UK maps Grave to VK_OEM_8) and synthesize AltGr LCtrl (0x21D).
    # Only normalize unmapped/IME VKs and generic modifiers so Latin layouts (AZERTY/QWERTZ/
    # Dvorak/Colemak), native Korean 103/106 Hanja/Hangul (0xF1/0xF2), NumLock, and VK remappers
    # keep their intended virtual key semantics.
    vk = int(vk_code)
    sc_full = int(scan_code)
    sc = sc_full & 0xFF
    extended = bool(int(flags) & 0x01) or bool(sc_full & 0x100)

    if vk == 0xA2 and sc_full == 0x21D:
        return None
    if vk == 0x11:
        if sc == 0x1D:
            return 0xA3 if extended else 0xA2
        return vk
    if vk == 0x12:
        if sc == 0x38:
            return 0xA5 if extended else 0xA4
        return vk
    if vk == 0x10:
        if sc == 0x36:
            return 0xA1
        if sc == 0x2A:
            return 0xA0
        return vk
    if vk in _VK_TO_NAME:
        return vk
    if vk in (0x15, 0x19):
        if sc == 0x1D:
            return 0xA3
        if sc == 0x38:
            return 0xA5
        return vk
    if sc:
        mapped = _WIN_SCAN_TO_VK.get((sc, extended))
        if mapped is not None:
            return mapped
    return vk


def normalize_hotkey_mode(mode: str | None) -> str:
    """Normalize activation mode string to double_tap, single_key, or chord."""
    if not isinstance(mode, str):
        return "double_tap"
    cleaned = mode.strip().lower()
    return cleaned if cleaned in HOTKEY_MODES else "double_tap"


def split_hotkey_keys(spec: str) -> list[str]:
    """Split a hotkey string such as 'lctrl+lalt+space' into normalized key names."""
    return [part.strip().lower() for part in str(spec or "").split("+") if part.strip()]


def join_hotkey_keys(keys: list[str]) -> str:
    """Join canonical key names cleanly with '+' separators."""
    return "+".join(k.strip().lower() for k in keys if k.strip())


def vk_to_key_name(vk: int) -> str | None:
    """Map a Win32 virtual key code back to P-Tater's canonical lowercase key name."""
    return _VK_TO_NAME.get(int(vk))


def format_key_chip(name: str) -> str:
    """Return a clean human-readable keycap label for a canonical key name."""
    key = name.strip().lower()
    if not key:
        return ""
    if key in _CHIP_LABELS:
        return _CHIP_LABELS[key]
    if key.startswith("f") and key[1:].isdigit():
        return key.upper()
    if key.startswith("num") and key[3:].isdigit():
        return f"Num {key[3:]}"
    if len(key) == 1:
        return key.upper()
    return key.capitalize()


def format_hotkey_display(hotkey_mode: str, hotkey_key: str) -> str:
    """Format a user-friendly summary of the configured activation mode and keys."""
    mode = normalize_hotkey_mode(hotkey_mode)
    keys = split_hotkey_keys(hotkey_key)
    if not keys:
        keys = ["rctrl"]
    if mode in ("double_tap", "single_key"):
        chips = format_key_chip(keys[0])
        return f"Double-tap {chips}" if mode == "double_tap" else chips
    return " + ".join(format_key_chip(k) for k in keys[:MAX_CHORD_KEYS])


def resolve_vk(name: str) -> int:
    key = name.strip().lower()
    if key in VK_CODE_MAP:
        return VK_CODE_MAP[key]
    if len(key) == 1 and ("a" <= key <= "z" or "0" <= key <= "9"):
        return ord(key.upper())
    raise ValueError(f"Unsupported key name: {name!r}")


class DoubleTapDetector:
    """Pure state machine for double-tap detection without false positives on shortcuts.

    Triggers only on:
      tap1-down -> tap1-up (< max_hold_ms) -> tap2-down -> tap2-up (< max_hold_ms)
    within threshold_ms, with zero intervening non-target key presses.
    """

    def __init__(
        self,
        target_vk: int,
        threshold_ms: int = 380,
        max_hold_ms: int = 300,
    ) -> None:
        self.target_vk = target_vk
        self.threshold_s = threshold_ms / 1000.0
        self.max_hold_s = max_hold_ms / 1000.0
        self._state = "IDLE"
        self._tap_down_ts = 0.0
        self._first_up_ts = 0.0
        self._dirty = False

    def reset(self) -> None:
        self._state = "IDLE"
        self._dirty = False

    def process_event(self, vk: int, is_down: bool, now_s: float) -> bool:
        if vk != self.target_vk:
            if is_down and self._state != "IDLE":
                self._dirty = True
                if self._state == "FIRST_UP":
                    self._state = "IDLE"
            return False

        if is_down:
            if self._state == "IDLE":
                self._state = "FIRST_DOWN"
                self._tap_down_ts = now_s
                self._dirty = False
            elif self._state == "FIRST_UP":
                if (now_s - self._first_up_ts) <= self.threshold_s:
                    self._state = "SECOND_DOWN"
                    self._tap_down_ts = now_s
                    self._dirty = False
                else:
                    self._state = "FIRST_DOWN"
                    self._tap_down_ts = now_s
                    self._dirty = False
            return False

        if self._state == "FIRST_DOWN":
            hold = now_s - self._tap_down_ts
            if not self._dirty and hold <= self.max_hold_s:
                self._state = "FIRST_UP"
                self._first_up_ts = now_s
            else:
                self._state = "IDLE"
            self._dirty = False
            return False

        if self._state == "SECOND_DOWN":
            hold = now_s - self._tap_down_ts
            total_gap = now_s - self._first_up_ts
            triggered = (
                not self._dirty
                and hold <= self.max_hold_s
                and total_gap <= (self.threshold_s + self.max_hold_s)
            )
            self._state = "IDLE"
            self._dirty = False
            return triggered

        return False


class ChordDetector:
    """Pure state machine for modifier + key chord (or single dedicated key) detection."""

    def __init__(
        self,
        chord_spec: str,
        *,
        is_vk_down_fn: Callable[[int], bool] | None = None,
    ) -> None:
        parts = [p.strip().lower() for p in chord_spec.split("+") if p.strip()]
        if not parts:
            raise ValueError("Empty chord specification")
        self.main_vk = resolve_vk(parts[-1])
        self.required_groups: list[tuple[int, ...]] = []
        for mod in parts[:-1]:
            if mod in MODIFIER_ALIAS_GROUPS:
                self.required_groups.append(MODIFIER_ALIAS_GROUPS[mod])
            else:
                self.required_groups.append((resolve_vk(mod),))
        self._pressed_vks: dict[int, float] = {}
        self._fired_for_hold = False
        self._is_vk_down_fn = is_vk_down_fn

    def reset(self) -> None:
        self._pressed_vks.clear()
        self._fired_for_hold = False

    def _prune_stale(self, now_s: float) -> None:
        if now_s > 0.0:
            stale = [vk for vk, ts in self._pressed_vks.items() if ts > 0.0 and (now_s - ts) > 12.0]
            for vk in stale:
                self._pressed_vks.pop(vk, None)
        if self._is_vk_down_fn is not None:
            dead = [vk for vk in self._pressed_vks if not self._is_vk_down_fn(vk)]
            for vk in dead:
                self._pressed_vks.pop(vk, None)

    def process_event(self, vk: int, is_down: bool, now_s: float = 0.0) -> bool:
        if is_down:
            self._prune_stale(now_s)
            already_down = vk in self._pressed_vks
            self._pressed_vks[vk] = now_s
            if vk == self.main_vk and not already_down and not self._fired_for_hold:
                if all(any(m in self._pressed_vks for m in grp) for grp in self.required_groups):
                    self._fired_for_hold = True
                    return True
            return False

        self._pressed_vks.pop(vk, None)
        if vk == self.main_vk:
            self._fired_for_hold = False
        return False


def build_detector(
    hotkey_mode: str,
    hotkey_key: str,
    double_tap_ms: int = 380,
    *,
    is_vk_down_fn: Callable[[int], bool] | None = None,
):
    mode = normalize_hotkey_mode(hotkey_mode)
    keys = split_hotkey_keys(hotkey_key) or ["rctrl"]
    if mode == "double_tap":
        return DoubleTapDetector(resolve_vk(keys[0]), threshold_ms=double_tap_ms)
    if mode == "single_key":
        return ChordDetector(keys[0], is_vk_down_fn=is_vk_down_fn)
    return ChordDetector(join_hotkey_keys(keys[:MAX_CHORD_KEYS]), is_vk_down_fn=is_vk_down_fn)


class GlobalHotkeyListener:
    """Background global keyboard hook thread for Windows (Win32) and Linux (evdev)."""

    WH_KEYBOARD_LL = 13
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    WM_SYSKEYDOWN = 0x0104
    WM_SYSKEYUP = 0x0105
    WM_QUIT = 0x0012

    def __init__(
        self,
        hotkey_mode: str,
        hotkey_key: str,
        double_tap_ms: int,
        on_trigger: Callable[[], None],
    ) -> None:
        self._raw_vk_probe = _win_is_vk_down if os.name == "nt" else None
        self._down_raw_vk: dict[int, int] = {}
        self._vk_probe = self._is_vk_down_with_raw if self._raw_vk_probe is not None else None
        self._detector = build_detector(
            hotkey_mode, hotkey_key, double_tap_ms, is_vk_down_fn=self._vk_probe
        )
        self._on_trigger = on_trigger
        self._lock = threading.Lock()
        self._suspended = False
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._hook_handle = None
        self._hook_proc = None
        self._ready = threading.Event()
        self._stop_event = threading.Event()
        self.last_error: str | None = None

    def _is_vk_down_with_raw(self, vk: int) -> bool:
        """Check whether vk (or the raw IME-mapped VK that initiated its hold) is still down."""
        # Called under self._lock from process_event; do not re-acquire self._lock here.
        if self._raw_vk_probe is None:
            return False
        if self._raw_vk_probe(vk):
            return True
        raw = self._down_raw_vk.get(vk)
        return bool(raw is not None and raw != vk and self._raw_vk_probe(raw))

    def _handle_win32_key_event(
        self,
        raw_vk: int,
        scan_code: int,
        flags: int,
        is_down: bool,
        now_s: float,
    ) -> bool:
        """Normalize a raw Win32 LL hook event and feed it into the active detector."""
        vk = normalize_win32_vk(raw_vk, scan_code, flags)
        if vk is None:
            return False
        with self._lock:
            if self._suspended:
                return False
            if is_down:
                self._down_raw_vk[vk] = int(raw_vk)
            triggered = self._detector.process_event(vk, is_down, now_s)
            if not is_down:
                self._down_raw_vk.pop(vk, None)
        return triggered

    def reconfigure(self, hotkey_mode: str, hotkey_key: str, double_tap_ms: int) -> None:
        with self._lock:
            self._down_raw_vk.clear()
            self._detector = build_detector(
                hotkey_mode, hotkey_key, double_tap_ms, is_vk_down_fn=self._vk_probe
            )

    def set_suspended(self, suspended: bool) -> None:
        """Pause or resume hook dispatch (used while capturing keybinds in Settings)."""
        with self._lock:
            self._suspended = bool(suspended)
            self._down_raw_vk.clear()
            self._detector.reset()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._ready.clear()
        self._stop_event.clear()
        self.last_error = None
        if os.name == "nt":
            target = self._run_win32_loop
        elif sys.platform.startswith("linux"):
            target = self._run_linux_evdev_loop
        else:
            self._ready.set()
            return
        self._thread = threading.Thread(target=target, name="PTaterHotkeyHook", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def stop(self) -> None:
        self._stop_event.set()
        if os.name == "nt" and self._thread_id:
            from ptater.win32_api import user32

            user32.PostThreadMessageW(self._thread_id, self.WM_QUIT, 0, 0)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._thread_id = 0

    def _run_win32_loop(self) -> None:
        from ctypes import wintypes
        from ptater.win32_api import HOOKPROC, KBDLLHOOKSTRUCT, kernel32, user32

        self._thread_id = kernel32.GetCurrentThreadId()
        msg = wintypes.MSG()
        # Ensure the thread message queue exists before signaling _ready so PostThreadMessageW never drops WM_QUIT.
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        def low_level_handler(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0:
                kb = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                # Ignore injected events (such as our own SendInput Ctrl+V).
                is_injected = bool(kb.flags & 0x10)
                if not is_injected and w_param in (
                    self.WM_KEYDOWN,
                    self.WM_KEYUP,
                    self.WM_SYSKEYDOWN,
                    self.WM_SYSKEYUP,
                ):
                    is_down = w_param in (self.WM_KEYDOWN, self.WM_SYSKEYDOWN)
                    now_s = time.monotonic()
                    triggered = self._handle_win32_key_event(
                        int(kb.vkCode), int(kb.scanCode), int(kb.flags), is_down, now_s
                    )
                    if triggered:
                        try:
                            self._on_trigger()
                        except Exception:
                            pass
            return user32.CallNextHookEx(self._hook_handle, n_code, w_param, l_param)

        self._hook_proc = HOOKPROC(low_level_handler)
        self._hook_handle = user32.SetWindowsHookExW(self.WH_KEYBOARD_LL, self._hook_proc, None, 0)
        if not self._hook_handle:
            self.last_error = "Failed to install Windows global keyboard hook."
            self._ready.set()
            return
        self._ready.set()

        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        if self._hook_handle:
            user32.UnhookWindowsHookEx(self._hook_handle)
            self._hook_handle = None

    @staticmethod
    def _open_linux_keyboards(evdev, existing_paths: set[str]) -> list[tuple[str, object]]:
        opened: list[tuple[str, object]] = []
        for dev_path in evdev.list_devices():
            if dev_path in existing_paths:
                continue
            try:
                dev = evdev.InputDevice(dev_path)
            except OSError:
                continue
            low_name = (dev.name or "").lower()
            if any(skip in low_name for skip in ("ydotool", "uinput", "ptater")):
                dev.close()
                continue
            try:
                caps = dev.capabilities(verbose=False)
            except OSError:
                dev.close()
                continue
            key_codes = set(caps.get(1, ()))
            if key_codes & {29, 97, 30}:
                opened.append((dev_path, dev))
            else:
                dev.close()
        return opened

    def _run_linux_evdev_loop(self) -> None:
        import select

        try:
            import evdev
        except ImportError:
            self.last_error = "Python evdev package is not installed. Run pip install evdev."
            self._ready.set()
            return

        dev_by_path: dict[str, object] = dict(self._open_linux_keyboards(evdev, set()))
        devices = list(dev_by_path.values())

        if not devices:
            self.last_error = (
                "No readable keyboard devices under /dev/input. "
                "Add your user to the input group: sudo usermod -aG input $USER, then log out and back in."
            )
            self._ready.set()
            return

        last_scan = time.monotonic()
        self._ready.set()
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if not devices or (now - last_scan) >= 3.0:
                    last_scan = now
                    for path, dev in self._open_linux_keyboards(evdev, set(dev_by_path.keys())):
                        dev_by_path[path] = dev
                        devices.append(dev)
                if not devices:
                    self._stop_event.wait(0.5)
                    continue
                try:
                    readable, _, _ = select.select(devices, [], [], 0.25)
                except (OSError, ValueError):
                    break
                for dev in list(readable):
                    try:
                        for ev in dev.read():
                            if ev.type != 1 or ev.value not in (0, 1):
                                continue
                            vk = evdev_code_to_vk(ev.code)
                            if vk is None:
                                continue
                            is_down = ev.value == 1
                            now_s = time.monotonic()
                            with self._lock:
                                if self._suspended:
                                    triggered = False
                                else:
                                    triggered = self._detector.process_event(vk, is_down, now_s)
                            if triggered:
                                try:
                                    self._on_trigger()
                                except Exception:
                                    pass
                    except BlockingIOError:
                        continue
                    except OSError:
                        if dev in devices:
                            devices.remove(dev)
                        for p, d in list(dev_by_path.items()):
                            if d is dev:
                                del dev_by_path[p]
                        try:
                            dev.close()
                        except OSError:
                            pass
                        last_scan = 0.0
        finally:
            for dev in devices:
                try:
                    dev.close()
                except OSError:
                    pass
