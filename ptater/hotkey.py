"""Global hotkey detection (double-tap modifier and chord modes) for Windows."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import threading
import time
from typing import Callable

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

    def __init__(self, chord_spec: str) -> None:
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
        self._pressed_vks: set[int] = set()
        self._fired_for_hold = False

    def reset(self) -> None:
        self._pressed_vks.clear()
        self._fired_for_hold = False

    def process_event(self, vk: int, is_down: bool, now_s: float = 0.0) -> bool:
        if is_down:
            already_down = vk in self._pressed_vks
            self._pressed_vks.add(vk)
            if vk == self.main_vk and not already_down and not self._fired_for_hold:
                if all(any(m in self._pressed_vks for m in grp) for grp in self.required_groups):
                    self._fired_for_hold = True
                    return True
            return False

        self._pressed_vks.discard(vk)
        if vk == self.main_vk:
            self._fired_for_hold = False
        return False


def build_detector(hotkey_mode: str, hotkey_key: str, double_tap_ms: int = 380):
    mode = normalize_hotkey_mode(hotkey_mode)
    keys = split_hotkey_keys(hotkey_key) or ["rctrl"]
    if mode == "double_tap":
        return DoubleTapDetector(resolve_vk(keys[0]), threshold_ms=double_tap_ms)
    if mode == "single_key":
        return ChordDetector(keys[0])
    return ChordDetector(join_hotkey_keys(keys[:MAX_CHORD_KEYS]))


class GlobalHotkeyListener:
    """Background Win32 low-level keyboard hook thread."""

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
        self._detector = build_detector(hotkey_mode, hotkey_key, double_tap_ms)
        self._on_trigger = on_trigger
        self._lock = threading.Lock()
        self._suspended = False
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._hook_handle = None
        self._hook_proc = None
        self._ready = threading.Event()

    def reconfigure(self, hotkey_mode: str, hotkey_key: str, double_tap_ms: int) -> None:
        with self._lock:
            self._detector = build_detector(hotkey_mode, hotkey_key, double_tap_ms)

    def set_suspended(self, suspended: bool) -> None:
        """Pause or resume hook dispatch (used while capturing keybinds in Settings)."""
        with self._lock:
            self._suspended = bool(suspended)
            self._detector.reset()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._ready.clear()
        self._thread = threading.Thread(target=self._run_loop, name="PTaterHotkeyHook", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def stop(self) -> None:
        if self._thread_id:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, self.WM_QUIT, 0, 0)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._thread_id = 0

    def _run_loop(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("vkCode", wintypes.DWORD),
                ("scanCode", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK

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
                    with self._lock:
                        if self._suspended:
                            triggered = False
                        else:
                            triggered = self._detector.process_event(int(kb.vkCode), is_down, now_s)
                    if triggered:
                        try:
                            self._on_trigger()
                        except Exception:
                            pass
            return user32.CallNextHookEx(self._hook_handle, n_code, w_param, l_param)

        self._hook_proc = HOOKPROC(low_level_handler)
        self._hook_handle = user32.SetWindowsHookExW(self.WH_KEYBOARD_LL, self._hook_proc, None, 0)
        self._ready.set()

        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        if self._hook_handle:
            user32.UnhookWindowsHookEx(self._hook_handle)
            self._hook_handle = None
