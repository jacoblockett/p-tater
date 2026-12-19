"""Cross-platform window target detection, monitor resolution, and clipboard-safe paste."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import sys
import threading
import time

if os.name == "nt":
    from ctypes import wintypes
    from ptater import win32_api


PROCESS_NAME_FRIENDLY: dict[str, str] = {
    "antigravity.exe": "Antigravity",
    "code.exe": "VS Code",
    "cursor.exe": "Cursor",
    "chrome.exe": "Google Chrome",
    "msedge.exe": "Microsoft Edge",
    "firefox.exe": "Firefox",
    "brave.exe": "Brave",
    "discord.exe": "Discord",
    "slack.exe": "Slack",
    "notepad.exe": "Notepad",
    "notepad++.exe": "Notepad++",
    "windowsterminal.exe": "Windows Terminal",
    "wt.exe": "Windows Terminal",
    "explorer.exe": "File Explorer",
    "obsidian.exe": "Obsidian",
    "notion.exe": "Notion",
    "antigravity": "Antigravity",
    "code": "VS Code",
    "cursor": "Cursor",
    "google-chrome": "Google Chrome",
    "chrome": "Google Chrome",
    "chromium": "Chromium",
    "firefox": "Firefox",
    "brave": "Brave",
    "discord": "Discord",
    "slack": "Slack",
    "obsidian": "Obsidian",
    "kitty": "Kitty",
    "alacritty": "Alacritty",
    "wezterm-gui": "WezTerm",
    "gnome-terminal-server": "GNOME Terminal",
    "gnome-terminal": "GNOME Terminal",
    "konsole": "Konsole",
    "foot": "Foot",
    "ghostty": "Ghostty",
    "tilix": "Tilix",
}


def friendly_app_name(process_name: str) -> str:
    if not process_name:
        return "Unknown App"
    low = process_name.lower()
    if low in PROCESS_NAME_FRIENDLY:
        return PROCESS_NAME_FRIENDLY[low]
    stem = Path(process_name).stem
    return stem[:1].upper() + stem[1:] if stem else "Unknown App"


@dataclass
class TargetSnapshot:
    hwnd: int
    process_name: str
    app_name: str
    window_title: str
    control_type: str = ""
    control_name: str = ""
    automation_id: str = ""
    runtime_id: tuple[int, ...] | None = None
    uia_element: object | None = None
    monitor_work_rect: tuple[int, int, int, int] | None = None
    window_rect: tuple[int, int, int, int] | None = None
    is_text_input: bool = False

    @property
    def display_label(self) -> str:
        ctrl = (self.control_name or "").strip()
        app = (self.app_name or "").strip() or "Active Window"
        title = (self.window_title or "").strip()
        if ctrl and ctrl.lower() != app.lower() and ctrl.lower() != title.lower():
            short_ctrl = ctrl if len(ctrl) <= 42 else ctrl[:39].rstrip() + "..."
            return f"{short_ctrl} in {app}"
        if title:
            short_title = title if len(title) <= 48 else title[:45].rstrip() + "..."
            if app.lower() in short_title.lower():
                return short_title
            return f"{app}: {short_title}"
        return app


@dataclass(frozen=True)
class DictationContext:
    """Sanitized read-only snapshot of the active app, window, and caret context."""

    app_name: str = ""
    window_title: str = ""
    control_name: str = ""
    is_terminal: bool = False
    text_before_caret: str = ""


def _sanitize_context_field(value: str, max_len: int, *, keep_tail: bool = False) -> str:
    if not value:
        return ""
    cleaned = "".join(" " if (ord(ch) < 32 or ch in "\r\n\t") else ch for ch in str(value))
    for zw in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        cleaned = cleaned.replace(zw, "")
    cleaned = " ".join(cleaned.split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[-max_len:].lstrip() if keep_tail else cleaned[:max_len].rstrip()


def build_dictation_context(
    snapshot: TargetSnapshot | None,
    text_before_caret: str = "",
) -> DictationContext:
    """Construct a bounded, sanitized DictationContext from a TargetSnapshot."""
    if snapshot is None:
        return DictationContext(
            text_before_caret=_sanitize_context_field(text_before_caret, 220, keep_tail=True)
        )
    proc_lower = (snapshot.process_name or "").lower()
    return DictationContext(
        app_name=_sanitize_context_field(snapshot.app_name, 60),
        window_title=_sanitize_context_field(snapshot.window_title, 120),
        control_name=_sanitize_context_field(snapshot.control_name, 60),
        is_terminal=proc_lower in TERMINAL_PROCESSES,
        text_before_caret=_sanitize_context_field(text_before_caret, 220, keep_tail=True),
    )


def is_same_target(a: TargetSnapshot | None, b: TargetSnapshot | None) -> bool:
    """Return True if two snapshots refer to the same window and focused input element."""
    if a is None or b is None:
        return False
    if not a.hwnd or a.hwnd != b.hwnd:
        return False
    if a.runtime_id and b.runtime_id:
        return a.runtime_id == b.runtime_id
    return (a.control_type, a.control_name, a.automation_id) == (
        b.control_type,
        b.control_name,
        b.automation_id,
    )


def decide_delivery_action(
    start: TargetSnapshot | None,
    current: TargetSnapshot | None,
    start_alive: bool,
) -> str:
    """Decide whether to paste into original, paste into current, or prompt the user.

    Only real text-viable inputs are treated as valid paste targets or focus switches.
    """
    if start is not None and start.is_text_input:
        if is_same_target(start, current):
            return "paste_original"
        if current is not None and current.is_text_input:
            return "prompt_both" if start_alive else "prompt_closed_with_current"
        return "paste_original" if start_alive else "prompt_copy_only"

    if current is not None and current.is_text_input:
        return "paste_current"
    return "prompt_copy_only"


_UIA_CONTROL_TYPE_NAMES: dict[int, str] = {
    50000: "Button",
    50001: "Calendar",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50008: "List",
    50009: "Menu",
    50010: "MenuBar",
    50011: "MenuItem",
    50012: "ProgressBar",
    50013: "RadioButton",
    50014: "ScrollBar",
    50015: "Slider",
    50016: "Spinner",
    50017: "StatusBar",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
    50021: "ToolBar",
    50022: "ToolTip",
    50023: "Tree",
    50024: "TreeItem",
    50025: "Custom",
    50026: "Group",
    50027: "Thumb",
    50028: "DataGrid",
    50029: "DataItem",
    50030: "Document",
    50031: "SplitButton",
    50032: "Window",
    50033: "Pane",
    50034: "Header",
    50035: "HeaderItem",
    50036: "Table",
    50037: "TitleBar",
    50038: "Separator",
    50039: "SemanticZoom",
    50040: "AppBar",
}

NON_TEXT_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "AppBar",
        "Button",
        "Calendar",
        "CheckBox",
        "DataGrid",
        "DataItem",
        "Group",
        "Header",
        "HeaderItem",
        "Hyperlink",
        "Image",
        "List",
        "ListItem",
        "Menu",
        "MenuBar",
        "MenuItem",
        "ProgressBar",
        "RadioButton",
        "ScrollBar",
        "SemanticZoom",
        "Separator",
        "Slider",
        "Spinner",
        "SplitButton",
        "StatusBar",
        "Tab",
        "TabItem",
        "Table",
        "Thumb",
        "TitleBar",
        "ToolBar",
        "ToolTip",
        "Tree",
        "TreeItem",
        "Window",
    }
)


def classify_uia_text_input(
    *,
    control_type: str,
    is_terminal: bool = False,
    has_value_pattern: bool = False,
    value_is_readonly: bool | None = None,
    legacy_is_readonly: bool | None = None,
    has_text_pattern: bool = False,
    text_attr_readonly: bool | None = None,
) -> bool:
    """Return True only when a Windows UIA element represents an editable text input."""
    if control_type in NON_TEXT_CONTROL_TYPES:
        return False
    if is_terminal:
        return True
    if value_is_readonly is True or legacy_is_readonly is True or text_attr_readonly is True:
        return False
    if control_type == "Edit":
        return True
    if control_type == "Document":
        return value_is_readonly is False or text_attr_readonly is False
    if control_type == "ComboBox":
        return has_value_pattern and value_is_readonly is False and has_text_pattern
    return False

TERMINAL_PROCESSES: frozenset[str] = frozenset(
    {
        "windowsterminal.exe",
        "wt.exe",
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
        "conhost.exe",
        "mintty.exe",
        "alacritty.exe",
        "wezterm-gui.exe",
        "kitty",
        "alacritty",
        "wezterm-gui",
        "gnome-terminal-server",
        "gnome-terminal",
        "konsole",
        "foot",
        "ghostty",
        "tilix",
        "xterm",
        "urxvt",
    }
)

WIN_CTRL_SHIFT_V_TERMINALS: frozenset[str] = frozenset(
    {
        "mintty.exe",
        "alacritty.exe",
        "wezterm-gui.exe",
    }
)


def get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return physical (left, top, right, bottom) screen coordinates of hwnd."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.get_window_rect(hwnd)
    if os.name != "nt" or not hwnd:
        return None
    try:
        rect = wintypes.RECT()
        if win32_api.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    except Exception:
        pass
    return None


def get_monitor_work_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of the monitor work area containing hwnd."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.get_monitor_work_rect(hwnd)
    if os.name != "nt" or not hwnd:
        return None
    try:
        user32 = win32_api.user32
        MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        info = win32_api.MONITORINFO()
        info.cbSize = ctypes.sizeof(win32_api.MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcWork
            return (int(r.left), int(r.top), int(r.right), int(r.bottom))
    except Exception:
        pass
    return None


def get_cursor_monitor_work_rect() -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of the monitor work area under the mouse cursor."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.get_cursor_monitor_work_rect()
    if os.name != "nt":
        return None
    try:
        user32 = win32_api.user32
        pt = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return None
        MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        info = win32_api.MONITORINFO()
        info.cbSize = ctypes.sizeof(win32_api.MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcWork
            return (int(r.left), int(r.top), int(r.right), int(r.bottom))
    except Exception:
        pass
    return None


class _BoundedUIAWorker:
    """Runs cross-process UI Automation COM calls on a dedicated STA thread with strict timeouts."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[object, threading.Event, dict[str, object], float]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._uia_client = None
        self._uia_mod = None

    def _ensure_started(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="PTaterUIAWorker", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        try:
            import comtypes
            import comtypes.client

            try:
                comtypes.CoInitialize()
            except OSError:
                pass
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            self._uia_mod = uia_mod
            self._uia_client = comtypes.client.CreateObject(
                uia_mod.CUIAutomation,
                interface=uia_mod.IUIAutomation,
            )
        except Exception:
            self._uia_client = None
            self._uia_mod = None

        while True:
            task, done_evt, box, deadline = self._q.get()
            if time.monotonic() > deadline:
                box["result"] = None
                done_evt.set()
                continue
            try:
                box["result"] = task(self._uia_client)
            except Exception:
                box["result"] = None
            finally:
                done_evt.set()

    def call(self, fn, timeout_s: float = 0.18):
        self._ensure_started()
        done_evt = threading.Event()
        box: dict[str, object] = {}
        deadline = time.monotonic() + max(0.01, float(timeout_s))
        self._q.put((fn, done_evt, box, deadline))
        if not done_evt.wait(timeout=timeout_s):
            return None
        return box.get("result")

    def release(self, com_obj: object) -> None:
        """Drop a COM reference safely on the STA apartment thread that created it."""
        if com_obj is None:
            return
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
        if not alive:
            return
        done_evt = threading.Event()
        self._q.put((lambda _uia, _obj=com_obj: None, done_evt, {}, time.monotonic() + 0.5))


_UIA_WORKER = _BoundedUIAWorker()


def release_target_snapshot(snapshot: TargetSnapshot | None) -> None:
    """Release any STA COM pointer held by a TargetSnapshot on the UIA worker thread."""
    if snapshot is None or snapshot.uia_element is None:
        return
    elem = snapshot.uia_element
    snapshot.uia_element = None
    _UIA_WORKER.release(elem)


def _get_window_title(hwnd: int) -> str:
    user32 = win32_api.user32
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _get_process_name(hwnd: int) -> str:
    user32 = win32_api.user32
    kernel32 = win32_api.kernel32
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(512)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return Path(buf.value).name
        return ""
    finally:
        kernel32.CloseHandle(handle)


def capture_focused_target() -> TargetSnapshot | None:
    """Capture the active window, monitor work area, and focused input metadata."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.capture_focused_target(
            TargetSnapshot,
            friendly_app_name,
            TERMINAL_PROCESSES,
        )
    if os.name != "nt":
        return None
    user32 = win32_api.user32
    hwnd = int(user32.GetForegroundWindow() or 0)
    if not hwnd:
        return None

    process_name = _get_process_name(hwnd)
    app_name = friendly_app_name(process_name)
    window_title = _get_window_title(hwnd)
    monitor_rect = get_monitor_work_rect(hwnd)
    window_rect = get_window_rect(hwnd)
    is_terminal = process_name.lower() in TERMINAL_PROCESSES

    def _query_uia(uia):
        if uia is None:
            return None
        elem = uia.GetFocusedElement()
        if elem is None:
            return None
        ct = ""
        cname = ""
        aid = ""
        rid = None
        is_text = False
        try:
            ct_id = int(elem.CurrentControlType)
            ct = _UIA_CONTROL_TYPE_NAMES.get(ct_id, str(ct_id))
        except Exception:
            pass
        try:
            cname = str(elem.CurrentName or "").strip()
        except Exception:
            pass
        try:
            aid = str(elem.CurrentAutomationId or "").strip()
        except Exception:
            pass
        try:
            raw_rid = elem.GetRuntimeId()
            if raw_rid:
                rid = tuple(int(x) for x in raw_rid)
        except Exception:
            pass

        uia_mod = _UIA_WORKER._uia_mod
        if ct in NON_TEXT_CONTROL_TYPES:
            is_text = False
        elif is_terminal:
            is_text = True
        else:
            has_value_pat = False
            value_is_readonly: bool | None = None
            legacy_is_readonly: bool | None = None
            text_attr_readonly: bool | None = None
            has_text_pat = False
            text_pat_unk = None

            if uia_mod is not None:
                try:
                    val_unk = elem.GetCurrentPattern(10002)
                    if val_unk is not None:
                        has_value_pat = True
                        val_pat = val_unk.QueryInterface(uia_mod.IUIAutomationValuePattern)
                        value_is_readonly = bool(val_pat.CurrentIsReadOnly)
                except Exception:
                    pass

                try:
                    leg_unk = elem.GetCurrentPattern(10018)
                    if leg_unk is not None:
                        leg_pat = leg_unk.QueryInterface(uia_mod.IUIAutomationLegacyIAccessiblePattern)
                        legacy_is_readonly = bool(int(leg_pat.CurrentState) & 0x40)
                except Exception:
                    pass

            if ct != "Edit" or (value_is_readonly is None and legacy_is_readonly is None):
                for pat_id in (10014, 10024):
                    try:
                        pat_unk = elem.GetCurrentPattern(pat_id)
                        if pat_unk is not None:
                            has_text_pat = True
                            if pat_id == 10014:
                                text_pat_unk = pat_unk
                            break
                    except Exception:
                        pass

                if ct == "Document" and text_pat_unk is not None and uia_mod is not None:
                    try:
                        tp = text_pat_unk.QueryInterface(uia_mod.IUIAutomationTextPattern)
                        doc_range = tp.DocumentRange
                        if doc_range is not None:
                            raw_ro = doc_range.GetAttributeValue(40015)
                            if isinstance(raw_ro, bool):
                                text_attr_readonly = raw_ro
                    except Exception:
                        pass

            is_text = classify_uia_text_input(
                control_type=ct,
                is_terminal=is_terminal,
                has_value_pattern=has_value_pat,
                value_is_readonly=value_is_readonly,
                legacy_is_readonly=legacy_is_readonly,
                has_text_pattern=has_text_pat,
                text_attr_readonly=text_attr_readonly,
            )

        return (ct, cname, aid, rid, elem, is_text)

    uia_res = _UIA_WORKER.call(_query_uia, timeout_s=0.18)
    if uia_res:
        control_type, control_name, automation_id, runtime_id, uia_element, is_text_input = uia_res
    else:
        control_type = ""
        control_name = ""
        automation_id = ""
        runtime_id = None
        uia_element = None
        is_text_input = is_terminal

    return TargetSnapshot(
        hwnd=hwnd,
        process_name=process_name,
        app_name=app_name,
        window_title=window_title,
        control_type=control_type,
        control_name=control_name,
        automation_id=automation_id,
        runtime_id=runtime_id,
        uia_element=uia_element,
        monitor_work_rect=monitor_rect,
        window_rect=window_rect,
        is_text_input=is_text_input,
    )


def read_char_before_caret(snapshot: TargetSnapshot | None = None) -> str:
    """Return the single character immediately before the focused caret via bounded UIA TextPattern."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.read_char_before_caret(snapshot)
    if os.name != "nt":
        return ""
    _zw_chars = "\u200b\u200c\u200d\ufeff"

    def _query_char(uia) -> str:
        uia_mod = _UIA_WORKER._uia_mod
        if uia_mod is None:
            return ""
        elem = snapshot.uia_element if (snapshot and snapshot.uia_element is not None) else None
        if elem is None and uia is not None:
            elem = uia.GetFocusedElement()
        if elem is None:
            return ""
        try:
            # If the element exposes an empty ValuePattern, it is an empty input box;
            # never walk backwards across DOM boundaries into prior chat messages or placeholders.
            try:
                val_unk = elem.GetCurrentPattern(10002)
                if val_unk is not None:
                    val_pat = val_unk.QueryInterface(uia_mod.IUIAutomationValuePattern)
                    val_text = str(val_pat.CurrentValue or "").strip(_zw_chars)
                    if val_text == "":
                        return ""
            except Exception:
                pass

            pat_unk = elem.GetCurrentPattern(10014)
            if pat_unk is None:
                return ""
            text_pat = pat_unk.QueryInterface(uia_mod.IUIAutomationTextPattern)
            doc_rng = text_pat.DocumentRange
            if doc_rng is not None:
                doc_prefix = str(doc_rng.GetText(4) or "").strip(_zw_chars)
                if doc_prefix == "":
                    return ""

            sel = text_pat.GetSelection()
            if sel is None or int(sel.Length) <= 0:
                return ""
            first = sel.GetElement(0)
            if doc_rng is not None and int(first.CompareEndpoints(0, doc_rng, 0)) <= 0:
                return ""

            rng = first.Clone()
            # Collapse range end to start so we only inspect immediately before the caret/selection.
            rng.MoveEndpointByRange(1, first, 0)
            moved = int(rng.MoveEndpointByUnit(0, 0, -1))
            if moved < 0:
                txt = str(rng.GetText(1) or "")
                ch = txt[-1] if txt else ""
                if not ch or ch in _zw_chars or ord(ch) < 32:
                    return ""
                return ch
        except Exception:
            pass
        return ""

    res = _UIA_WORKER.call(_query_char, timeout_s=0.14)
    return str(res or "")


def read_text_before_caret(snapshot: TargetSnapshot | None = None, max_chars: int = 220) -> str:
    """Return up to max_chars of text immediately before the focused caret via bounded UIA TextPattern."""
    cap = max(1, min(1000, int(max_chars)))
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.read_text_before_caret(snapshot, max_chars=cap)
    if os.name != "nt":
        return ""
    _zw_chars = "\u200b\u200c\u200d\ufeff"

    def _query_text(uia) -> str:
        uia_mod = _UIA_WORKER._uia_mod
        if uia_mod is None:
            return ""
        elem = snapshot.uia_element if (snapshot and snapshot.uia_element is not None) else None
        if elem is None and uia is not None:
            elem = uia.GetFocusedElement()
        if elem is None:
            return ""
        try:
            # Guard empty ValuePattern boxes so we never leak placeholders or adjacent DOM text.
            try:
                val_unk = elem.GetCurrentPattern(10002)
                if val_unk is not None:
                    val_pat = val_unk.QueryInterface(uia_mod.IUIAutomationValuePattern)
                    val_text = str(val_pat.CurrentValue or "").strip(_zw_chars)
                    if val_text == "":
                        return ""
            except Exception:
                pass

            pat_unk = elem.GetCurrentPattern(10014)
            if pat_unk is None:
                return ""
            text_pat = pat_unk.QueryInterface(uia_mod.IUIAutomationTextPattern)
            doc_rng = text_pat.DocumentRange
            if doc_rng is not None:
                doc_prefix = str(doc_rng.GetText(4) or "").strip(_zw_chars)
                if doc_prefix == "":
                    return ""

            sel = text_pat.GetSelection()
            if sel is None or int(sel.Length) <= 0:
                return ""
            first = sel.GetElement(0)
            if doc_rng is not None and int(first.CompareEndpoints(0, doc_rng, 0)) <= 0:
                return ""

            rng = first.Clone()
            rng.MoveEndpointByRange(1, first, 0)
            moved = int(rng.MoveEndpointByUnit(0, 0, -cap))
            if moved < 0:
                raw = str(rng.GetText(cap) or "")
                return _sanitize_context_field(raw, cap, keep_tail=True)
        except Exception:
            pass
        return ""

    res = _UIA_WORKER.call(_query_text, timeout_s=0.14)
    return str(res or "")


def is_target_alive(snapshot: TargetSnapshot | None) -> bool:
    """Instant non-blocking window liveness check."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.is_target_alive(snapshot)
    if os.name != "nt" or snapshot is None or not snapshot.hwnd:
        return False
    return bool(win32_api.user32.IsWindow(snapshot.hwnd))


def refocus_target(snapshot: TargetSnapshot) -> bool:
    """Bring the target window to the foreground and restore focus cleanly."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.refocus_target(snapshot)
    if os.name != "nt" or not is_target_alive(snapshot):
        return False
    user32 = win32_api.user32
    kernel32 = win32_api.kernel32

    SW_RESTORE = 9
    if user32.IsIconic(snapshot.hwnd):
        user32.ShowWindow(snapshot.hwnd, SW_RESTORE)

    fg_hwnd = user32.GetForegroundWindow()
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    target_tid = user32.GetWindowThreadProcessId(snapshot.hwnd, None)

    attached_fg = False
    attached_target = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid and target_tid != fg_tid:
            attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))

        user32.BringWindowToTop(snapshot.hwnd)
        user32.SetForegroundWindow(snapshot.hwnd)
    finally:
        if attached_target:
            user32.AttachThreadInput(cur_tid, target_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)

    if snapshot.uia_element is not None:
        elem = snapshot.uia_element
        _UIA_WORKER.call(lambda _uia: elem.SetFocus(), timeout_s=0.15)

    time.sleep(0.05)
    return int(user32.GetForegroundWindow() or 0) == snapshot.hwnd


CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


def _read_clipboard_text() -> str | None:
    try:
        user32 = win32_api.user32
        kernel32 = win32_api.kernel32
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        for _ in range(3):
            if user32.OpenClipboard(None):
                break
            time.sleep(0.01)
        else:
            return None
        try:
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                return ctypes.wstring_at(ptr)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
    except Exception:
        return None


def write_clipboard_text(text: str) -> bool:
    """Write Unicode text to the system clipboard."""
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        return platform_linux.write_clipboard_text(text)
    if os.name != "nt":
        return False
    user32 = win32_api.user32
    kernel32 = win32_api.kernel32

    for _ in range(5):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.02)
    else:
        return False

    try:
        user32.EmptyClipboard()
        encoded = (text + "\x00").encode("utf-16-le")
        hglobal = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not hglobal:
            return False
        ptr = kernel32.GlobalLock(hglobal)
        if not ptr:
            kernel32.GlobalFree(hglobal)
            return False
        ctypes.memmove(ptr, encoded, len(encoded))
        kernel32.GlobalUnlock(hglobal)
        if not user32.SetClipboardData(CF_UNICODETEXT, hglobal):
            kernel32.GlobalFree(hglobal)
            return False
        return True
    finally:
        user32.CloseClipboard()


def _send_ctrl_v(*, ctrl_shift_v: bool = False) -> None:
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    VK_SHIFT = 0x10
    VK_CONTROL = 0x11
    VK_V = 0x56
    INPUT = win32_api.INPUT
    KEYBDINPUT = win32_api.KEYBDINPUT

    def make_key(vk: int, flags: int = 0) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
        return inp

    if ctrl_shift_v:
        seq = (
            make_key(VK_CONTROL, 0),
            make_key(VK_SHIFT, 0),
            make_key(VK_V, 0),
            make_key(VK_V, KEYEVENTF_KEYUP),
            make_key(VK_SHIFT, KEYEVENTF_KEYUP),
            make_key(VK_CONTROL, KEYEVENTF_KEYUP),
        )
    else:
        seq = (
            make_key(VK_CONTROL, 0),
            make_key(VK_V, 0),
            make_key(VK_V, KEYEVENTF_KEYUP),
            make_key(VK_CONTROL, KEYEVENTF_KEYUP),
        )
    events = (INPUT * len(seq))(*seq)
    win32_api.user32.SendInput(len(seq), events, ctypes.sizeof(INPUT))


def paste_text_preserving_clipboard(
    text: str,
    *,
    is_terminal: bool = False,
    use_ctrl_shift_v: bool | None = None,
) -> bool:
    """Save current clipboard text (if CF_UNICODETEXT is present), paste new text, and restore text.

    Note: Non-text clipboard formats (images, file drops) cannot be restored via plain Unicode text.
    """
    if sys.platform.startswith("linux"):
        from ptater import platform_linux

        term_flag = bool(use_ctrl_shift_v) if use_ctrl_shift_v is not None else is_terminal
        return platform_linux.paste_text_preserving_clipboard(text, is_terminal=term_flag)
    if os.name != "nt":
        return False
    prev_text = _read_clipboard_text()
    if not write_clipboard_text(text):
        return False
    time.sleep(0.02)
    _send_ctrl_v(ctrl_shift_v=bool(use_ctrl_shift_v))
    time.sleep(0.14)
    if prev_text is not None:
        write_clipboard_text(prev_text)
    return True
