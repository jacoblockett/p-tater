"""Windows UI Automation and Win32 target detection, monitor resolution, and clipboard-safe paste."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import threading
import time


def _configure_win32_prototypes() -> None:
    """Declare explicit 64-bit safe argtypes/restype on all Win32 ctypes functions."""
    if os.name != "nt":
        return
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.MonitorFromPoint.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.c_void_p]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL

    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.c_void_p, ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT

    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalFree.restype = wintypes.HGLOBAL


_configure_win32_prototypes()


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


_UIA_CONTROL_TYPE_NAMES: dict[int, str] = {
    50004: "Edit",
    50030: "Document",
    50003: "ComboBox",
    50000: "Button",
    50020: "Text",
    50032: "Window",
    50033: "Pane",
    50016: "List",
    50007: "ListItem",
    50024: "ToolBar",
    50019: "TabItem",
}


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def get_monitor_work_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of the monitor work area containing hwnd."""
    if not hwnd:
        return None
    try:
        user32 = ctypes.windll.user32
        MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcWork
            return (int(r.left), int(r.top), int(r.right), int(r.bottom))
    except Exception:
        pass
    return None


def get_cursor_monitor_work_rect() -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of the monitor work area under the mouse cursor."""
    try:
        user32 = ctypes.windll.user32
        pt = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return None
        MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcWork
            return (int(r.left), int(r.top), int(r.right), int(r.bottom))
    except Exception:
        pass
    return None


class _BoundedUIAWorker:
    """Runs cross-process UI Automation COM calls on a dedicated STA thread with strict timeouts."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[object, threading.Event, dict[str, object]]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._uia_client = None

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
            self._uia_client = comtypes.client.CreateObject(
                uia_mod.CUIAutomation,
                interface=uia_mod.IUIAutomation,
            )
        except Exception:
            self._uia_client = None

        while True:
            task, done_evt, box = self._q.get()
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
        self._q.put((fn, done_evt, box))
        if not done_evt.wait(timeout=timeout_s):
            return None
        return box.get("result")


_UIA_WORKER = _BoundedUIAWorker()


def _get_window_title(hwnd: int) -> str:
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _get_process_name(hwnd: int) -> str:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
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
    """Capture the active Win32 window, monitor work area, and focused UIA element safely."""
    user32 = ctypes.windll.user32
    hwnd = int(user32.GetForegroundWindow() or 0)
    if not hwnd:
        return None

    process_name = _get_process_name(hwnd)
    app_name = friendly_app_name(process_name)
    window_title = _get_window_title(hwnd)
    monitor_rect = get_monitor_work_rect(hwnd)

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
        return (ct, cname, aid, rid, elem)

    uia_res = _UIA_WORKER.call(_query_uia, timeout_s=0.18)
    if uia_res:
        control_type, control_name, automation_id, runtime_id, uia_element = uia_res
    else:
        control_type = ""
        control_name = ""
        automation_id = ""
        runtime_id = None
        uia_element = None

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
    )


def is_target_alive(snapshot: TargetSnapshot | None) -> bool:
    """Instant non-blocking Win32 window liveness check (never touches cross-process COM)."""
    if snapshot is None or not snapshot.hwnd:
        return False
    return bool(ctypes.windll.user32.IsWindow(snapshot.hwnd))


def refocus_target(snapshot: TargetSnapshot) -> bool:
    """Bring the target window to the foreground and restore focus cleanly without UIA stalls."""
    if not is_target_alive(snapshot):
        return False
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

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
        if target_tid and target_tid != cur_tid:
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
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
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
    """Write Unicode text to the Windows clipboard."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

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


def _send_ctrl_v() -> None:
    user32 = ctypes.windll.user32

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    VK_CONTROL = 0x11
    VK_V = 0x56

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]

    def make_key(vk: int, flags: int = 0) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
        return inp

    events = (INPUT * 4)(
        make_key(VK_CONTROL, 0),
        make_key(VK_V, 0),
        make_key(VK_V, KEYEVENTF_KEYUP),
        make_key(VK_CONTROL, KEYEVENTF_KEYUP),
    )
    user32.SendInput(4, events, ctypes.sizeof(INPUT))


def paste_text_preserving_clipboard(text: str) -> bool:
    """Save current clipboard text, paste new text via Ctrl+V, and restore clipboard."""
    prev_text = _read_clipboard_text()
    if not write_clipboard_text(text):
        return False
    time.sleep(0.02)
    _send_ctrl_v()
    time.sleep(0.14)
    if prev_text is not None:
        write_clipboard_text(prev_text)
    return True
