"""Windows UI Automation and Win32 target detection, focus restoration, and clipboard-preserving paste."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
import time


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


_UIA_CLIENT = None


def _get_uia_client():
    global _UIA_CLIENT
    if _UIA_CLIENT is not None:
        return _UIA_CLIENT
    try:
        import comtypes
        import comtypes.client

        try:
            comtypes.CoInitialize()
        except OSError:
            pass
        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        _UIA_CLIENT = comtypes.client.CreateObject(
            uia_mod.CUIAutomation,
            interface=uia_mod.IUIAutomation,
        )
        return _UIA_CLIENT
    except Exception:
        return None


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
    """Capture the active Win32 window and focused UI Automation element."""
    user32 = ctypes.windll.user32
    hwnd = int(user32.GetForegroundWindow() or 0)
    if not hwnd:
        return None

    process_name = _get_process_name(hwnd)
    app_name = friendly_app_name(process_name)
    window_title = _get_window_title(hwnd)

    control_type = ""
    control_name = ""
    automation_id = ""
    runtime_id: tuple[int, ...] | None = None
    uia_element = None

    uia = _get_uia_client()
    if uia is not None:
        try:
            elem = uia.GetFocusedElement()
            if elem is not None:
                uia_element = elem
                try:
                    ct_id = int(elem.CurrentControlType)
                    control_type = _UIA_CONTROL_TYPE_NAMES.get(ct_id, str(ct_id))
                except Exception:
                    pass
                try:
                    control_name = str(elem.CurrentName or "").strip()
                except Exception:
                    pass
                try:
                    automation_id = str(elem.CurrentAutomationId or "").strip()
                except Exception:
                    pass
                try:
                    rid = elem.GetRuntimeId()
                    if rid:
                        runtime_id = tuple(int(x) for x in rid)
                except Exception:
                    pass
        except Exception:
            pass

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
    )


def is_target_alive(snapshot: TargetSnapshot | None) -> bool:
    """Return True if the captured window and UIA element are still alive."""
    if snapshot is None or not snapshot.hwnd:
        return False
    user32 = ctypes.windll.user32
    if not user32.IsWindow(snapshot.hwnd):
        return False
    if snapshot.uia_element is not None:
        try:
            _ = snapshot.uia_element.CurrentProcessId
        except Exception:
            return False
    return True


def refocus_target(snapshot: TargetSnapshot) -> bool:
    """Bring the target window to the foreground and restore focus to the captured element."""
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
        try:
            snapshot.uia_element.SetFocus()
        except Exception:
            pass

    time.sleep(0.05)
    return int(user32.GetForegroundWindow() or 0) == snapshot.hwnd


CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


def _read_clipboard_text() -> str | None:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
        return None
    if not user32.OpenClipboard(None):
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


def write_clipboard_text(text: str) -> bool:
    """Write Unicode text to the Windows clipboard."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE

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
