"""Unit tests and Windows UIA probe test for targeting."""

from ptater.targeting import (
    TargetSnapshot,
    capture_focused_target,
    get_cursor_monitor_work_rect,
    is_same_target,
    is_target_alive,
)


def test_display_label_prefers_control_name_with_app():
    snap = TargetSnapshot(
        hwnd=100,
        process_name="Antigravity.exe",
        app_name="Antigravity",
        window_title="p-tater - Antigravity",
        control_type="Edit",
        control_name="Chat input",
    )
    assert snap.display_label == "Chat input in Antigravity"


def test_display_label_falls_back_to_window_title():
    snap = TargetSnapshot(
        hwnd=101,
        process_name="notepad.exe",
        app_name="Notepad",
        window_title="notes.txt - Notepad",
        control_type="Edit",
        control_name="",
    )
    assert snap.display_label == "notes.txt - Notepad"


def test_is_same_target_uses_hwnd_and_runtime_id():
    a = TargetSnapshot(
        hwnd=500,
        process_name="chrome.exe",
        app_name="Google Chrome",
        window_title="Docs",
        runtime_id=(42, 1, 9),
    )
    b = TargetSnapshot(
        hwnd=500,
        process_name="chrome.exe",
        app_name="Google Chrome",
        window_title="Docs",
        runtime_id=(42, 1, 9),
    )
    c = TargetSnapshot(
        hwnd=500,
        process_name="chrome.exe",
        app_name="Google Chrome",
        window_title="Docs",
        runtime_id=(42, 1, 10),
    )
    d = TargetSnapshot(
        hwnd=501,
        process_name="chrome.exe",
        app_name="Google Chrome",
        window_title="Docs",
        runtime_id=(42, 1, 9),
    )
    assert is_same_target(a, b)
    assert not is_same_target(a, c)
    assert not is_same_target(a, d)


def test_live_capture_focused_target_does_not_crash():
    # Smoke test that Win32 + bounded COM UIA binding runs without raising.
    snap = capture_focused_target()
    if snap is not None:
        assert isinstance(snap.display_label, str)
        assert snap.hwnd != 0
        if snap.monitor_work_rect is not None:
            l, t, r, b = snap.monitor_work_rect
            assert r > l and b > t


def test_is_target_alive_never_touches_cross_process_com():
    class _ForbiddenCOM:
        def __getattr__(self, name):
            raise AssertionError(f"COM property {name} must not be accessed in is_target_alive")

    snap = TargetSnapshot(
        hwnd=999999999,
        process_name="explorer.exe",
        app_name="File Explorer",
        window_title="Documents",
        uia_element=_ForbiddenCOM(),
    )
    assert is_target_alive(snap) is False
    assert get_cursor_monitor_work_rect() is not None
