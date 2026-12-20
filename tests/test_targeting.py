"""Unit tests and Windows UIA probe test for targeting."""

import subprocess
import sys

from ptater.targeting import (
    TargetSnapshot,
    _read_clipboard_text,
    capture_focused_target,
    classify_uia_text_input,
    decide_delivery_action,
    get_cursor_monitor_work_rect,
    is_same_target,
    is_target_alive,
    write_clipboard_text,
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


def test_clipboard_roundtrip_and_fresh_process_64bit_read():
    prior = _read_clipboard_text()
    sentinel = "ptater-64bit-clipboard-check-123"
    try:
        assert write_clipboard_text(sentinel)
        assert _read_clipboard_text() == sentinel

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from ptater.targeting import _read_clipboard_text; print(_read_clipboard_text())",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == sentinel
    finally:
        if prior is not None:
            write_clipboard_text(prior)


def test_decide_delivery_action_text_input_only_rules():
    input_a = TargetSnapshot(
        hwnd=100,
        process_name="antigravity.exe",
        app_name="Antigravity",
        window_title="Antigravity",
        control_type="ComboBox",
        control_name="Message input",
        runtime_id=(1, 100),
        is_text_input=True,
    )
    mic_button = TargetSnapshot(
        hwnd=100,
        process_name="antigravity.exe",
        app_name="Antigravity",
        window_title="Antigravity",
        control_type="Button",
        control_name="Microphone",
        runtime_id=(1, 200),
        is_text_input=False,
    )
    input_b = TargetSnapshot(
        hwnd=200,
        process_name="notepad.exe",
        app_name="Notepad",
        window_title="notes.txt",
        control_type="Edit",
        runtime_id=(2, 100),
        is_text_input=True,
    )
    explorer_list = TargetSnapshot(
        hwnd=300,
        process_name="explorer.exe",
        app_name="File Explorer",
        window_title="Downloads",
        control_type="ListItem",
        runtime_id=(3, 100),
        is_text_input=False,
    )

    assert decide_delivery_action(input_a, input_a, True) == "paste_original"
    assert decide_delivery_action(input_a, mic_button, True) == "paste_original"
    assert decide_delivery_action(input_a, explorer_list, True) == "paste_original"
    assert decide_delivery_action(input_a, input_b, True) == "prompt_both"
    assert decide_delivery_action(input_a, input_b, False) == "prompt_closed_with_current"
    assert decide_delivery_action(explorer_list, input_b, True) == "paste_current"
    assert decide_delivery_action(explorer_list, explorer_list, True) == "prompt_copy_only"
    assert decide_delivery_action(input_a, explorer_list, False) == "prompt_copy_only"


def test_classify_uia_text_input_rejects_readonly_browser_documents_and_chrome():
    # Brave read-only web page Document exposes TextPattern alongside readonly state
    assert not classify_uia_text_input(
        control_type="Document",
        has_value_pattern=True,
        value_is_readonly=True,
        legacy_is_readonly=True,
        has_text_pattern=True,
        text_attr_readonly=None,
    )
    # Browser nav items, headings, groups, links, buttons, or generic panes even with TextPattern
    for ct in ("Group", "Text", "Custom", "Pane", "Hyperlink", "Button", "ListItem", "TreeItem", "MenuItem", "TabItem"):
        assert not classify_uia_text_input(
            control_type=ct,
            has_value_pattern=False,
            value_is_readonly=False,
            legacy_is_readonly=False,
            has_text_pattern=True,
        )
    # Read-only Edit or ComboBox
    assert not classify_uia_text_input(
        control_type="Edit",
        has_value_pattern=True,
        value_is_readonly=True,
        legacy_is_readonly=True,
        has_text_pattern=True,
    )
    assert not classify_uia_text_input(
        control_type="ComboBox",
        has_value_pattern=True,
        value_is_readonly=True,
        has_text_pattern=True,
    )
    # Generic Document without explicit editable confirmation is rejected
    assert not classify_uia_text_input(
        control_type="Document",
        has_value_pattern=False,
        value_is_readonly=None,
        legacy_is_readonly=False,
        has_text_pattern=True,
        text_attr_readonly=None,
    )

    # Real editable inputs
    assert classify_uia_text_input(
        control_type="Edit",
        has_value_pattern=True,
        value_is_readonly=False,
        legacy_is_readonly=False,
        has_text_pattern=True,
    )
    assert classify_uia_text_input(
        control_type="Document",
        has_value_pattern=False,
        value_is_readonly=None,
        legacy_is_readonly=False,
        has_text_pattern=True,
        text_attr_readonly=False,
    )
    assert classify_uia_text_input(
        control_type="ComboBox",
        has_value_pattern=True,
        value_is_readonly=False,
        has_text_pattern=True,
    )

    # Terminals allow Pane viewports, reject chrome buttons and tabs
    assert classify_uia_text_input(control_type="Pane", is_terminal=True)
    assert not classify_uia_text_input(control_type="TabItem", is_terminal=True)
    assert not classify_uia_text_input(control_type="Button", is_terminal=True)


def test_dictation_context_sanitizes_and_bounds_fields():
    from ptater.targeting import build_dictation_context

    snap = TargetSnapshot(
        hwnd=1,
        process_name="windowsterminal.exe",
        app_name="Windows Terminal",
        window_title="Dev\n\t" + ("A" * 200),
        control_name="Prompt\x00Input",
        is_text_input=True,
    )
    ctx = build_dictation_context(snap, text_before_caret=("prefix " * 60) + "tail word\u200b\n")
    assert ctx.app_name == "Windows Terminal"
    assert ctx.is_terminal is True
    assert "\n" not in ctx.window_title
    assert "\t" not in ctx.window_title
    assert len(ctx.window_title) <= 120
    assert ctx.control_name == "Prompt Input"
    assert "\u200b" not in ctx.text_before_caret
    assert ctx.text_before_caret.endswith("tail word")
    assert len(ctx.text_before_caret) <= 220

    empty_ctx = build_dictation_context(None)
    assert empty_ctx.app_name == ""
    assert empty_ctx.text_before_caret == ""


def test_bounded_uia_worker_skips_expired_tasks_and_send_ctrl_shift_v():
    import time
    from unittest.mock import patch
    from ptater import targeting

    # Expired task waiting behind slow task must NOT execute after timeout
    ran_stale = []
    worker = targeting._BoundedUIAWorker()
    assert worker.call(lambda _u: (time.sleep(0.12), "first")[1], timeout_s=0.03) is None
    assert worker.call(lambda _u: (ran_stale.append(True), "second")[1], timeout_s=0.02) is None
    time.sleep(0.16)
    # Give worker a moment to drain the queue
    assert worker.call(lambda _u: "ok", timeout_s=0.5) == "ok"
    assert ran_stale == []

    snap = TargetSnapshot(
        hwnd=123,
        process_name="alacritty.exe",
        app_name="Alacritty",
        window_title="bash",
        uia_element=object(),
    )
    targeting.release_target_snapshot(snap)
    assert snap.uia_element is None

    if sys.platform == "win32":
        from ptater import win32_api

        sent_counts: list[int] = []

        def fake_send_input(n, _events, _sz):
            sent_counts.append(int(n))
            return int(n)

        with (
            patch.object(win32_api.user32, "SendInput", side_effect=fake_send_input),
            patch.object(targeting, "_read_clipboard_text", return_value="old"),
            patch.object(targeting, "write_clipboard_text", return_value=True),
            patch.object(targeting.time, "sleep", lambda _s: None),
        ):
            assert targeting.paste_text_preserving_clipboard("hi", is_terminal=True, use_ctrl_shift_v=True) is True
            assert targeting.paste_text_preserving_clipboard("hi", is_terminal=True, use_ctrl_shift_v=False) is True
        assert sent_counts == [6, 4]


def test_is_target_alive_rejects_hidden_and_cloaked_windows_without_com():
    if sys.platform != "win32":
        return
    from unittest.mock import patch
    from ptater import targeting, win32_api

    class _ForbiddenCOM:
        def __getattr__(self, name):
            raise AssertionError(f"COM property {name} must not be accessed in is_target_alive")

    snap = TargetSnapshot(
        hwnd=4242,
        process_name="code.exe",
        app_name="VS Code",
        window_title="Editor",
        uia_element=_ForbiddenCOM(),
    )
    with (
        patch.object(win32_api.user32, "IsWindow", return_value=1),
        patch.object(win32_api.user32, "IsWindowVisible", return_value=0),
        patch.object(win32_api, "is_window_cloaked", return_value=False),
    ):
        assert is_target_alive(snap) is False

    with (
        patch.object(win32_api.user32, "IsWindow", return_value=1),
        patch.object(win32_api.user32, "IsWindowVisible", return_value=1),
        patch.object(win32_api, "is_window_cloaked", return_value=True),
    ):
        assert is_target_alive(snap) is False

    with (
        patch.object(win32_api.user32, "IsWindow", return_value=1),
        patch.object(win32_api.user32, "IsWindowVisible", return_value=1),
        patch.object(win32_api, "is_window_cloaked", return_value=False),
    ):
        assert is_target_alive(snap) is True


def test_refocus_target_returns_false_when_input_vanished_inside_open_window():
    if sys.platform != "win32":
        return
    from unittest.mock import patch
    from ptater import targeting, win32_api

    class _DeadElement:
        def SetFocus(self):
            raise OSError("element destroyed")

    snap = TargetSnapshot(
        hwnd=7777,
        process_name="chrome.exe",
        app_name="Google Chrome",
        window_title="App",
        control_type="Edit",
        control_name="Chat input",
        runtime_id=(1, 777),
        uia_element=_DeadElement(),
        is_text_input=True,
    )
    non_input_live = TargetSnapshot(
        hwnd=7777,
        process_name="chrome.exe",
        app_name="Google Chrome",
        window_title="App",
        control_type="Button",
        control_name="OK",
        runtime_id=(1, 999),
        is_text_input=False,
    )
    with (
        patch.object(targeting, "is_target_alive", return_value=True),
        patch.object(win32_api.user32, "IsIconic", return_value=0),
        patch.object(win32_api.user32, "GetForegroundWindow", return_value=7777),
        patch.object(win32_api.user32, "GetWindowThreadProcessId", return_value=1),
        patch.object(win32_api.user32, "AttachThreadInput", return_value=0),
        patch.object(win32_api.user32, "BringWindowToTop", return_value=1),
        patch.object(win32_api.user32, "SetForegroundWindow", return_value=1),
        patch.object(targeting, "capture_focused_target", return_value=non_input_live),
        patch.object(targeting.time, "sleep", lambda _s: None),
    ):
        assert targeting.refocus_target(snap) is False
