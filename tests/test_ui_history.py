"""Unit tests for HistoryStore search/count and HistoryDialog UX overhaul."""

from datetime import datetime, timedelta, timezone
import os

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QLabel

from ptater.storage import HistoryStore
from ptater.ui.history_dialog import (
    HistoryDialog,
    format_app_badge,
    format_destination_label,
    format_detail_timestamp,
    format_duration,
    format_relative_date_group,
    format_short_time,
    format_word_count,
)


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_format_helpers_edge_cases():
    assert format_duration(0.0) == "<1s"
    assert format_duration(0.6) == "<1s"
    assert format_duration(12.4) == "12s"
    assert format_duration(60.0) == "1m"
    assert format_duration(102.0) == "1m 42s"
    assert format_duration(3840.0) == "1h 04m"

    assert format_word_count("") == "0 words"
    assert format_word_count("hello") == "1 word"
    assert format_word_count("one two   three") == "3 words"

    assert format_app_badge("Code.exe", "main.py - VS Code") == "Code"
    assert format_app_badge("", "Chat input in Antigravity") == "Antigravity"
    assert format_app_badge("unknown", "notes.txt") == "notes.txt"
    assert format_app_badge("", "") == "Unknown"

    assert format_destination_label("Antigravity.exe", "Antigravity") == "Sent to Antigravity"
    assert format_destination_label("Code.exe", "app.py - project") == "Sent to Code \u2014 app.py - project"
    assert format_destination_label("", "") == "Sent to Unknown"

    local_tz = datetime.now().astimezone().tzinfo
    now = datetime(2026, 12, 19, 14, 18, tzinfo=local_tz)
    assert format_short_time(now) == "2:18 PM"
    assert format_short_time(datetime(2026, 12, 19, 0, 5, tzinfo=local_tz)) == "12:05 AM"
    assert format_short_time(datetime(2026, 12, 19, 12, 0, tzinfo=local_tz)) == "12:00 PM"

    assert format_relative_date_group(now, now=now) == "Today"
    assert format_relative_date_group(now - timedelta(days=1), now=now) == "Yesterday"
    assert format_relative_date_group(now - timedelta(days=3), now=now) == "This Week"
    assert format_relative_date_group(datetime(2026, 11, 4, 9, 30, tzinfo=local_tz), now=now) == "Nov 4"
    assert format_relative_date_group(datetime(2025, 11, 4, 9, 30, tzinfo=local_tz), now=now) == "Nov 4, 2025"
    assert format_relative_date_group(None, now=now) == "Earlier"

    assert format_detail_timestamp(now, now=now) == "Today at 2:18 PM"
    assert format_detail_timestamp(datetime(2026, 12, 18, 9, 41, tzinfo=local_tz), now=now) == "Yesterday at 9:41 AM"
    assert format_detail_timestamp(datetime(2026, 11, 4, 16, 5, tzinfo=local_tz), now=now) == "Nov 4 at 4:05 PM"
    assert format_detail_timestamp(datetime(2025, 11, 4, 16, 5, tzinfo=local_tz), now=now) == "Nov 4, 2025 at 4:05 PM"


def test_history_store_search_escape_and_scale(tmp_path):
    store = HistoryStore(tmp_path / "search.db")
    store.add_entry(
        duration_s=5.0,
        target_app="Slack.exe",
        target_label="#engineering",
        mode="cleaned",
        raw_text="um check the 100% pass rate",
        cleaned_text="Check the 100% pass rate.",
    )
    store.add_entry(
        duration_s=4.0,
        target_app="Code.exe",
        target_label="auth_service.py",
        mode="cleaned",
        raw_text="fix foo_bar helper",
        cleaned_text="Fix foo_bar helper.",
    )
    store.add_entry(
        duration_s=3.0,
        target_app="Notepad.exe",
        target_label="scratch.txt",
        mode="cleaned",
        raw_text="fix fooxbar helper",
        cleaned_text="Fix fooxbar helper.",
    )

    assert store.count_entries() == 3
    pct_hits = store.search_entries("100%")
    assert len(pct_hits) == 1
    assert "100%" in pct_hits[0].cleaned_text

    underscore_hits = store.search_entries("foo_bar")
    assert len(underscore_hits) == 1
    assert "foo_bar" in underscore_hits[0].cleaned_text

    app_hits = store.search_entries("slack")
    assert len(app_hits) == 1
    assert app_hits[0].target_app == "Slack.exe"

    # Scale check over 500 entries
    for idx in range(520):
        store.add_entry(
            duration_s=1.5 + (idx % 30),
            target_app="Browser.exe",
            target_label=f"Tab {idx}",
            mode="cleaned",
            raw_text=f"raw note {idx}",
            cleaned_text=f"Cleaned note number {idx}.",
        )
    assert store.count_entries() == 523
    assert len(store.search_entries("", limit=500)) == 500
    assert len(store.search_entries("number 519", limit=500)) == 1


def _iso_days_ago(days: int, hour: int = 10, minute: int = 15) -> str:
    base = datetime.now().astimezone() - timedelta(days=days)
    dt = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return dt.isoformat(timespec="seconds")


def test_history_dialog_grouping_toggle_copy_and_no_dev_jargon(tmp_path, qapp, monkeypatch):
    copied: list[str] = []
    monkeypatch.setattr("ptater.ui.history_dialog.write_clipboard_text", lambda text: copied.append(text))

    store = HistoryStore(tmp_path / "ui.db")
    store.add_entry(
        duration_s=18.0,
        target_app="Notepad.exe",
        target_label="notes.txt",
        mode="cleaned",
        raw_text="uh older note raw",
        cleaned_text="Older note cleaned.",
        guardrail_notes="s2_context_llm; patch_rejected:foo",
        created_at=_iso_days_ago(1, 9, 30),
    )
    store.add_entry(
        duration_s=42.0,
        target_app="Antigravity.exe",
        target_label="Chat input in Antigravity",
        mode="cleaned",
        raw_text="um second today raw",
        cleaned_text="Second today cleaned.",
        guardrail_notes="s1_guardrail_fallback",
        created_at=_iso_days_ago(0, 11, 5),
    )
    store.add_entry(
        duration_s=12.0,
        target_app="Code.exe",
        target_label="history_dialog.py",
        mode="cleaned",
        raw_text="raw speech first today",
        cleaned_text="Cleaned speech first today.",
        guardrail_notes="s2_context_llm",
        created_at=_iso_days_ago(0, 14, 20),
    )

    dlg = HistoryDialog(store)
    assert dlg._model.header_labels() == ["Today", "Yesterday"]

    # Default view is Cleaned and top entry is selected (skipping Today header)
    first_row = dlg._list.currentIndex().row()
    assert first_row == 1
    assert dlg._reader_edit.toPlainText() == "Cleaned speech first today."

    # Copy copies active Cleaned view
    dlg._copy_current()
    assert copied[-1] == "Cleaned speech first today."

    # Switch to Raw view and copy
    dlg._view_toggle.set_current_index(1, emit=True)
    assert dlg._reader_edit.toPlainText() == "raw speech first today"
    dlg._copy_current()
    assert copied[-1] == "raw speech first today"

    # Arrow down skips Yesterday header cleanly
    down_event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
    dlg._list.keyPressEvent(down_event)
    assert dlg._model.entry_at(dlg._list.currentIndex().row()).cleaned_text == "Second today cleaned."
    dlg._list.keyPressEvent(down_event)
    assert dlg._model.entry_at(dlg._list.currentIndex().row()).cleaned_text == "Older note cleaned."

    # Zero developer jargon anywhere in visible QLabel text
    forbidden = ("Guardrail", "Pipeline:", "RAW SPEECH TRANSCRIPT", "CLEANED OUTPUT", "s2_context_llm", "Mode:")
    all_labels = [lbl.text() for lbl in dlg.findChildren(QLabel)]
    for text in all_labels:
        for bad in forbidden:
            assert bad not in text, f"Unexpected dev string {bad!r} in label {text!r}"

    # Settings button emits signal
    settings_emitted: list[bool] = []
    dlg.open_settings_requested.connect(lambda: settings_emitted.append(True))
    dlg._settings_btn.clicked.emit()
    assert settings_emitted == [True]
    dlg.close()


def test_history_dialog_search_clear_and_delete_preserves_context(tmp_path, qapp):
    store = HistoryStore(tmp_path / "search_ui.db")
    for idx in range(5):
        store.add_entry(
            duration_s=10.0 + idx,
            target_app="AlphaApp.exe" if idx in (1, 2, 3) else "BetaApp.exe",
            target_label=f"Window {idx}",
            mode="cleaned",
            raw_text=f"raw {idx}",
            cleaned_text=f"Entry alpha number {idx}." if idx in (1, 2, 3) else f"Other beta {idx}.",
            created_at=_iso_days_ago(0, 10 + idx, 0),
        )

    dlg = HistoryDialog(store)
    assert dlg._count_label.text() == "5 transcripts"

    # Search filters list
    dlg._search_input.setText("alpha")
    dlg._apply_filter()
    assert dlg._count_label.text() == "3 of 5 matching"
    assert dlg._list_stack.currentIndex() == 0

    # Move to middle result (index 2 in filtered: rows are header=0, entry3=1, entry2=2, entry1=3)
    dlg._list.setCurrentIndex(dlg._model.index(2, 0))
    assert "number 2" in dlg._current_entry().cleaned_text

    # Delete middle entry preserves search filter and selects adjacent entry (number 1)
    dlg._delete_current()
    assert dlg._search_input.text() == "alpha"
    assert dlg._count_label.text() == "2 of 4 matching"
    assert "number 1" in dlg._current_entry().cleaned_text

    # Unmatched query shows empty search state with Clear Search
    dlg._search_input.setText("zzzz_nonexistent")
    dlg._apply_filter()
    assert dlg._list_stack.currentIndex() == 1
    assert dlg._reader_stack.currentIndex() == 1
    assert dlg._clear_search_btn.isHidden() is False
    assert dlg._copy_btn.isEnabled() is False
    assert dlg._delete_btn.isEnabled() is False

    # Clear Search restores full list
    dlg._clear_search_btn.clicked.emit()
    assert dlg._search_input.text() == ""
    assert dlg._count_label.text() == "4 transcripts"
    assert dlg._list_stack.currentIndex() == 0
    assert dlg._reader_stack.currentIndex() == 0
    dlg.close()
