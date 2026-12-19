from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication, QLabel, QSystemTrayIcon

from ptater.app import PTaterApp, _make_tray_icon, compute_tray_menu_pos
from ptater.config import AppConfig
from ptater.ui.settings_dialog import SettingsDialog


def _assert_inside(pos: tuple[int, int], w: int, h: int, avail: tuple[int, int, int, int], margin: int = 6) -> None:
    x, y = pos
    al, at, aw, ah = avail
    assert x >= al + margin
    assert y >= at + margin
    assert x + w <= al + aw - margin
    assert y + h <= at + ah - margin


def test_compute_tray_menu_pos_respects_all_taskbar_edges() -> None:
    menu_w, menu_h = 220, 260
    screen = (0, 0, 1920, 1080)

    # Bottom taskbar (48px)
    avail_bottom = (0, 0, 1920, 1032)
    _assert_inside(compute_tray_menu_pos(1750, 1060, menu_w, menu_h, avail_bottom, screen), menu_w, menu_h, avail_bottom)
    _assert_inside(compute_tray_menu_pos(1910, 1075, menu_w, menu_h, avail_bottom, screen), menu_w, menu_h, avail_bottom)
    _assert_inside(compute_tray_menu_pos(50, 1050, menu_w, menu_h, avail_bottom, screen), menu_w, menu_h, avail_bottom)

    # Top taskbar (48px)
    avail_top = (0, 48, 1920, 1032)
    _assert_inside(compute_tray_menu_pos(1750, 20, menu_w, menu_h, avail_top, screen), menu_w, menu_h, avail_top)

    # Left taskbar (64px)
    avail_left = (64, 0, 1856, 1080)
    _assert_inside(compute_tray_menu_pos(20, 900, menu_w, menu_h, avail_left, screen), menu_w, menu_h, avail_left)

    # Right taskbar (64px)
    avail_right = (0, 0, 1856, 1080)
    _assert_inside(compute_tray_menu_pos(1890, 950, menu_w, menu_h, avail_right, screen), menu_w, menu_h, avail_right)

    # Multi-monitor negative/offset screen coordinates with bottom taskbar
    screen2 = (1920, 0, 1920, 1080)
    avail2 = (1920, 0, 1920, 1032)
    _assert_inside(compute_tray_menu_pos(3800, 1065, menu_w, menu_h, avail2, screen2), menu_w, menu_h, avail2)


def test_settings_dialog_layout_updates_top_history_and_collapsed_advanced(tmp_path: Path) -> None:
    QApplication.instance() or QApplication([])
    with patch("ptater.ui.settings_dialog.list_input_devices", return_value=[]):
        dlg = SettingsDialog(AppConfig(), tmp_path)
    try:
        # Updates card is first in the scroll body.
        cards = [
            dlg._updates_card,
            dlg._hotkey_card,
            dlg._model_card,
            dlg._cleanup_card,
        ]
        ys = [c.y() for c in cards]
        dlg.show()
        QApplication.processEvents()
        ys = [c.mapTo(dlg, c.rect().topLeft()).y() for c in cards]
        assert ys[0] < ys[1] < ys[2] < ys[3]

        # History button emits open_history_requested.
        hits: list[bool] = []
        dlg.open_history_requested.connect(lambda: hits.append(True))
        dlg._history_btn.clicked.emit()
        assert hits == [True]

        # Advanced starts collapsed and expands cleanly; Hide Live Transcription is outside Advanced.
        assert dlg._cleanup_card.is_expanded() is False
        assert dlg._hide_live_transcription.isVisibleTo(dlg) is True
        assert dlg._cleanup_enabled.isVisibleTo(dlg) is False
        dlg._cleanup_card.set_expanded(True)
        QApplication.processEvents()
        assert dlg._cleanup_enabled.isVisibleTo(dlg) is True

        # No dev jargon anywhere in Settings labels.
        all_text = "\n".join(lbl.text() for lbl in dlg.findChildren(QLabel))
        for banned in ("CUDA", "Qwen2.5", "DeepFilterNet3"):
            assert banned not in all_text, f"Found banned dev jargon: {banned}"

        # Update-ready button switches text and enables sky-blue accent state.
        dlg.set_update_status("Update v1.3.0 ready", ready_version="1.3.0")
        assert dlg._check_updates_btn._text == "Restart to Update"
        assert dlg._check_updates_btn._accent is True
        dlg.set_update_status("Up to date", ready_version=None)
        assert dlg._check_updates_btn._text == "Check for Updates"
        assert dlg._check_updates_btn._accent is False
    finally:
        dlg.close()


def test_tray_icons_distinct_double_click_and_menu_contents(tmp_path: Path, monkeypatch) -> None:
    qt_app = QApplication.instance() or QApplication([])
    tray_png = Path(__file__).resolve().parent.parent / "assets" / "potato_tray.png"

    icons = {
        "idle": _make_tray_icon(tray_png, None, None),
        "listening": _make_tray_icon(tray_png, "#EF4444", None),
        "processing": _make_tray_icon(tray_png, "#F59E0B", None),
        "update": _make_tray_icon(tray_png, "#38BDF8", "up"),
        "error": _make_tray_icon(tray_png, "#EF4444", "!"),
    }
    raw_bytes: dict[str, bytes] = {}
    for name, ic in icons.items():
        assert not ic.isNull()
        img = ic.pixmap(QSize(32, 32)).toImage()
        raw_bytes[name] = bytes(img.bits())
    assert len(set(raw_bytes.values())) == 5

    monkeypatch.setattr("ptater.app.load_config", lambda: AppConfig())
    monkeypatch.setattr("ptater.app.HistoryStore", lambda: MagicMock())
    monkeypatch.setattr("ptater.app.ContextualGlossaryStore", lambda: MagicMock(as_prompt_entries=lambda: []))
    monkeypatch.setattr("ptater.app.create_asr_engine", lambda *_a, **_kw: MagicMock(is_loaded=False, model_name="parakeet", last_used_ts=0.0))
    monkeypatch.setattr("ptater.app.PurposeBuiltCleaner", lambda: MagicMock())
    monkeypatch.setattr("ptater.app.TwoStageCleanupPipeline", lambda *_a, **_kw: MagicMock(is_loaded=False, last_used_ts=0.0, tier_info=SimpleNamespace(total_vram_mb=0.0)))
    monkeypatch.setattr("ptater.app.NoiseSuppressor", lambda: MagicMock(is_loaded=False))
    monkeypatch.setattr("ptater.app.query_nvidia_vram_mb", lambda: None)
    monkeypatch.setattr("ptater.app.QSystemTrayIcon.show", lambda self: None)

    ctrl = PTaterApp(qt_app)
    try:
        # Menu has no Stage 2 Verbatim Cleanup item and Restart to Update is first with icon.
        actions = [a for a in ctrl._tray_menu.actions() if not a.isSeparator()]
        texts = [a.text() for a in actions]
        assert not any("Stage 2 Verbatim Cleanup" in t for t in texts)
        assert actions[0] is ctrl._update_action
        assert not ctrl._update_action.icon().isNull()

        # Double-click starts dictation when idle, does nothing when listening/processing, never opens History.
        hotkey_calls: list[str] = []
        history_calls: list[str] = []
        ctrl._on_hotkey_triggered = lambda: hotkey_calls.append("hit")  # type: ignore[method-assign]
        ctrl._open_history = lambda: history_calls.append("hist")  # type: ignore[method-assign]

        ctrl._state = "idle"
        ctrl._on_tray_activated(QSystemTrayIcon.ActivationReason.DoubleClick)
        assert hotkey_calls == ["hit"]
        assert history_calls == []

        ctrl._state = "listening"
        ctrl._on_tray_activated(QSystemTrayIcon.ActivationReason.DoubleClick)
        assert hotkey_calls == ["hit"]

        ctrl._state = "processing"
        ctrl._on_tray_activated(QSystemTrayIcon.ActivationReason.DoubleClick)
        assert hotkey_calls == ["hit"]
        assert history_calls == []
    finally:
        ctrl._idle_timer.stop()
        ctrl._update_timer.stop()
        ctrl._vram_monitor.stop()
        ctrl._overlay.close()
