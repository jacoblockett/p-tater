"""Tests for interactive hotkey capture input and conditional Settings UI rows."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

from ptater.config import AppConfig
from ptater.ui.settings_dialog import SettingsDialog, _HotkeyCaptureInput


def test_hotkey_capture_input_single_key_and_ordered_chord_rules():
    app = QApplication.instance() or QApplication([])
    del app
    cap = _HotkeyCaptureInput()

    # Double tap & single key only allow 1 key
    cap.set_mode("double_tap")
    cap.handle_key_press("rctrl")
    assert cap.value() == "rctrl"
    cap.handle_key_press("f9")
    assert cap.value() == "f9"
    cap.handle_key_release("rctrl")
    cap.handle_key_release("f9")

    cap.set_mode("single_key")
    cap.handle_key_press("lalt")
    cap.handle_key_press("space")
    assert cap.value() == "space"
    cap.handle_key_release("lalt")
    cap.handle_key_release("space")

    # Chord records up to 3 keys in exact input order while held
    cap.set_mode("chord")
    cap.handle_key_press("lctrl")
    cap.handle_key_press("lalt")
    cap.handle_key_press("space")
    cap.handle_key_press("k")  # 4th held key ignored
    assert cap.value() == "lctrl+lalt+space"

    # Holding some keys and pressing another still preserves capped 3-key chord until full release
    cap.handle_key_release("k")
    cap.handle_key_release("space")
    cap.handle_key_release("lalt")
    cap.handle_key_release("lctrl")

    # Once all keys are released, next press overwrites previous chord cleanly
    cap.handle_key_press("rshift")
    assert cap.value() == "rshift"
    cap.handle_key_press("f9")
    assert cap.value() == "rshift+f9"


def test_settings_hides_double_tap_window_outside_double_tap_mode_while_preserving_value(tmp_path):
    app = QApplication.instance() or QApplication([])

    cfg = AppConfig(hotkey_mode="double_tap", hotkey_key="rctrl", double_tap_ms=420)
    dlg = SettingsDialog(cfg, tmp_path)
    try:
        # Visible in double_tap mode
        assert not dlg._double_tap_ms.isHidden()
        assert dlg._hotkey_mode.findData("double_tap") >= 0
        assert dlg._hotkey_mode.findData("single_key") >= 0
        assert dlg._hotkey_mode.findData("chord") >= 0

        # Switching to single_key hides Double-Tap Window cleanly
        dlg._hotkey_mode.setCurrentIndex(dlg._hotkey_mode.findData("single_key"))
        app.processEvents()
        assert dlg._double_tap_ms.isHidden()

        # Switching to chord keeps Double-Tap Window hidden and captures 3-key ordered chord
        dlg._hotkey_mode.setCurrentIndex(dlg._hotkey_mode.findData("chord"))
        app.processEvents()
        assert dlg._double_tap_ms.isHidden()
        dlg._hotkey_input.handle_key_press("lctrl")
        dlg._hotkey_input.handle_key_press("lalt")
        dlg._hotkey_input.handle_key_press("space")
        dlg._on_save()

        assert cfg.hotkey_mode == "chord"
        assert cfg.hotkey_key == "lctrl+lalt+space"
        # Disk value retained even though hidden
        assert cfg.double_tap_ms == 420
    finally:
        dlg.close()


def test_win32_left_vs_right_ctrl_alt_shift_press_and_release_resolution():
    from ptater.ui.settings_dialog import _resolve_qt_key_press, _resolve_qt_key_release

    down: set[int] = set()
    probe = lambda vk: vk in down  # noqa: E731

    # Generic Win32 VK codes (0x11/0x12/0x10) with stripped 8-bit scan codes
    down = {0xA3}
    assert _resolve_qt_key_press(0x11, 0x1D, [], is_vk_down=probe) == "rctrl"
    down.clear()
    assert _resolve_qt_key_release(0x11, 0x1D, ["rctrl"], is_vk_down=probe) == "rctrl"

    down = {0xA2}
    assert _resolve_qt_key_press(0x11, 0x1D, [], is_vk_down=probe) == "lctrl"
    down.clear()
    assert _resolve_qt_key_release(0x11, 0x1D, ["lctrl"], is_vk_down=probe) == "lctrl"

    down = {0xA5}
    assert _resolve_qt_key_press(0x12, 0x38, [], is_vk_down=probe) == "ralt"
    down.clear()
    assert _resolve_qt_key_release(0x12, 0x38, ["ralt"], is_vk_down=probe) == "ralt"

    down = {0xA4}
    assert _resolve_qt_key_press(0x12, 0x38, [], is_vk_down=probe) == "lalt"
    down.clear()
    assert _resolve_qt_key_release(0x12, 0x38, ["lalt"], is_vk_down=probe) == "lalt"

    down = {0xA1}
    assert _resolve_qt_key_press(0x10, 0x2A, [], is_vk_down=probe) == "rshift"
    down.clear()
    assert _resolve_qt_key_release(0x10, 0x2A, ["rshift"], is_vk_down=probe) == "rshift"

    # Holding LCtrl and then pressing RCtrl resolves both sides and releases RCtrl accurately
    down = {0xA2}
    assert _resolve_qt_key_press(0x11, 0x1D, [], is_vk_down=probe) == "lctrl"
    down = {0xA2, 0xA3}
    assert _resolve_qt_key_press(0x11, 0x1D, ["lctrl"], is_vk_down=probe) == "rctrl"
    down = {0xA2}
    assert _resolve_qt_key_release(0x11, 0x1D, ["lctrl", "rctrl"], is_vk_down=probe) == "rctrl"


def test_hotkey_capture_accepts_tab_key():
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    app = QApplication.instance() or QApplication([])
    cap = _HotkeyCaptureInput()
    cap.show()
    cap.setFocus()
    app.processEvents()
    try:
        cap.set_mode("single_key")
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier, 15, 0x09, 0)
        assert cap.event(ev) is True
        assert cap.value() == "tab"
    finally:
        cap.close()


def test_settings_enforces_long_pause_above_sentence_pause(tmp_path):
    _ = QApplication.instance() or QApplication([])
    cfg = AppConfig(pause_threshold_s=0.75, long_pause_threshold_s=1.80)
    dlg = SettingsDialog(cfg, tmp_path)
    try:
        dlg._pause_s.setValue(2.00)
        dlg._long_pause_s.setValue(1.50)
        dlg._on_save()
        assert cfg.pause_threshold_s == 2.00
        assert cfg.long_pause_threshold_s >= 2.10
    finally:
        dlg.close()


def test_settings_persists_mic_by_stable_name_and_keeps_disconnected_entry(tmp_path, monkeypatch):
    _ = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        "ptater.ui.settings_dialog.list_input_devices",
        lambda: [(3, "USB Studio Mic"), (7, "Built-in Array")],
    )

    cfg = AppConfig(input_device="USB Studio Mic")
    dlg = SettingsDialog(cfg, tmp_path)
    try:
        assert dlg._mic_combo.currentData() == "USB Studio Mic"
        dlg._on_save()
        assert cfg.input_device == "USB Studio Mic"
    finally:
        dlg.close()

    # Legacy integer config resolves to device name
    cfg_legacy = AppConfig(input_device=7)
    dlg_legacy = SettingsDialog(cfg_legacy, tmp_path)
    try:
        assert dlg_legacy._mic_combo.currentData() == "Built-in Array"
        dlg_legacy._on_save()
        assert cfg_legacy.input_device == "Built-in Array"
    finally:
        dlg_legacy.close()

    # Disconnected mic keeps "(Disconnected)" entry rather than resetting to default
    cfg_missing = AppConfig(input_device="Unplugged Headset")
    dlg_missing = SettingsDialog(cfg_missing, tmp_path)
    try:
        assert dlg_missing._mic_combo.currentData() == "Unplugged Headset"
        assert "Disconnected" in dlg_missing._mic_combo.currentText()
        dlg_missing._on_save()
        assert cfg_missing.input_device == "Unplugged Headset"
    finally:
        dlg_missing.close()


def test_win32_settings_capture_normalizes_ime_and_uk_keys():
    from ptater.ui.settings_dialog import _resolve_qt_key_press, _resolve_qt_key_release

    probe = lambda _vk: False  # noqa: E731

    # Korean 101-key Type 1 (extended and stripped scan codes)
    assert _resolve_qt_key_press(0x19, 0x11D, [], is_vk_down=probe) == "rctrl"
    assert _resolve_qt_key_release(0x19, 0x11D, ["rctrl"], is_vk_down=probe) == "rctrl"
    assert _resolve_qt_key_press(0x19, 0x1D, [], is_vk_down=probe) == "rctrl"
    assert _resolve_qt_key_press(0x15, 0x138, [], is_vk_down=probe) == "ralt"
    assert _resolve_qt_key_release(0x15, 0x138, ["ralt"], is_vk_down=probe) == "ralt"
    assert _resolve_qt_key_press(0x15, 0x38, [], is_vk_down=probe) == "ralt"

    # Korean 101-key Type 2 (swapped)
    assert _resolve_qt_key_press(0x15, 0x1D, [], is_vk_down=probe) == "rctrl"
    assert _resolve_qt_key_press(0x19, 0x38, [], is_vk_down=probe) == "ralt"

    # Dedicated 106-key Korean Hanja/Hangul remain unmapped
    assert _resolve_qt_key_press(0x19, 0xF1, [], is_vk_down=probe) is None
    assert _resolve_qt_key_press(0x15, 0xF2, [], is_vk_down=probe) is None

    # Japanese CapsLock/Grave and UK VK_OEM_8
    assert _resolve_qt_key_press(0xF0, 0x3A, [], is_vk_down=probe) == "capslock"
    assert _resolve_qt_key_press(0xF3, 0x29, [], is_vk_down=probe) == "grave"
    assert _resolve_qt_key_press(0xDF, 0x29, [], is_vk_down=probe) == "grave"
