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
