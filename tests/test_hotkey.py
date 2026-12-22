"""Unit tests for DoubleTapDetector and ChordDetector."""

from ptater.hotkey import ChordDetector, DoubleTapDetector, resolve_vk


def test_double_tap_rctrl_fires_cleanly():
    rctrl = resolve_vk("rctrl")
    det = DoubleTapDetector(rctrl, threshold_ms=380, max_hold_ms=300)

    assert not det.process_event(rctrl, True, 1.00)
    assert not det.process_event(rctrl, False, 1.08)
    assert not det.process_event(rctrl, True, 1.22)
    assert det.process_event(rctrl, False, 1.29)


def test_double_tap_rejects_rctrl_c_rctrl_v_shortcuts():
    rctrl = resolve_vk("rctrl")
    c_vk = resolve_vk("c")
    v_vk = resolve_vk("v")
    det = DoubleTapDetector(rctrl, threshold_ms=380, max_hold_ms=300)

    assert not det.process_event(rctrl, True, 1.00)
    assert not det.process_event(c_vk, True, 1.04)
    assert not det.process_event(c_vk, False, 1.08)
    assert not det.process_event(rctrl, False, 1.12)
    assert not det.process_event(rctrl, True, 1.20)
    assert not det.process_event(v_vk, True, 1.24)
    assert not det.process_event(v_vk, False, 1.28)
    assert not det.process_event(rctrl, False, 1.32)


def test_double_tap_rejects_intervening_key_between_taps():
    rctrl = resolve_vk("rctrl")
    a_vk = resolve_vk("a")
    det = DoubleTapDetector(rctrl, threshold_ms=380, max_hold_ms=300)

    assert not det.process_event(rctrl, True, 1.00)
    assert not det.process_event(rctrl, False, 1.06)
    assert not det.process_event(a_vk, True, 1.12)
    assert not det.process_event(a_vk, False, 1.16)
    assert not det.process_event(rctrl, True, 1.20)
    assert not det.process_event(rctrl, False, 1.26)


def test_double_tap_rejects_slow_gap_and_long_hold():
    rctrl = resolve_vk("rctrl")
    det = DoubleTapDetector(rctrl, threshold_ms=350, max_hold_ms=250)

    # Slow gap (> 350ms)
    assert not det.process_event(rctrl, True, 1.00)
    assert not det.process_event(rctrl, False, 1.06)
    assert not det.process_event(rctrl, True, 1.55)
    assert not det.process_event(rctrl, False, 1.60)

    # Long hold on first tap (> 250ms)
    assert not det.process_event(rctrl, True, 2.00)
    assert not det.process_event(rctrl, False, 2.40)
    assert not det.process_event(rctrl, True, 2.48)
    assert not det.process_event(rctrl, False, 2.54)


def test_chord_detector_fires_once_per_press():
    det = ChordDetector("ctrl+alt+space")
    lctrl = resolve_vk("lctrl")
    lalt = resolve_vk("lalt")
    space = resolve_vk("space")

    assert not det.process_event(lctrl, True)
    assert not det.process_event(lalt, True)
    assert det.process_event(space, True)
    # Key repeat while held must not re-fire
    assert not det.process_event(space, True)
    assert not det.process_event(space, False)
    assert det.process_event(space, True)



def test_build_detector_modes_and_vk_helpers():
    from ptater.hotkey import (
        build_detector,
        format_hotkey_display,
        normalize_hotkey_mode,
        vk_to_key_name,
    )

    assert normalize_hotkey_mode("SINGLE_KEY") == "single_key"
    assert normalize_hotkey_mode("chord") == "chord"
    assert normalize_hotkey_mode("unknown") == "double_tap"

    assert vk_to_key_name(resolve_vk("rctrl")) == "rctrl"
    assert vk_to_key_name(resolve_vk("f9")) == "f9"
    assert vk_to_key_name(resolve_vk("space")) == "space"
    assert format_hotkey_display("double_tap", "rctrl") == "Double-tap RCtrl"
    assert format_hotkey_display("single_key", "f9") == "F9"
    assert format_hotkey_display("chord", "lctrl+lalt+space") == "LCtrl + LAlt + Space"

    single_det = build_detector("single_key", "f9")
    assert single_det.process_event(resolve_vk("f9"), True)
    assert not single_det.process_event(resolve_vk("f9"), False)

    chord_det = build_detector("chord", "rshift+lctrl+f9")
    assert not chord_det.process_event(resolve_vk("rshift"), True)
    assert not chord_det.process_event(resolve_vk("lctrl"), True)
    assert chord_det.process_event(resolve_vk("f9"), True)


def test_chord_detector_recovers_from_stuck_modifier_and_timestamp_expiry():
    lctrl = resolve_vk("lctrl")
    space = resolve_vk("space")

    # Timestamp aging (>12s) drops stale modifier without key-up
    det = ChordDetector("lctrl+space")
    assert not det.process_event(lctrl, True, 1.0)
    assert not det.process_event(space, True, 20.0)

    # Live Win32 key-down probe drops stuck modifier immediately if no longer physically held
    physically_down: set[int] = {lctrl}
    det_probe = ChordDetector("lctrl+space", is_vk_down_fn=lambda vk: vk in physically_down)
    assert not det_probe.process_event(lctrl, True, 1.0)
    physically_down.clear()  # Missed key-up across UAC / lock screen
    assert not det_probe.process_event(space, True, 2.0)


def test_normalize_win32_vk_layouts_and_dedicated_keys():
    from ptater.hotkey import normalize_win32_vk

    # Korean 101-key Type 1 (kbd101a): physical RCtrl -> VK_HANJA (0x19), RAlt -> VK_HANGUL (0x15)
    assert normalize_win32_vk(0x19, 0x1D, 0x01) == 0xA3
    assert normalize_win32_vk(0x15, 0x38, 0x01) == 0xA5
    # Also handles stripped extended flag (e.g. Qt nativeScanCode)
    assert normalize_win32_vk(0x19, 0x1D, 0x00) == 0xA3
    assert normalize_win32_vk(0x15, 0x38, 0x00) == 0xA5

    # Korean 101-key Type 2 (kbd101b): swapped RCtrl -> VK_HANGUL, RAlt -> VK_HANJA
    assert normalize_win32_vk(0x15, 0x1D, 0x01) == 0xA3
    assert normalize_win32_vk(0x19, 0x38, 0x01) == 0xA5

    # Native Korean 103/106-key (kbd103): dedicated Hanja (0xF1) and Hangul (0xF2) stay untouched
    assert normalize_win32_vk(0x19, 0xF1, 0x01) == 0x19
    assert normalize_win32_vk(0x15, 0xF2, 0x01) == 0x15
    assert normalize_win32_vk(0xA3, 0x1D, 0x01) == 0xA3
    assert normalize_win32_vk(0xA5, 0x38, 0x01) == 0xA5

    # Japanese 106/109: IME-remapped CapsLock (0xF0) and Grave (0xF3/0xF4); dedicated Henkan untouched
    assert normalize_win32_vk(0xF0, 0x3A, 0x00) == 0x14
    assert normalize_win32_vk(0xF3, 0x29, 0x00) == 0xC0
    assert normalize_win32_vk(0xF4, 0x29, 0x00) == 0xC0
    assert normalize_win32_vk(0x1C, 0x79, 0x00) == 0x1C  # Henkan (VK_CONVERT) stays untouched

    # UK VK_OEM_8 (0xDF) at physical Grave scan code 0x29
    assert normalize_win32_vk(0xDF, 0x29, 0x00) == 0xC0

    # AltGr synthetic phantom LCtrl (scan 0x21D) dropped; real LCtrl (0x1D) preserved
    assert normalize_win32_vk(0xA2, 0x21D, 0x00) is None
    assert normalize_win32_vk(0xA2, 0x1D, 0x00) == 0xA2

    # Generic modifiers split to left/right by scan code / extended flag
    assert normalize_win32_vk(0x11, 0x1D, 0x01) == 0xA3
    assert normalize_win32_vk(0x11, 0x1D, 0x00) == 0xA2
    assert normalize_win32_vk(0x12, 0x38, 0x01) == 0xA5
    assert normalize_win32_vk(0x12, 0x38, 0x00) == 0xA4
    assert normalize_win32_vk(0x10, 0x36, 0x00) == 0xA1
    assert normalize_win32_vk(0x10, 0x2A, 0x00) == 0xA0

    # Latin layouts and VK remappers stay untouched when VK is already recognized
    assert normalize_win32_vk(ord("A"), 0x10, 0x00) == ord("A")  # AZERTY A on physical Q
    assert normalize_win32_vk(ord("Z"), 0x15, 0x00) == ord("Z")  # QWERTZ Z on physical Y
    assert normalize_win32_vk(0xA2, 0x3A, 0x00) == 0xA2  # CapsLock remapped to LCtrl

    # Non-extended numpad scan code must not be forced to navigation VK
    assert normalize_win32_vk(0xE5, 0x47, 0x00) == 0xE5
    assert normalize_win32_vk(0xE5, 0x47, 0x01) == 0x24  # Extended Home


def test_global_hotkey_listener_korean_altgr_and_raw_vk_chord_probe():
    from ptater.hotkey import GlobalHotkeyListener

    # Double-tap RCtrl under Korean kbd101a triggers
    listener = GlobalHotkeyListener("double_tap", "rctrl", 380, lambda: None)
    assert not listener._handle_win32_key_event(0x19, 0x1D, 0x01, True, 1.00)
    assert not listener._handle_win32_key_event(0x19, 0x1D, 0x01, False, 1.08)
    assert not listener._handle_win32_key_event(0x19, 0x1D, 0x01, True, 1.22)
    assert listener._handle_win32_key_event(0x19, 0x1D, 0x01, False, 1.29)

    # Dedicated 106-key Korean Hanja (0xF1) does NOT trigger a Right Ctrl listener
    listener2 = GlobalHotkeyListener("double_tap", "rctrl", 380, lambda: None)
    assert not listener2._handle_win32_key_event(0x19, 0xF1, 0x01, True, 1.00)
    assert not listener2._handle_win32_key_event(0x19, 0xF1, 0x01, False, 1.08)
    assert not listener2._handle_win32_key_event(0x19, 0xF1, 0x01, True, 1.22)
    assert not listener2._handle_win32_key_event(0x19, 0xF1, 0x01, False, 1.29)

    # Double-tap RAlt with interleaved European AltGr synthetic LCtrl (0xA2, 0x21D) triggers
    alt_listener = GlobalHotkeyListener("double_tap", "ralt", 380, lambda: None)
    assert not alt_listener._handle_win32_key_event(0xA2, 0x21D, 0x00, True, 1.00)
    assert not alt_listener._handle_win32_key_event(0xA5, 0x38, 0x01, True, 1.00)
    assert not alt_listener._handle_win32_key_event(0xA2, 0x21D, 0x00, False, 1.08)
    assert not alt_listener._handle_win32_key_event(0xA5, 0x38, 0x01, False, 1.08)
    assert not alt_listener._handle_win32_key_event(0xA2, 0x21D, 0x00, True, 1.22)
    assert not alt_listener._handle_win32_key_event(0xA5, 0x38, 0x01, True, 1.22)
    assert not alt_listener._handle_win32_key_event(0xA2, 0x21D, 0x00, False, 1.29)
    assert alt_listener._handle_win32_key_event(0xA5, 0x38, 0x01, False, 1.29)

    # Chord rctrl+space under Korean kbd101a tracks raw VK 0x19 when 0xA3 reports False
    raw_down: set[int] = set()
    chord_listener = GlobalHotkeyListener("chord", "rctrl+space", 380, lambda: None)
    chord_listener._raw_vk_probe = lambda vk: vk in raw_down
    chord_listener._vk_probe = chord_listener._is_vk_down_with_raw
    chord_listener.reconfigure("chord", "rctrl+space", 380)

    raw_down.add(0x19)  # Windows reports only VK_HANJA (0x19) down, not VK_RCONTROL (0xA3)
    assert not chord_listener._handle_win32_key_event(0x19, 0x1D, 0x01, True, 1.00)
    raw_down.add(0x20)
    assert chord_listener._handle_win32_key_event(0x20, 0x39, 0x00, True, 1.10)
    chord_listener._handle_win32_key_event(0x20, 0x39, 0x00, False, 1.15)
    raw_down.clear()  # Simulate missed key-up on 0x19; probe sees neither 0xA3 nor 0x19 down
    assert not chord_listener._handle_win32_key_event(0x20, 0x39, 0x00, True, 2.00)
