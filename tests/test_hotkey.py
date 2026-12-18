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
