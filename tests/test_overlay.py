"""Unit and live-widget tests for the detached orb + stream overlay."""

from pathlib import Path
import time

from PySide6.QtWidgets import QApplication

from ptater.ui.overlay import FloatingOverlay, compute_orb_center_for_rect, resolve_monitor_available_geometry


def _qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_compute_orb_center_on_multi_monitor_125_scale():
    # Exact 3-monitor 1.25x geometries:
    # Monitor 0: (0, 0, 2048, 1104) -> orb_cx = 1024
    # Monitor 1: (2560, 0, 2048, 1104) -> orb_cx = 3584
    # Monitor 2: (-2560, 0, 2048, 1104) -> orb_cx = -1536
    assert compute_orb_center_for_rect(0, 0, 2048, 1104) == (1024, 44)
    assert compute_orb_center_for_rect(2560, 0, 2048, 1104) == (3584, 44)
    assert compute_orb_center_for_rect(-2560, 0, 2048, 1104) == (-1536, 44)


def test_resolve_monitor_available_geometry_returns_valid_rect():
    _qt_app()
    geo = resolve_monitor_available_geometry(None)
    assert geo.width() > 0 and geo.height() > 0


def test_overlay_expand_retract_and_flash_strictly_restore_sizes():
    app = _qt_app()
    icon_path = Path(__file__).resolve().parent.parent / "assets" / "potato.png"
    ov = FloatingOverlay(icon_path=icon_path)
    try:
        ov.show_listening()
        app.processEvents()
        pad = ov._stream.PAD
        compact_size = (ov._stream.COMPACT_W + 2 * pad, ov._stream.COMPACT_H + 2 * pad)
        expanded_size = (ov._stream.EXPANDED_W + 2 * pad, ov._stream.EXPANDED_H + 2 * pad)
        confirm_size = (ov._stream.CONFIRM_W + 2 * pad, ov._stream.CONFIRM_H + 2 * pad)
        flash_size = (ov._stream.FLASH_W + 2 * pad, ov._stream.FLASH_H + 2 * pad)

        assert ov._orb.isVisible()
        assert ov._stream.isVisible()
        assert (ov._stream.width(), ov._stream.height()) == compact_size

        # Expand and wait for 190ms animation to settle
        ov._stream.expand_drawer()
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline and (ov._stream.width(), ov._stream.height()) != expanded_size:
            app.processEvents()
            time.sleep(0.015)
        assert (ov._stream.width(), ov._stream.height()) == expanded_size

        # Retract and assert OS window shrinks strictly back to compact_size
        ov._stream.retract_drawer()
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline and (ov._stream.width(), ov._stream.height()) != compact_size:
            app.processEvents()
            time.sleep(0.015)
        assert (ov._stream.width(), ov._stream.height()) == compact_size

        # Expand again, then transition directly to confirm delivery and status flash
        ov._stream.expand_drawer()
        ov._stream._size_anim.stop()
        ov._stream._set_exact_content_size(ov._stream.EXPANDED_W, ov._stream.EXPANDED_H)
        assert (ov._stream.width(), ov._stream.height()) == expanded_size

        ov.show_confirm_delivery(
            final_text="Ready to paste.",
            original_label="Message input in Antigravity",
            original_alive=True,
            current_label="notes.txt - Notepad",
        )
        app.processEvents()
        assert not ov._orb.isVisible()
        assert (ov._stream.width(), ov._stream.height()) == confirm_size

        ov.show_status_flash("Pasted")
        app.processEvents()
        assert (ov._stream.width(), ov._stream.height()) == flash_size
    finally:
        ov.close()


def test_wire_gain_and_adaptive_normalizer_quiet_and_noisy_mics():
    from ptater.ui.overlay import _WireLevelNormalizer, compute_wire_gain

    assert compute_wire_gain(0.0) == 0.0
    assert compute_wire_gain(0.001, noise_floor=0.001) == 0.0
    assert 0.10 <= compute_wire_gain(0.008, noise_floor=0.001, speech_span=0.025) <= 0.55
    assert compute_wire_gain(0.18, noise_floor=0.012, speech_span=0.025) == 1.0

    # Quiet microphone: 0.001 room floor -> 0.008 soft speech -> 0.08 loud peak
    quiet = _WireLevelNormalizer()
    for _ in range(10):
        idle_gain = quiet.update(0.001)
    assert idle_gain == 0.0
    normal_quiet_gain = quiet.update(0.008)
    assert 0.10 <= normal_quiet_gain <= 0.55
    assert quiet.update(0.08) == 1.0

    # Noisy microphone: 0.012 ambient floor -> 0.035 normal speech -> 0.18 loud peak
    noisy = _WireLevelNormalizer()
    for _ in range(15):
        noisy_idle = noisy.update(0.012)
    assert noisy_idle == 0.0
    normal_noisy_gain = noisy.update(0.035)
    assert 0.10 <= normal_noisy_gain <= 0.55
    assert noisy.update(0.18) == 1.0


def test_clamp_orb_center_keeps_orb_and_stream_locked_inside_monitor():
    from PySide6.QtCore import QRect
    from ptater.ui.overlay import clamp_orb_center

    avail = QRect(0, 0, 2048, 1104)
    assert clamp_orb_center(1024, -40, avail, 310, 40) == (1024, 44)
    assert clamp_orb_center(1024, 20, avail, 310, 40) == (1024, 44)
    assert clamp_orb_center(10, 100, avail, 310, 40) == (64, 100)
    assert clamp_orb_center(2000, 100, avail, 310, 40) == (1694, 100)
    assert clamp_orb_center(1024, 1050, avail, 370, 224) == (1024, 890)

    neg_avail = QRect(-2560, 0, 2048, 1104)
    assert clamp_orb_center(-2550, -10, neg_avail, 310, 40) == (-2496, 44)


def test_satellite_positions_exact_40px_parity_and_embedded_ui_tooltip():
    from pathlib import Path
    from PySide6.QtCore import QRect
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import QApplication
    from ptater.ui.overlay import FloatingOverlay, _OrbWindow, _StreamWindow

    app = QApplication.instance() or QApplication([])
    icon_png = Path(__file__).resolve().parent.parent / "assets" / "potato.png"
    ov = FloatingOverlay(icon_path=icon_png)
    try:
        assert isinstance(ov._orb._svg_renderer, QSvgRenderer)
        assert ov._orb._svg_renderer.isValid()
        assert 2 * int(_OrbWindow.ORB_RADIUS) == _StreamWindow.COMPACT_H == 40
        assert not hasattr(ov._stream, "_expand_btn")
        assert ov._orb._stop_btn.toolTip() == ""
        assert ov._orb._cancel_btn.toolTip() == ""
        assert ov._orb._stop_btn.tooltip_text == "Stop"
        assert ov._orb._cancel_btn.tooltip_text == "Cancel"

        ov._orb._position_satellites(1.0)
        cancel_cy = ov._orb._cancel_btn.y() + ov._orb._cancel_btn.height() // 2
        stop_cy = ov._orb._stop_btn.y() + ov._orb._stop_btn.height() // 2
        assert cancel_cy == 29
        assert stop_cy == 59

        ov._orb._stop_btn.hover_changed.emit(True)
        app.processEvents()
        assert ov._orb._tip_text == "Stop"
        assert ov._orb._tip_target is True

        ov._orb._cancel_btn.hover_changed.emit(True)
        app.processEvents()
        assert ov._orb._tip_text == "Cancel"

        ov._orb._cancel_btn.hover_changed.emit(False)
        app.processEvents()
        assert ov._orb._tip_target is False

        # 1) Populate 50 lines while compact, then expand -> snaps to bottom and follows new lines
        ov._stream.show_listening(960, 44, QRect(0, 0, 1920, 1040))
        app.processEvents()
        lines_50 = "\n".join(f"Line {i:02d} spoken sample text" for i in range(50))
        ov.update_live_transcript(lines_50, "sample text")
        app.processEvents()

        ov._stream.expand_drawer()
        ov._stream._size_anim.stop()
        ov._stream._on_size_anim_finished()
        app.processEvents()
        sb = ov._stream._raw_drawer.verticalScrollBar()
        assert sb.maximum() > 0
        assert sb.value() == sb.maximum()

        lines_55 = "\n".join(f"Line {i:02d} spoken sample text" for i in range(55))
        ov.update_live_transcript(lines_55, "sample text")
        app.processEvents()
        assert sb.value() == sb.maximum()

        # 2) Intentionally scroll up to 0 -> locks follow off and preserves scroll on new lines
        sb.setValue(0)
        app.processEvents()
        assert ov._stream._follow_raw_bottom is False
        assert sb.value() == 0

        lines_60 = "\n".join(f"Line {i:02d} spoken sample text" for i in range(60))
        ov.update_live_transcript(lines_60, "sample text")
        app.processEvents()
        assert sb.value() == 0

        # 3) Close and reopen -> resets follow to True and snaps back to live bottom
        ov._stream.retract_drawer()
        ov._stream._size_anim.stop()
        ov._stream._on_size_anim_finished()
        app.processEvents()
        assert ov._stream._follow_raw_bottom is True

        ov._stream.expand_drawer()
        ov._stream._size_anim.stop()
        ov._stream._on_size_anim_finished()
        app.processEvents()
        assert ov._stream._follow_raw_bottom is True
        assert sb.value() == sb.maximum()

        # 4) Further appended lines keep following at bottom
        lines_65 = "\n".join(f"Line {i:02d} spoken sample text" for i in range(65))
        ov.update_live_transcript(lines_65, "sample text")
        app.processEvents()
        assert sb.value() == sb.maximum()

        # 5) Confirm-delivery target cards preserve full long window/input labels without truncation
        orig_label = "Message input in Antigravity"
        curr_label = "Type an RCS message to Alex Tessler, David in Brave"
        ov.show_confirm_delivery(
            final_text="Ready to paste cleanly without truncating target labels.",
            original_label=orig_label,
            original_alive=True,
            current_label=curr_label,
            can_paste_original=True,
            can_paste_current=True,
        )
        app.processEvents()
        assert ov._stream._paste_orig_btn.target_label == orig_label
        assert ov._stream._paste_curr_btn.target_label == curr_label
        assert ov._stream._dismiss_btn._text == "Cancel"
        assert ov._stream._dismiss_btn._base_text == "Cancel"
    finally:
        ov.close()


def test_spectrum_normalizer_sensitivity_and_orb_spin():
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from ptater.audio import SAMPLE_RATE, extract_voice_bands
    from ptater.ui.overlay import _OrbWindow, _SpectrumNormalizer

    silent = np.zeros(512, dtype=np.float32)
    silent_bands = extract_voice_bands(silent, SAMPLE_RATE, 32)
    assert len(silent_bands) == 32
    assert all(b == 0.0 for b in silent_bands)

    t = np.arange(512, dtype=np.float32) / float(SAMPLE_RATE)
    vocal = (0.04 * np.sin(2.0 * np.pi * 240.0 * t) + 0.03 * np.sin(2.0 * np.pi * 920.0 * t)).astype(
        np.float32
    )
    vocal_bands = extract_voice_bands(vocal, SAMPLE_RATE, 32)
    assert len(vocal_bands) == 32
    assert max(vocal_bands) > 0.005

    norm = _SpectrumNormalizer(32)
    for _ in range(10):
        b_idle, e_idle = norm.update([0.0001] * 32)
    assert e_idle == 0.0
    assert all(v == 0.0 for v in b_idle)

    fan_hum = [0.0018] + [0.0001] * 31
    b_fan, e_fan = norm.update(fan_hum)
    assert e_fan == 0.0
    assert all(v == 0.0 for v in b_fan)

    b_soft, e_soft = norm.update([0.0025] * 32)
    assert e_soft > 0.35
    assert max(b_soft) > 0.35

    b_voice, e_voice = norm.update(vocal_bands)
    assert e_voice > 0.35
    assert max(b_voice) > 0.35

    app = QApplication.instance() or QApplication([])
    del app
    orb = _OrbWindow(icon_path=None)
    try:
        spin0 = orb._spin_angle
        orb._tick_wire()
        delta = orb._spin_angle - spin0
        assert 0.0 < delta < 0.01
    finally:
        orb.close()


def test_overlay_uses_strictly_neutral_monochrome_palette():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "ptater" / "ui" / "overlay.py").read_text(
        encoding="utf-8"
    )
    banned = ("#2E313B", "#31343D", "#17181D", "#8E919B", "#9A9DA8", "#16181D", "#24262E")
    for hx in banned:
        assert hx not in src
