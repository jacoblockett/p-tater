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
    assert clamp_orb_center(2000, 100, avail, 310, 40) == (1686, 100)
    assert clamp_orb_center(1024, 1050, avail, 370, 224) == (1024, 890)

    neg_avail = QRect(-2560, 0, 2048, 1104)
    assert clamp_orb_center(-2550, -10, neg_avail, 310, 40) == (-2496, 44)


def test_satellite_positions_and_no_compact_expand_arrow():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from ptater.ui.overlay import FloatingOverlay

    app = QApplication.instance() or QApplication([])
    del app
    ov = FloatingOverlay(icon_path=None)
    assert not hasattr(ov._stream, "_expand_btn")
    assert ov._orb.testAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips) is True
    assert ov._orb._stop_btn.testAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips) is True
    assert ov._orb._stop_btn.toolTip() == "Stop Recording"
    ov._orb._position_satellites(1.0)
    cancel_cy = ov._orb._cancel_btn.y() + ov._orb._cancel_btn.height() // 2
    stop_cy = ov._orb._stop_btn.y() + ov._orb._stop_btn.height() // 2
    assert cancel_cy == 35
    assert stop_cy == 73
    ov.close()
