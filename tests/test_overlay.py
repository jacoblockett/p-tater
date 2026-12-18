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
