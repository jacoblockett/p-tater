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
        assert ov._orb._toggle_live_btn.toolTip() == ""
        assert ov._orb._cancel_btn.toolTip() == ""
        assert ov._orb._stop_btn.tooltip_text == "Stop"
        assert ov._orb._toggle_live_btn.tooltip_text == "Hide Live Text"
        assert ov._orb._cancel_btn.tooltip_text == "Cancel"

        ov._orb._position_satellites(1.0)
        cancel_cy = ov._orb._cancel_btn.y() + ov._orb._cancel_btn.height() // 2
        toggle_cy = ov._orb._toggle_live_btn.y() + ov._orb._toggle_live_btn.height() // 2
        stop_cy = ov._orb._stop_btn.y() + ov._orb._stop_btn.height() // 2
        assert cancel_cy == 22
        assert toggle_cy == 52
        assert stop_cy == 82
        assert ov._orb._toggle_live_btn.x() + ov._orb._toggle_live_btn.width() < ov._orb.ORB_CX - 20

        ov._orb._stop_btn.hover_changed.emit(True)
        app.processEvents()
        assert ov._orb._tip_text == "Stop"
        assert ov._orb._tip_target is True

        ov._orb._toggle_live_btn.hover_changed.emit(True)
        app.processEvents()
        assert ov._orb._tip_text == "Hide Live Text"
        assert ov._orb._tip_right_base < ov._orb._toggle_live_btn.x()

        ov._orb.set_live_visible(False)
        app.processEvents()
        assert ov._orb._toggle_live_btn.tooltip_text == "Show Live Text"
        assert ov._orb._tip_text == "Show Live Text"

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


def test_multi_monitor_outer_edge_clamping_and_anchor_restoration():
    from PySide6.QtCore import QRect
    from ptater.ui.overlay import FloatingOverlay, clamp_orb_to_screens

    # 3-monitor 1-2-3 setup (2560x1440 each)
    m1 = QRect(-2560, 0, 2560, 1440)
    m2 = QRect(0, 0, 2560, 1440)
    m3 = QRect(2560, 0, 2560, 1440)
    screens = [m1, m2, m3]

    # Interior seam crossing works freely (monitor 2 -> monitor 3)
    cx_seam, cy_seam = clamp_orb_to_screens(2540, 200, screens, stream_w=310, stream_h=40)
    assert (cx_seam, cy_seam) == (2540, 200)

    # True outer left and right edges stay padded
    cx_left, _ = clamp_orb_to_screens(-2600, 200, screens, stream_w=0, stream_h=0)
    assert cx_left == -2560 + 64
    cx_right_orb, cy_bot_orb = clamp_orb_to_screens(5110, 1435, screens, stream_w=0, stream_h=0)
    assert cx_right_orb == 5120 - 34
    assert cy_bot_orb == 1440 - 44

    # Unequal-height monitors (1080p left, 1440p right):
    # (1) Orb on short_l spanning seam onto tall_r clamps bottom to short_l's 1080 limit
    short_l = QRect(0, 0, 1920, 1080)
    tall_r = QRect(1920, 0, 2560, 1440)
    cx_uneq, cy_uneq = clamp_orb_to_screens(1850, 1020, [short_l, tall_r], stream_w=370, stream_h=224)
    assert cx_uneq == 1850
    assert cy_uneq <= 1080 - (10 + (224 - 20))
    # (2) Coordinates in dead notch below short_l snap cleanly inside tall_r
    cx_notch, cy_notch = clamp_orb_to_screens(1850, 1300, [short_l, tall_r], stream_w=370, stream_h=224)
    assert cx_notch >= 1920 + 64
    assert cy_notch <= 1440 - (10 + (224 - 20))

    # Full anchor restoration cycle on Monitor 3 bottom-right
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=False)
        ov._all_screens = screens
        ov._avail_geo = m3
        ov._dead_center = (3840, 44)
        ov._orb.set_drag_bounds(screens, stream_size_provider=ov._active_stream_size)

        # Unmoved orb stays anchored dead-center as the origin whether live text is open or closed
        assert ov._compute_target_orb_center(live_visible=False, expanded=False) == (3840, 44)
        open_center = ov._compute_target_orb_center(live_visible=True, expanded=False)
        assert open_center == (3840, 44)
        assert ov._compute_target_orb_center(live_visible=False, expanded=False) == (3840, 44)

        # Dragged to bottom-right corner with orb-only
        ov._on_orb_dragged(cx_right_orb, cy_bot_orb)
        assert ov._compute_target_orb_center(live_visible=False, expanded=False) == (cx_right_orb, cy_bot_orb)

        # Opening compact pill shifts left; expanding drawer shifts further left AND up;
        # retracting drawer snaps back down & right; hiding live returns to exact user anchor!
        c_open = ov._compute_target_orb_center(live_visible=True, expanded=False)
        c_exp = ov._compute_target_orb_center(live_visible=True, expanded=True)
        assert c_open[0] == 5120 - (10 + 34 + 310)
        assert c_open[1] == cy_bot_orb
        assert c_exp[0] == 5120 - (10 + 34 + 370)
        assert c_exp[1] == 1440 - (10 + (224 - 20))
        assert ov._compute_target_orb_center(live_visible=True, expanded=False) == c_open
        assert ov._compute_target_orb_center(live_visible=False, expanded=False) == (cx_right_orb, cy_bot_orb)
    finally:
        app.processEvents()
        ov.close()


def test_live_toggle_reveal_swirl_and_cancel_cleanup():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    toggled_events: list[bool] = []
    ov.toggle_live_requested.connect(toggled_events.append)
    try:
        # Start in hide-live mode (orb only, stream hidden)
        ov.show_listening(live_visible=False)
        app.processEvents()
        assert ov._orb.isVisible()
        assert not ov._stream.isVisible()
        assert ov._orb._toggle_live_btn.tooltip_text == "Show Live Text"

        # Click hover toggle -> slide-out reveal completes cleanly with stream visible
        ov._orb.toggle_live_requested.emit()
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline and (ov._transition.isVisible() or not ov._stream.isVisible()):
            app.processEvents()
            time.sleep(0.015)
        assert toggled_events[-1] is True
        assert ov._stream.isVisible()
        assert not ov._transition.isVisible()

        # Toggle OFF -> black-hole swirl suck-in closes cleanly leaving only orb
        ov._orb.toggle_live_requested.emit()
        assert ov._transition.isVisible()
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline and ov._transition.isVisible():
            app.processEvents()
            time.sleep(0.015)
        assert toggled_events[-1] is False
        assert not ov._stream.isVisible()
        assert not ov._transition.isVisible()
        assert ov._orb.isVisible()

        # Rapid toggle + immediate hide leaves zero dangling overlays
        ov._orb.toggle_live_requested.emit()
        app.processEvents()
        ov.hide()
        app.processEvents()
        assert not ov._transition.isVisible()
        assert not ov._stream.isVisible()
        assert not ov._orb.isVisible()
    finally:
        ov.close()


def test_orb_silent_tick_skips_redundant_repaints_while_advancing_phase(monkeypatch):
    _qt_app()
    icon_path = Path(__file__).resolve().parent.parent / "assets" / "potato.png"
    ov = FloatingOverlay(icon_path=icon_path)
    try:
        orb = ov._orb
        orb.start_active()
        orb._wire_timer.stop()

        updates = 0
        orig_update = type(orb).update

        def counted_update():
            nonlocal updates
            updates += 1
            orig_update(orb)

        monkeypatch.setattr(orb, "update", counted_update)

        spin0 = orb._spin_angle
        orb._tick_wire()
        assert updates == 1
        assert orb._was_idle_flat is True
        assert orb._spin_angle != spin0

        spin1 = orb._spin_angle
        orb._tick_wire()
        assert updates == 1  # No redundant repaint while flat silent
        assert orb._spin_angle != spin1

        orb.set_rms(0.08)
        orb._tick_wire()
        assert updates == 2
        assert orb._was_idle_flat is False
    finally:
        ov.close()


def test_stream_incremental_drawer_append_and_ticker_bounds():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        stream = ov._stream
        stream.update_live_transcript("Hello world", "Hello world")
        assert stream._raw_drawer.toPlainText() == "Hello world"

        # Highlight "world" before incremental append arrives
        cur = stream._raw_drawer.textCursor()
        cur.setPosition(6)
        cur.setPosition(11, cur.MoveMode.KeepAnchor)
        stream._raw_drawer.setTextCursor(cur)

        long_suffix = " " + " ".join(f"word{i}" for i in range(60))
        full = "Hello world" + long_suffix
        stream.update_live_transcript(full, full)
        app.processEvents()

        assert stream._raw_drawer.toPlainText() == full
        assert stream._raw_drawer.textCursor().selectedText() == "world"
        assert len(stream._ticker._text) <= 230
        assert stream._ticker._text.startswith("...")
    finally:
        ov.close()


def test_resolve_monitor_available_geometry_non_win32_uses_logical_geometry(monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QRect

    _qt_app()
    monkeypatch.setattr("ptater.ui.overlay.os.name", "posix")
    s1 = SimpleNamespace(
        geometry=lambda: QRect(0, 0, 1920, 1080),
        availableGeometry=lambda: QRect(0, 32, 1920, 1048),
        devicePixelRatio=lambda: 2.0,
    )
    s2 = SimpleNamespace(
        geometry=lambda: QRect(1920, 0, 1920, 1080),
        availableGeometry=lambda: QRect(1920, 32, 1920, 1048),
        devicePixelRatio=lambda: 2.0,
    )
    monkeypatch.setattr("ptater.ui.overlay.QGuiApplication.screens", staticmethod(lambda: [s1, s2]))
    assert resolve_monitor_available_geometry((1925, 40, 3840, 1080)) == QRect(1920, 32, 1920, 1048)


def test_stream_set_focusable_preserves_visibility():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        app.processEvents()
        stream = ov._stream
        assert stream.isVisible()
        stream._set_focusable(True)
        app.processEvents()
        assert stream.isVisible()
        stream._set_focusable(False)
        app.processEvents()
        assert stream.isVisible()
    finally:
        ov.close()


def test_overlay_uses_single_unified_host_window():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        app.processEvents()

        handles = ov.window_handles()
        assert len(handles) == 1
        assert ov._host.windowTitle() == "P-Tater"
        assert ov._orb.window() is ov._host
        assert ov._stream.window() is ov._host
        assert ov._transition.window() is ov._host

        both_geo = ov._host.geometry()
        assert both_geo.contains(ov._orb.global_rect())
        assert both_geo.contains(ov._stream.global_rect())

        ov.set_live_visible(False, animate=False)
        app.processEvents()
        orb_only_geo = ov._host.geometry()
        assert orb_only_geo.width() < both_geo.width()
        assert orb_only_geo == ov._orb.global_rect()
    finally:
        ov.close()


def test_suck_close_animation_converges_into_right_center_of_orb():
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPixmap

    _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        orb_cx, orb_cy = 120, 120
        start_tl = QPoint(orb_cx + 20, orb_cy - 34)
        pix = QPixmap(338, 68)
        pix.fill(QColor(213, 213, 213, 255))

        img = QImage(520, 240, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        ov._transition.render_frame(
            painter,
            origin_x=0,
            origin_y=0,
            mode="suck_close",
            pixmap=pix,
            t=0.5,
            orb_cx=orb_cx,
            orb_cy=orb_cy,
            start_top_left=start_tl,
            pad=14,
        )
        painter.end()

        found = 0
        min_x = 9999
        min_y = 9999
        max_y = -1
        for y in range(img.height()):
            for x in range(img.width()):
                if img.pixelColor(x, y).alpha() > 10:
                    found += 1
                    if x < min_x:
                        min_x = x
                    if y < min_y:
                        min_y = y
                    if y > max_y:
                        max_y = y
        assert found > 0
        assert min_x >= orb_cx + 6
        assert min_y >= orb_cy - 40
        assert max_y <= orb_cy + 40
    finally:
        ov.close()


def test_toggle_live_keeps_satellite_menu_natural_and_processing_collapses_it():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        app.processEvents()

        orb = ov._orb
        orb._animate_satellites(True)
        orb._sat_anim.stop()
        orb._position_satellites(1.0)
        orb._tip_text = "Hide Live Text"
        orb._tip_progress = 1.0
        orb._tip_target = True

        # Clicking toggle live while orb stays anchored leaves hovering menu naturally open
        orb._toggle_live_btn.clicked.emit()
        app.processEvents()
        assert ov._live_visible is False
        assert orb._hovered is True
        assert orb._tip_text == "Show Live Text"

        # Transitioning to processing collapses satellites and starts single-peak orbiting indicator
        ov.show_processing("Cleaning...")
        app.processEvents()
        assert orb._processing is True
        assert orb._hovered is False
        assert orb._tip_text == ""
        assert not ov._stream.isVisible()
        p0 = orb._proc_angle
        orb._tick_wire()
        assert orb._proc_angle > p0
    finally:
        ov.close()


def test_expanded_drawer_single_line_scroll_up_locks_follow():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        lines = "\n".join(f"Line {i:02d} scroll test speech" for i in range(45))
        ov.update_live_transcript(lines, "scroll test speech", committed_len=len(lines))
        ov._stream.expand_drawer()
        ov._stream._size_anim.stop()
        ov._stream._on_size_anim_finished()
        app.processEvents()

        sb = ov._stream._raw_drawer.verticalScrollBar()
        assert sb.maximum() > 5
        assert sb.value() == sb.maximum()
        assert ov._stream._follow_raw_bottom is True

        # Even a single notch (1 unit) above maximum immediately locks follow OFF
        sb.setValue(sb.maximum() - 1)
        app.processEvents()
        assert ov._stream._follow_raw_bottom is False

        more = lines + "\nNew incoming line appended"
        ov.update_live_transcript(more, "New incoming line appended", committed_len=len(lines))
        app.processEvents()
        assert sb.value() == sb.maximum() - 1 or sb.value() < sb.maximum()
        assert ov._stream._follow_raw_bottom is False

        # Scrolling strictly back to maximum re-sticks live follow
        sb.setValue(sb.maximum())
        app.processEvents()
        assert ov._stream._follow_raw_bottom is True
    finally:
        ov.close()


def test_two_tone_live_transcript_colors_settled_and_draft():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        full = "Settled words stay bright while draft words dim"
        ov.update_live_transcript(full, full, committed_len=25)
        app.processEvents()

        assert ov._stream._ticker._settled_len == 25
        cur = ov._stream._raw_drawer.textCursor()
        cur.setPosition(5)
        assert cur.charFormat().foreground().color().name().lower() == "#d5d5d5"
        cur.setPosition(35)
        assert cur.charFormat().foreground().color().name().lower() == "#848484"
    finally:
        ov.close()


def test_stream_transparent_snapshots_have_zero_background_fill():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        ov.show_listening(live_visible=True)
        ov.update_live_transcript("Checking snapshot transparency", "Checking snapshot transparency")
        for _ in range(15):
            app.processEvents()
            time.sleep(0.01)

        def assert_transparent_corners(pix):
            img = pix.toImage()
            w, h = img.width(), img.height()
            for x, y in ((1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2)):
                assert img.pixelColor(x, y).alpha() == 0, f"non-transparent corner {(x, y)}: {img.pixelColor(x, y).getRgb()}"
            assert img.pixelColor(w // 2, h // 2).alpha() == 255

        assert_transparent_corners(ov._stream.grab_transparent())
        assert_transparent_corners(ov._stream.prepare_compact_snapshot(960, 44))

        ov._stream.expand_drawer()
        ov._stream._size_anim.stop()
        ov._stream._on_size_anim_finished()
        app.processEvents()
        assert_transparent_corners(ov._stream.grab_transparent())
    finally:
        ov.close()


def test_orb_processing_spinner_grows_shrinks_and_breathes_cleanly():
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage
    from ptater.ui.overlay import _OrbWindow, compute_processing_spinner_state

    # Verify spinner kinematics: dot -> meets tail -> dot, C1 continuous, 2s darken / 2s lighten
    tail0, span0, dim0 = compute_processing_spinner_state(0.0)
    assert abs(span0 - 10.0) < 1e-6
    assert abs(dim0 - 0.0) < 1e-6

    _tail_mid, span_mid, _dim_mid = compute_processing_spinner_state(0.725)
    assert abs(span_mid - 290.0) < 1e-3

    tail_before, span_before, _ = compute_processing_spinner_state(1.449)
    tail_after, span_after, _ = compute_processing_spinner_state(1.451)
    tail_diff = min(abs(tail_after - tail_before), 360.0 - abs(tail_after - tail_before))
    assert tail_diff < 5.0
    assert abs(span_after - span_before) < 2.0
    assert abs(span_after - 10.0) < 2.0

    _, _, dim_peak = compute_processing_spinner_state(2.0)
    _, _, dim_reset = compute_processing_spinner_state(4.0)
    assert abs(dim_peak - 1.0) < 1e-6
    assert abs(dim_reset - 0.0) < 1e-6

    app = _qt_app()
    orb = _OrbWindow(icon_path=Path(__file__).resolve().parent.parent / "assets" / "potato.png")
    try:
        cx, cy = int(orb.ORB_CX), int(orb.ORB_CY)
        r = int(round(orb.ORB_RADIUS))

        def render_at(elapsed_s: float) -> QImage:
            orb._processing = True
            orb._proc_elapsed_s = elapsed_s
            img = QImage(orb.width(), orb.height(), QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            orb.render(img)
            return img

        def max_opaque_radius(img: QImage, dx: int, dy: int) -> int:
            farthest = 0
            for d in range(1, 34):
                x, y = cx + dx * d, cy + dy * d
                if 0 <= x < img.width() and 0 <= y < img.height():
                    if img.pixelColor(x, y).alpha() >= 180:
                        farthest = d
            return farthest

        def center_mean_luma(img: QImage) -> float:
            total = 0.0
            count = 0
            for y in range(cy - 8, cy + 9):
                for x in range(cx - 8, cx + 9):
                    c = img.pixelColor(x, y)
                    total += 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
                    count += 1
            return total / max(1, count)

        def max_border_red(img: QImage) -> int:
            best = 0
            for deg in range(0, 360, 2):
                rad_a = math.radians(deg)
                x = int(round(cx + r * math.cos(rad_a)))
                y = int(round(cy + r * math.sin(rad_a)))
                c = img.pixelColor(x, y)
                if c.red() > best:
                    best = c.red()
            return best

        import math

        img_bright = render_at(0.0)
        img_arc = render_at(0.725)
        img_dark = render_at(2.0)

        # Clean unwarbled circle with no protruding bump
        for img in (img_bright, img_arc, img_dark):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                assert max_opaque_radius(img, dx, dy) <= 22

        # Interior breathes darker at t=2.0s than at t=0.0s
        assert center_mean_luma(img_dark) < center_mean_luma(img_bright) - 8.0

        # Active spinner arc keeps full #D5D5D5 brightness (never dimmed) even at peak interior darken
        assert max_border_red(img_bright) >= 200
        assert max_border_red(img_arc) >= 200
        assert max_border_red(img_dark) >= 200
    finally:
        orb.close()


def test_orb_glides_down_on_start_and_slides_up_calm_on_animated_hide():
    app = _qt_app()
    ov = FloatingOverlay(icon_path=None)
    try:
        # 1. Start dictation glides down from above top edge
        ov.show_listening(live_visible=True)
        assert ov._lifecycle_mode == "enter"
        _start_cx, start_cy = ov._orb.orb_global_center()
        assert start_cy < ov._dead_center[1]

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and ov._lifecycle_mode == "enter":
            app.processEvents()
            time.sleep(0.015)

        assert ov._lifecycle_mode == ""
        assert ov._orb.orb_global_center() == ov._dead_center
        assert ov._host.windowOpacity() >= 0.99
        assert ov._orb.isVisible()

        # 2. Finishing while suck-close is active waits for suck-close, then glides up calmly
        ov.show_processing("Cleaning...")
        assert ov._transition.isVisible()
        ov.hide(animate=True)
        assert ov._pending_exit_after_suck is True
        # Duplicate animated hide call while pending/exiting stays idempotent
        ov.hide(animate=True)
        assert ov._pending_exit_after_suck is True

        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and (ov._pending_exit_after_suck or ov._exiting or ov._host.isVisible()):
            app.processEvents()
            time.sleep(0.015)

        assert ov._pending_exit_after_suck is False
        assert ov._exiting is False
        assert ov._orb._processing is False
        assert not ov._orb.isVisible()
        assert not ov._host.isVisible()

        # 3. Calling show_listening mid-exit cancels exit and re-enters cleanly
        ov.show_listening(live_visible=False, animate=False)
        app.processEvents()
        ov.hide(animate=True)
        assert ov._exiting is True
        assert ov._lifecycle_mode == "exit"

        ov.show_listening(live_visible=True, animate=True)
        assert ov._exiting is False
        assert ov._lifecycle_mode == "enter"
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and ov._lifecycle_mode == "enter":
            app.processEvents()
            time.sleep(0.015)

        assert ov._orb.isVisible()
        assert ov._host.isVisible()
        assert ov._orb.orb_global_center() == ov._dead_center
        assert ov._host.windowOpacity() >= 0.99
    finally:
        ov.close()
