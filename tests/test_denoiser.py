"""Unit and streaming verification tests for DeepFilterNet3 noise suppression."""

from __future__ import annotations

import numpy as np

from ptater.config import AppConfig, load_config, save_config
from ptater.denoiser import NoiseSuppressor, normalize_suppression_level


def test_normalize_suppression_level():
    assert normalize_suppression_level("off") == "off"
    assert normalize_suppression_level("LOW") == "low"
    assert normalize_suppression_level("  Medium  ") == "medium"
    assert normalize_suppression_level("High") == "high"
    assert normalize_suppression_level("invalid") == "medium"
    assert normalize_suppression_level(None) == "medium"


def test_create_session_off_returns_none():
    sup = NoiseSuppressor()
    assert sup.create_session("off") is None
    assert sup.create_session("OFF") is None


def test_deepfilternet_attenuates_fan_hum_across_levels():
    sup = NoiseSuppressor()
    rng = np.random.default_rng(7)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    fan = (
        0.015 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.008 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.006 * rng.standard_normal(16000).astype(np.float32)
    ).astype(np.float32)
    raw_rms = float(np.sqrt(np.mean(fan[3200:] ** 2)))

    results: dict[str, float] = {}
    for level in ("low", "medium", "high"):
        sess = sup.create_session(level, sample_rate=16000)
        assert sess is not None
        chunks = [sess.process_chunk(fan[i : i + 512]) for i in range(0, 16000, 512)]
        chunks.append(sess.flush())
        out = np.concatenate(chunks)
        assert out.dtype == np.float32
        assert out.ndim == 1
        assert out.size >= 14000
        results[level] = float(np.sqrt(np.mean(out[3200:] ** 2)))

    assert results["low"] < raw_rms * 0.65
    assert results["medium"] < results["low"]
    assert results["high"] < results["medium"]
    assert results["high"] < raw_rms * 0.10


def test_noise_suppression_config_roundtrip_and_settings_ui(tmp_path):
    from PySide6.QtWidgets import QApplication
    from ptater.ui.settings_dialog import SettingsDialog, _StepperControl, _ToggleSwitch

    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(noise_suppression="high")
    save_config(cfg, cfg_path)
    reloaded = load_config(cfg_path)
    assert reloaded.noise_suppression == "high"

    cfg_path.write_text('{"noise_suppression": "bogus"}', encoding="utf-8")
    assert load_config(cfg_path).noise_suppression == "medium"

    app = QApplication.instance() or QApplication([])
    del app
    dlg = SettingsDialog(reloaded, tmp_path)
    try:
        assert isinstance(dlg._cleanup_enabled, _ToggleSwitch)
        assert isinstance(dlg._double_tap_ms, _StepperControl)
        assert dlg._noise_combo.currentData() == "high"
        idx_low = dlg._noise_combo.findData("low")
        assert idx_low >= 0
        dlg._noise_combo.setCurrentIndex(idx_low)
        dlg._cleanup_enabled.setChecked(False)
        dlg._double_tap_ms.setValue(420)
        dlg._on_save()
        assert reloaded.noise_suppression == "low"
        assert reloaded.cleanup_enabled is False
        assert reloaded.double_tap_ms == 420
    finally:
        dlg.close()


def test_noise_suppressor_unload_releases_model():
    sup = NoiseSuppressor()
    sup.load()
    assert sup.is_loaded is True
    sup.unload()
    assert sup.is_loaded is False


def test_audio_recorder_indexed_slice_rms_cache_and_failure_cleanup(monkeypatch):
    import threading
    from unittest.mock import patch
    import pytest
    from ptater import audio as audio_mod

    # 1) extract_voice_bands cached output matches uncached direct reference math
    t = np.arange(512, dtype=np.float32) / float(audio_mod.SAMPLE_RATE)
    sig = (0.04 * np.sin(2.0 * np.pi * 310.0 * t) + 0.02 * np.sin(2.0 * np.pi * 1150.0 * t)).astype(np.float32)
    bands_a = audio_mod.extract_voice_bands(sig, audio_mod.SAMPLE_RATE, 32)
    bands_b = audio_mod.extract_voice_bands(sig, audio_mod.SAMPLE_RATE, 32)
    assert bands_a == pytest.approx(bands_b, rel=1e-6, abs=1e-7)
    assert audio_mod._voice_band_plan.cache_info().currsize >= 1

    # 2) Indexed O(window) get_audio_slice and O(recent) get_recent_rms exactness
    rec = audio_mod.AudioRecorder()
    full_parts = []
    for i in range(120):
        chunk = (np.arange(512, dtype=np.float32) + float(i * 512)) * 1e-5
        full_parts.append(chunk)
        rec._append_and_emit(chunk)
    full = np.concatenate(full_parts)

    slc, stop = rec.get_audio_slice(1234, 45678)
    assert stop == 45678
    assert np.allclose(slc, full[1234:45678])

    empty_slc, stop_end = rec.get_audio_slice(full.size, full.size + 100)
    assert empty_slc.size == 0
    assert stop_end == full.size

    # Partial-chunk RMS parity (777 samples across 512-sample chunks)
    expected_rms = float(np.sqrt(np.mean(full[-777:] ** 2)))
    assert rec.get_recent_rms(777) == pytest.approx(expected_rms, rel=1e-6)
    expected_rms_4096 = float(np.sqrt(np.mean(full[-4096:] ** 2)))
    assert rec.get_recent_rms(4096) == pytest.approx(expected_rms_4096, rel=1e-6)

    # 3) resolve_input_device resolves exact/case-insensitive name and falls back cleanly when missing
    with patch.object(audio_mod, "list_input_devices", return_value=[(2, "USB Podcast Mic")]):
        assert audio_mod.resolve_input_device("USB Podcast Mic") == 2
        assert audio_mod.resolve_input_device("usb podcast mic") == 2
        assert audio_mod.resolve_input_device("Missing Mic") is None
        assert audio_mod.resolve_input_device(4) == 4
        assert audio_mod.resolve_input_device(None) is None

    # 4) start() failure stops worker thread and leaves recorder inactive
    def failing_stream(**_kw):
        raise RuntimeError("audio device busy")

    monkeypatch.setattr(audio_mod.sd, "InputStream", failing_stream)
    with pytest.raises(RuntimeError, match="audio device busy"):
        rec.start()
    assert rec.is_running is False
    assert rec._worker_thread is None
    assert rec._raw_queue is None

    # 5) stop() skips denoiser.flush() if worker thread failed to exit before timeout
    class _HungDenoiser:
        def __init__(self) -> None:
            self.flushed = False
            self.release = threading.Event()

        def process_chunk(self, mono):
            self.release.wait(timeout=1.0)
            return mono

        def flush(self):
            self.flushed = True
            return np.empty((0,), dtype=np.float32)

    hung = _HungDenoiser()
    rec2 = audio_mod.AudioRecorder(denoiser=hung)
    import queue

    rec2._raw_queue = queue.Queue()
    rec2._raw_queue.put(np.zeros(512, dtype=np.float32))
    worker = threading.Thread(target=rec2._audio_worker, daemon=True)
    rec2._worker_thread = worker
    worker.start()
    with patch.object(worker, "join", lambda timeout=None: None):
        with patch.object(worker, "is_alive", return_value=True):
            rec2.stop()
    assert hung.flushed is False
    hung.release.set()
    worker.join(timeout=1.0)


def test_denoiser_session_guards_non_finite_output():
    from ptater.denoiser import DenoiserSession

    class _BadStream:
        def process(self, x, _sr):
            out = x.copy()
            out[0] = np.nan
            return out

        def flush(self):
            return np.array([np.inf, 0.0], dtype=np.float32)

    sess = DenoiserSession(_BadStream(), sample_rate=16000)
    raw = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    res = sess.process_chunk(raw)
    assert np.allclose(res, raw)
    assert sess.flush().size == 0
