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
