"""Unit tests for Parakeet TDT engine, overlap stitching, cleaner improvements, config UI, and lookback guardrails."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ptater.cleaner import PurposeBuiltCleaner
from ptater.config import AppConfig, load_config, save_config
from ptater.lookback import validate_and_apply_patches
from ptater.transcriber import (
    _PARAKEET_MODEL_FILES,
    WordSpan,
    ensure_local_parakeet_model,
    merge_parakeet_tokens,
    stitch_overlapping_words,
)


def _write_dummy_parakeet_files(target_dir: Path, *, encoder_bytes: int = 128) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in _PARAKEET_MODEL_FILES:
        size = encoder_bytes if fname == "encoder-model.int8.onnx" else 16
        (target_dir / fname).write_bytes(b"P" * size)


def test_merge_parakeet_tokens_decimals_hyphens_and_punct() -> None:
    tokens = [
        " In", " C", " for", " ", "2", ".", "2", "%", " of", " it", ",",
        " P", "y", "th", "on", " spe", "e", "ch", "-", "t", "o", "-", "te", "xt",
        " with", " P", "-", "T", "ater", ".",
    ]
    timestamps = [i * 0.2 for i in range(len(tokens))]
    end_ts = [t + 0.15 for t in timestamps]
    spans = merge_parakeet_tokens(tokens, timestamps, end_ts, time_offset_s=10.0)
    assert [w.text for w in spans] == [
        "In", "C", "for", "2.2%", "of", "it,", "Python", "speech-to-text", "with", "P-Tater.",
    ]
    assert spans[0].start_s == pytest.approx(10.0)
    assert spans[-1].end_s > spans[-1].start_s


def test_ensure_local_parakeet_model_plain_files_cache_and_retries(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def flaky_download(_repo: str, dest: Path) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise OSError("transient reset")
        _write_dummy_parakeet_files(dest, encoder_bytes=128)

    out = ensure_local_parakeet_model(
        "nemo-parakeet-tdt-0.6b-v2",
        download_fn=flaky_download,
        models_root=tmp_path,
        min_encoder_bytes=64,
        retry_delays=(0.0, 0.0),
    )
    assert attempts["count"] == 2
    assert (out / "encoder-model.int8.onnx").is_file()
    assert not (out / "encoder-model.int8.onnx").is_symlink()

    cached = ensure_local_parakeet_model(
        "nemo-parakeet-tdt-0.6b-v2",
        download_fn=flaky_download,
        models_root=tmp_path,
        min_encoder_bytes=64,
        retry_delays=(0.0, 0.0),
    )
    assert cached == out
    assert attempts["count"] == 2


def test_stitch_overlapping_words_prevents_boundary_duplication() -> None:
    chunk_a = [
        WordSpan("one", 0.0, 0.4),
        WordSpan("two", 0.5, 0.9),
        WordSpan("we", 20.0, 20.2),
        WordSpan("keep", 20.3, 20.6),
        WordSpan("all", 20.7, 21.0),
        WordSpan("my", 21.1, 21.3),
        WordSpan("exact", 21.4, 21.7),
        WordSpan("perc", 21.8, 22.0),
    ]
    chunk_b = [
        WordSpan("we", 20.0, 20.2),
        WordSpan("keep", 20.3, 20.6),
        WordSpan("all", 20.7, 21.0),
        WordSpan("my", 21.1, 21.3),
        WordSpan("exact", 21.4, 21.7),
        WordSpan("percent", 21.8, 22.2),
        WordSpan("numbers", 22.3, 22.7),
    ]
    stitched = stitch_overlapping_words(chunk_a, chunk_b, overlap_start_s=19.8)
    assert [w.text for w in stitched] == [
        "one", "two", "we", "keep", "all", "my", "exact", "percent", "numbers",
    ]


def test_cleaner_long_pause_dangling_words_and_decimals() -> None:
    cleaner = PurposeBuiltCleaner()
    cleaner.load()

    words = [
        WordSpan("my", 0.0, 0.2),
        WordSpan("viscous", 2.6, 3.0),
        WordSpan("personality", 3.1, 3.6),
        WordSpan("shows", 3.7, 4.0),
        WordSpan("a", 4.1, 4.2),
        WordSpan("lack", 4.3, 4.6),
        WordSpan("of", 4.7, 4.9),
        WordSpan("consistent", 7.2, 7.6),
        WordSpan("accuracy", 7.7, 8.2),
    ]
    res = cleaner.clean(" ".join(w.text for w in words), words=words)
    assert "my. " not in res.text
    assert "of. " not in res.text
    assert res.text.startswith("My viscous personality shows a lack of consistent accuracy")

    dec_res = cleaner.clean("We spent 2 .2 % and saw quote unable to open file unquote.")
    assert "2.2%" in dec_res.text
    assert "quote unable to open file unquote" in dec_res.text


def test_validate_and_apply_patches_guardrails() -> None:
    text = (
        "This shit is fucking broken in CashyOS with cube control and my viscous personality "
        "which caused quote unable to open file unquote."
    )
    candidate_edits = [
        {"find": "CashyOS", "replace": "CachyOS"},
        {"find": "cube control", "replace": "kubectl"},
        {"find": "viscous personality", "replace": "vicious personality"},
        {"find": "quote unable to open file unquote", "replace": '"unable to open file"'},
        {"find": "fucking broken", "replace": "very broken"},  # blocked profanity
        {"find": "broken in", "replace": "damaged inside"},  # blocked synonym
        {"find": "two", "replace": "2.2"},  # blocked non-matching
    ]
    out, applied, rejected = validate_and_apply_patches(
        text, candidate_edits, vocabulary=["CachyOS", "kubectl"]
    )
    assert "fucking broken" in out
    assert "CachyOS" in out
    assert "kubectl" in out
    assert "vicious personality" in out
    assert '"unable to open file"' in out
    assert ("CashyOS", "CachyOS") in applied
    assert any(r[0] == "fucking broken" and r[2] == "profanity_changed" for r in rejected)
    assert any(r[0] == "broken in" for r in rejected)


def test_config_and_settings_dialog_asr_engine_and_custom_vocab(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from ptater.ui.settings_dialog import SettingsDialog

    defaults = AppConfig()
    assert defaults.asr_engine == "parakeet"
    assert defaults.gpu_context_cleanup is True
    assert not hasattr(defaults, "context_lookback_enabled")
    assert not hasattr(defaults, "overlay_pos")

    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(asr_engine="whisper")
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.asr_engine == "whisper"
    assert loaded.gpu_context_cleanup is True

    QApplication.instance() or QApplication([])
    with patch("ptater.ui.settings_dialog.list_input_devices", return_value=[]):
        dlg = SettingsDialog(AppConfig(), tmp_path)
        try:
            from ptater import __version__

            assert dlg.windowTitle() == f"P-Tater Settings v{__version__}"
            assert dlg._asr_engine.currentData() == "parakeet"
            assert dlg._whisper_model.isHidden() is True

            whisper_idx = dlg._asr_engine.findData("whisper")
            dlg._asr_engine.setCurrentIndex(whisper_idx)
            assert dlg._whisper_model.isHidden() is False

            saved_items: list[AppConfig] = []
            dlg.config_saved.connect(saved_items.append)
            dlg._on_save()
            assert len(saved_items) == 1
            assert saved_items[0].asr_engine == "whisper"
        finally:
            dlg.close()


def test_merge_parakeet_tokens_strips_special_tokens() -> None:
    tokens = ["<unk>", " Hel", "lo", "<blk>", " wor", "<blank>", "ld", "<unk>", "."]
    timestamps = [i * 0.1 for i in range(len(tokens))]
    spans = merge_parakeet_tokens(tokens, timestamps)
    assert [w.text for w in spans] == ["Hello", "world."]

    only_unk = merge_parakeet_tokens(["<unk>", "<unk>", "<blk>"], [0.0, 0.1, 0.2])
    assert only_unk == []


def test_parakeet_cuda_fp16_uses_basic_opt_and_sanitizes_audio(monkeypatch, tmp_path: Path) -> None:
    import types
    import numpy as np
    from ptater import transcriber

    captured: dict[str, object] = {}

    class _FakeSessOpts:
        def __init__(self) -> None:
            self.graph_optimization_level = None
            self.log_severity_level = None

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessOpts,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_BASIC="BASIC"),
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    class _FakeResult:
        tokens = []
        timestamps = []
        end_timestamps = []
        text = "<unk> clean text <unk>"

    class _FakeAdapter:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def with_timestamps(self):
            return self

        def recognize(self, audio, sample_rate=16000):
            captured["audio_finite"] = bool(np.all(np.isfinite(audio)))
            captured["sample_rate"] = sample_rate
            return _FakeResult()

    def _fake_load_model(_onnx_id, **kwargs):
        captured["load_kwargs"] = kwargs
        return _FakeAdapter()

    fake_onnx_asr = types.SimpleNamespace(load_model=_fake_load_model)

    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(__import__("sys").modules, "onnx_asr", fake_onnx_asr)
    monkeypatch.setattr(transcriber, "configure_cuda_dlls", lambda: [])
    monkeypatch.setattr(transcriber, "ensure_cuda_runtime", lambda **_kw: True)
    monkeypatch.setattr(transcriber, "ensure_local_parakeet_model", lambda *_a, **_kw: tmp_path)

    eng = transcriber.ParakeetEngine()
    eng.load()
    assert eng.device == "cuda"
    so = captured["load_kwargs"]["sess_options"]
    assert so.graph_optimization_level == "BASIC"
    assert so.log_severity_level == 3

    dirty = np.array([np.nan, np.inf, -np.inf] + [0.01] * 3200, dtype=np.float32)
    words = eng.transcribe_segment(dirty)
    assert captured["audio_finite"] is True
    assert [w.text for w in words] == ["clean", "text"]
