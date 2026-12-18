"""Unit tests for NVML VRAM pressure guard, zero-wait lazy ASR, and two-stage GPU cleanup."""

from __future__ import annotations

import threading
import time
from unittest.mock import patch

import numpy as np

from ptater.cleaner import PurposeBuiltCleaner
from ptater.lookback import (
    S1_MINI_ATTRIBUTION,
    S1MiniNormalizer,
    TwoStageCleanupPipeline,
    chunk_text_for_s1,
    validate_and_apply_patches,
)
from ptater.transcriber import StreamingSession, WordSpan
from ptater.vram_guard import VramPressureMonitor


def test_vram_pressure_monitor_triggers_only_when_loaded_and_idle() -> None:
    events: list[str] = []
    state = {"loaded": False, "idle": True, "fullscreen": False, "vram": (24576.0, 12000.0, 12576.0)}

    mon = VramPressureMonitor(
        is_loaded_fn=lambda: state["loaded"],
        is_idle_fn=lambda: state["idle"],
        on_pressure_unload=events.append,
        vram_query_fn=lambda: state["vram"],
        fullscreen_check_fn=lambda: state["fullscreen"],
        min_free_mb=4096.0,
        external_spike_mb=2048.0,
    )

    # Unloaded: never triggers even with fullscreen or low VRAM
    state["fullscreen"] = True
    state["vram"] = (24576.0, 23000.0, 1576.0)
    assert mon.check_once() is None
    assert events == []

    # Active dictation (not idle): never triggers
    state["loaded"] = True
    state["idle"] = False
    assert mon.check_once() is None
    assert events == []

    # Fullscreen game while loaded + idle: immediate unload
    state["idle"] = True
    assert mon.check_once() == "fullscreen_gpu_app"
    assert events == ["fullscreen_gpu_app"]

    # Low free VRAM (< 4096 MB) while loaded + idle
    state["fullscreen"] = False
    mon.mark_models_loaded()
    state["vram"] = (24576.0, 21000.0, 3576.0)
    assert mon.check_once() == "low_free_vram"
    assert events[-1] == "low_free_vram"

    # External VRAM spike (> 2048 MB above baseline) while loaded + idle
    state["vram"] = (24576.0, 10000.0, 14576.0)
    mon.mark_models_loaded()
    assert mon.check_once() is None
    state["vram"] = (24576.0, 12600.0, 11976.0)
    assert mon.check_once() == "external_vram_spike"
    assert events[-1] == "external_vram_spike"


def test_vram_monitor_sleeps_with_zero_polling_until_loaded() -> None:
    calls = {"vram": 0}
    state = {"loaded": False, "idle": True}

    def count_vram():
        calls["vram"] += 1
        return (24576.0, 8000.0, 16576.0)

    mon = VramPressureMonitor(
        is_loaded_fn=lambda: state["loaded"],
        is_idle_fn=lambda: state["idle"],
        on_pressure_unload=lambda _r: None,
        vram_query_fn=count_vram,
        fullscreen_check_fn=lambda: False,
        poll_interval_s=0.2,
    )
    mon.start()
    try:
        time.sleep(0.35)
        assert calls["vram"] == 0
        state["loaded"] = True
        mon.mark_models_loaded()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and calls["vram"] < 2:
            time.sleep(0.03)
        assert calls["vram"] >= 2
    finally:
        mon.stop()


class _FakeLazyRecorder:
    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)

    def push_speech(self, seconds: float) -> None:
        chunk = np.full(int(16000 * seconds), 0.05, dtype=np.float32)
        self._buf = np.concatenate([self._buf, chunk])

    @property
    def total_samples(self) -> int:
        return int(self._buf.shape[0])

    def get_recent_rms(self, _n: int) -> float:
        return 0.05 if self._buf.size else 0.0

    def get_audio_slice(self, start: int, end: int) -> tuple[np.ndarray, int]:
        actual_end = min(end, self.total_samples)
        return self._buf[start:actual_end], actual_end

    def stop(self) -> np.ndarray:
        return self._buf


class _FakeLazyEngine:
    def __init__(self) -> None:
        self.is_loaded = False
        self.partial_calls = 0
        self.load_started = threading.Event()
        self.allow_finish = threading.Event()

    def load(self) -> None:
        self.load_started.set()
        self.allow_finish.wait(timeout=2.0)
        self.is_loaded = True

    def transcribe_segment(self, audio_np: np.ndarray, time_offset_s: float = 0.0, **_kw) -> list[WordSpan]:
        self.partial_calls += 1
        dur = audio_np.size / 16000.0
        return [WordSpan(f"w{self.partial_calls}", time_offset_s, time_offset_s + dur)]

    def transcribe_full_audio(self, full_audio: np.ndarray) -> list[WordSpan]:
        dur = full_audio.size / 16000.0
        return [WordSpan("sounds", 0.0, dur * 0.5), WordSpan("good", dur * 0.5, dur)]


def test_streaming_session_zero_wait_cold_start_and_live_toggle() -> None:
    rec = _FakeLazyRecorder()
    eng = _FakeLazyEngine()
    partials: list[tuple[str, str]] = []

    rec.push_speech(0.8)
    sess = StreamingSession(rec, eng, on_partial=lambda f, t: partials.append((f, t)), live_preview_enabled=False)
    sess.PARTIAL_INTERVAL_S = 0.05
    sess.start()

    # While cold & hidden live, zero partial calls occur and sample 0 stays intact
    time.sleep(0.18)
    assert eng.partial_calls == 0
    assert sess._active_start_sample == 0

    # Engine finishes loading while hidden live -> still zero partial calls
    eng.is_loaded = True
    time.sleep(0.18)
    assert eng.partial_calls == 0

    # User toggles live preview ON mid-recording -> immediately transcribes buffered audio from 0.0s
    sess.set_live_preview_enabled(True)
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and not partials:
        time.sleep(0.02)
    assert eng.partial_calls >= 1
    assert len(partials) >= 1

    raw_text, words, dur = sess.finalize()
    assert raw_text == "sounds good"
    assert len(words) == 2
    assert dur >= 0.79


def test_streaming_session_finalize_joins_cold_load_cleanly() -> None:
    rec = _FakeLazyRecorder()
    rec.push_speech(0.6)
    eng = _FakeLazyEngine()
    threading.Thread(target=eng.load, daemon=True).start()
    eng.load_started.wait(timeout=1.0)

    sess = StreamingSession(rec, eng, live_preview_enabled=True)
    sess.start()
    time.sleep(0.08)
    assert eng.partial_calls == 0

    # Stop immediately before engine loaded; finalize waits briefly for load then returns words
    threading.Timer(0.1, eng.allow_finish.set).start()
    raw_text, words, _ = sess.finalize()
    assert raw_text == "sounds good"
    assert len(words) == 2


def test_streaming_session_cancel_skips_cold_load() -> None:
    rec = _FakeLazyRecorder()
    rec.push_speech(0.5)
    eng = _FakeLazyEngine()
    sess = StreamingSession(rec, eng, live_preview_enabled=True)
    sess.start()
    time.sleep(0.05)
    sess.cancel()
    assert eng.is_loaded is False
    assert eng.partial_calls == 0


def test_two_stage_pipeline_fast_path_guardrails_and_s1_bloat_fallback() -> None:
    assert S1_MINI_ATTRIBUTION == '"S1-mini" by "Superwhisper"'
    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()

    class _MockS1:
        repo_id = "superwhisper/s1-mini-GGUF"
        filename = "s1-mini-q4_k_m.gguf"
        is_loaded = True
        last_used_ts = 1.0

        def load(self, on_status=None):
            return True

        def unload(self):
            self.is_loaded = False

        def normalize(self, text, fallback_fn=None, **_kw):
            if "bloat" in text.lower():
                return fallback_fn(text) if fallback_fn else text, ["s1_guardrail_fallback"]
            return text.strip().capitalize() + ".", []

    class _MockPatcher:
        repo_id = "bartowski/Qwen2.5-14B-Instruct-GGUF"
        filename = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        is_loaded = False
        last_used_ts = 0.0
        refine_calls = 0
        load_calls = 0

        def load(self, on_status=None):
            self.load_calls += 1
            self.is_loaded = True
            return True

        def unload(self):
            self.is_loaded = False

        def refine(self, text, **_kw):
            self.refine_calls += 1
            from ptater.lookback import LookbackResult
            fixed = text.replace("Cashy OS", "CachyOS").replace("cashy os", "CachyOS")
            return LookbackResult(text=fixed, applied_edits=[("Cashy OS", "CachyOS")], rejected_edits=[], elapsed_s=0.05)

    patcher = _MockPatcher()
    pipe = TwoStageCleanupPipeline(spacy_cleaner, s1=_MockS1(), patcher=patcher)

    # Fast path checks
    assert pipe.is_short_fast_path("sounds good") is True
    assert pipe.is_short_fast_path("quote unquote fine") is False
    assert pipe.is_short_fast_path("friday wait thursday") is False
    assert pipe.is_short_fast_path("one two three four five six seven") is False

    # Short fast path bypasses cold 14B load
    res_short = pipe.clean_final("sounds good", use_gpu=True)
    assert res_short.text == "Sounds good."
    assert "short_fast_path" in res_short.guardrail_notes
    assert patcher.load_calls == 0

    # Longer sentence with context slip triggers 14B patcher cleanly
    res_ctx = pipe.clean_final("I installed Cashy OS on my Arch Linux desktop", use_gpu=True)
    assert "CachyOS" in res_ctx.text
    assert patcher.load_calls == 1
    assert patcher.refine_calls == 1

    # Chunker splits long prose cleanly into ~55-word chunks
    long_text = ". ".join([f"Sentence number {i} has several clean words in it" for i in range(25)]) + "."
    chunks = chunk_text_for_s1(long_text, target_words=55)
    assert len(chunks) >= 3

    # Patch validator blocks standalone quote stripping unless fixing literal "Quote unquote"
    patched, applied, rejected = validate_and_apply_patches(
        'He called it "smart targeting" and cost forty five dollars and fifty cents.',
        [
            {"find": '"smart targeting"', "replace": "smart targeting"},
            {"find": "forty five dollars and fifty cents", "replace": "$45.50"},
        ],
    )
    assert '"smart targeting"' in patched
    assert "$45.50" in patched
    assert any(r[2] == "blocked_quote_strip" for r in rejected)
    assert ("forty five dollars and fifty cents", "$45.50") in applied


def test_s1_mini_anti_bloat_fallback_and_cancel_unload() -> None:
    import json
    from ptater.lookback import ContextLookbackEngine, ensure_local_llama_server

    norm = S1MiniNormalizer()
    norm._server.port = 1
    conn_inits = {"count": 0}
    req_calls = {"count": 0}

    with patch.object(type(norm._server), "is_loaded", new=True):
        fake_resp = b'{"content": "' + b" ".join([b"loop"] * 80) + b'"}'

        class _FakeHTTPResp:
            status = 200

            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self):
                return self._body

        class _FakeHTTPConn:
            def __init__(self, *_a, **_kw) -> None:
                conn_inits["count"] += 1

            def request(self, *_a, **_kw) -> None:
                req_calls["count"] += 1

            def getresponse(self):
                return _FakeHTTPResp(fake_resp)

            def close(self) -> None:
                pass

        multi_chunk = ". ".join([f"Keep sentence {i} with several plain words intact" for i in range(18)]) + "."
        with patch("http.client.HTTPConnection", _FakeHTTPConn):
            out, notes = norm.normalize(
                multi_chunk,
                fallback_fn=lambda s: "SPACY:" + s,
            )
        assert out.startswith("SPACY:")
        assert conn_inits["count"] == 1
        assert req_calls["count"] >= 2
        assert "s1_guardrail_fallback" in notes

    # Generation counter increments safely on unload
    before = norm._server._gen
    norm.unload()
    assert norm._server._gen == before + 1

    # TwoStageCleanupPipeline.last_used_ts reflects warm-loaded child engines even without clean_final
    class _StubChild:
        def __init__(self, ts: float) -> None:
            self.is_loaded = True
            self.last_used_ts = ts

        def unload(self) -> None:
            self.is_loaded = False

    pipe_ts = TwoStageCleanupPipeline(PurposeBuiltCleaner(), s1=_StubChild(42.5), patcher=_StubChild(99.0))
    assert pipe_ts.last_used_ts == 99.0

    # Guardrail rejects Title Case synonym swaps and ambiguous multi-occurrence single-word edits
    patched_title, _, rej_title = validate_and_apply_patches(
        "Hello world.", [{"find": "Hello", "replace": "Greetings"}]
    )
    assert patched_title == "Hello world."
    assert any("blocked_non_phonetic" in r[2] for r in rej_title)

    patched_multi, _, rej_multi = validate_and_apply_patches(
        "I went too fast and pushed it too main.", [{"find": "too", "replace": "to"}]
    )
    assert patched_multi == "I went too fast and pushed it too main."
    assert any(r[2] == "ambiguous_multi_match" for r in rej_multi)

    # ContextLookbackEngine chunks >650 word inputs without overflowing ctx_size
    eng = ContextLookbackEngine()
    eng._server.port = 1
    chunk_calls: list[int] = []
    long_input = " ".join([f"Word{i}." for i in range(720)])
    with patch.object(type(eng._server), "is_loaded", new=True):
        def fake_refine_single(text, **_kw):
            chunk_calls.append(len(text.split()))
            return text, [], [], True

        with patch.object(eng, "_refine_single", side_effect=fake_refine_single):
            res = eng.refine(long_input)
    assert res.used_llm is True
    assert len(chunk_calls) >= 2

    # Concurrent ensure_local_llama_server calls are serialized and do not mix cudart across releases
    import io
    import sys
    import tempfile
    import zipfile
    from pathlib import Path

    if sys.platform == "win32":
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()
            z_main = io.BytesIO()
            with zipfile.ZipFile(z_main, "w") as zf:
                zf.writestr("llama-server.exe", b"exe")
            releases_json = json.dumps(
                [
                    {"assets": [{"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.invalid/old-cudart.zip"}]},
                    {"assets": [{"name": "llama-b1-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.invalid/main.zip"}]},
                ]
            ).encode("utf-8")

            class _FakeUrlResp:
                def __init__(self, data: bytes) -> None:
                    self._data = data

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def read(self, *_a):
                    d, self._data = self._data, b""
                    return d

            dl_urls: list[str] = []

            def fake_stream(url: str, dest: Path, expected_sha256=None):
                del expected_sha256
                dl_urls.append(url)
                dest.write_bytes(z_main.getvalue())

            with (
                patch("ptater.lookback.get_llm_bin_dir", return_value=bin_dir),
                patch("urllib.request.urlopen", return_value=_FakeUrlResp(releases_json)),
                patch("ptater.lookback._stream_download", side_effect=fake_stream),
            ):
                results: list[Path | None] = []
                threads = [threading.Thread(target=lambda: results.append(ensure_local_llama_server())) for _ in range(3)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=2.0)
            assert all(r == bin_dir / "llama-server.exe" for r in results)
            assert dl_urls == ["https://example.invalid/main.zip"]
