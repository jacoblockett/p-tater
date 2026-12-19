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


def test_select_cleanup_tier_covers_cuda_vulkan_and_cpu() -> None:
    from ptater.vram_guard import select_cleanup_tier

    t_24 = select_cleanup_tier(24564.0, "cuda", "nvidia", "RTX 3090 Ti")
    assert t_24.tier == "high"
    assert t_24.backend == "cuda"
    assert t_24.filename == "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
    assert t_24.ctx_size == 8192

    t_12 = select_cleanup_tier(12288.0, "cuda", "nvidia", "RTX 4070")
    assert t_12.tier == "mid"
    assert t_12.filename == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    assert t_12.ctx_size == 6144

    t_amd = select_cleanup_tier(8192.0, "vulkan", "amd", "Radeon RX 7600")
    assert t_amd.tier == "mid"
    assert t_amd.backend == "vulkan"
    assert t_amd.vendor == "amd"
    assert "Vulkan" in t_amd.label
    assert t_amd.ctx_size == 6144

    t_6 = select_cleanup_tier(6144.0, "vulkan", "intel", "Arc")
    assert t_6.tier == "entry"
    assert t_6.filename == "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
    assert t_6.ctx_size == 4096

    t_low = select_cleanup_tier(2048.0, "vulkan", "intel", "iGPU")
    assert t_low.tier == "cpu"
    assert t_low.backend == "cpu"
    assert t_low.filename is None

    t_cpu = select_cleanup_tier(0.0, "cpu", "cpu", "CPU")
    assert t_cpu.tier == "cpu"


def test_streaming_session_preserves_speech_across_thinking_pause() -> None:
    class _PauseRecorder:
        def __init__(self) -> None:
            self._buf = np.zeros(0, dtype=np.float32)
            self.rms = 0.05

        def push(self, seconds: float, rms: float) -> None:
            self.rms = rms
            chunk = np.full(int(16000 * seconds), rms, dtype=np.float32)
            self._buf = np.concatenate([self._buf, chunk])

        @property
        def total_samples(self) -> int:
            return int(self._buf.shape[0])

        def get_recent_rms(self, _n: int) -> float:
            return self.rms

        def get_audio_slice(self, start: int, end: int) -> tuple[np.ndarray, int]:
            actual_end = min(end, self.total_samples)
            return self._buf[start:actual_end], actual_end

        def stop(self) -> np.ndarray:
            return self._buf

    class _CountingEngine:
        is_loaded = True

        def __init__(self) -> None:
            self.commit_calls = 0
            self.partial_calls = 0

        def transcribe_segment(self, audio_np, time_offset_s=0.0, fast_partial=False, **_kw):
            del audio_np, time_offset_s
            if fast_partial:
                self.partial_calls += 1
            else:
                self.commit_calls += 1
            return [WordSpan("hello", 0.0, 0.3)]

    rec = _PauseRecorder()
    eng = _CountingEngine()
    sess = StreamingSession(rec, eng, live_preview_enabled=True)
    sess.PAUSE_IDLE_AFTER_S = 0.25
    sess.SEAL_AFTER_SILENCE_S = 5.0
    sess.PARTIAL_INTERVAL_S = 0.08
    assert StreamingSession.SEAL_AFTER_SILENCE_S >= 8.0
    assert StreamingSession.CHUNK_OVERLAP_S >= 3.0

    rec.push(1.0, 0.05)
    sess.start()
    time.sleep(0.18)
    rec.push(0.5, 0.0)
    time.sleep(0.55)
    calls_during_pause = eng.partial_calls
    assert eng.commit_calls == 0
    assert sess._active_start_sample == 0
    # Once paused past PAUSE_IDLE_AFTER_S, redundant partial inference halts
    time.sleep(0.35)
    assert eng.partial_calls <= calls_during_pause + 1
    assert eng.commit_calls == 0
    sess.cancel()


def test_build_annotated_transcript_neutralizes_breaks_and_adds_pause_cues() -> None:
    from ptater.lookback import build_annotated_transcript

    words = [
        WordSpan("We", 0.0, 0.2),
        WordSpan("spent", 0.2, 0.5),
        WordSpan("$19.99.", 0.5, 1.0),
        WordSpan("On", 2.4, 2.6),  # 1.4s pause + bogus period
        WordSpan("Antigravity", 2.6, 3.1),
        WordSpan("UI", 3.1, 3.3),
        WordSpan("and", 3.3, 3.5),
        WordSpan("2", 3.5, 3.6),
        WordSpan(".2", 3.6, 3.8, attach_prev=True),
        WordSpan("%.", 3.8, 4.0, attach_prev=True),
        WordSpan("Actually,", 5.2, 5.6),  # 1.2s pause
        WordSpan("Antigravity", 5.6, 6.1),
        WordSpan("I'm", 6.1, 6.3),
        WordSpan("good", 6.3, 6.5),
        WordSpan("with", 6.5, 6.7),
        WordSpan("Mm-hmm.", 6.7, 7.0),
    ]
    out = build_annotated_transcript(" ".join(w.text for w in words), words=words, pause_cue_s=0.75)
    assert "$19.99 [pause 1.4s] on Antigravity UI and 2.2%" in out
    assert "[pause 1.2s] actually Antigravity I'm good with Mm-hmm" in out
    import re
    no_tags = re.sub(r"\[pause [^\]]+\]", "", out)
    assert "." not in no_tags.replace("19.99", "").replace("2.2", "")

    quoted = build_annotated_transcript('Keep "unlimited" and \'cause intact.')
    assert '"unlimited"' in quoted
    assert "'cause" in quoted

    q_keep = build_annotated_transcript("Wait, why did Canny hike prices? And what about UserJot.")
    assert "prices?" in q_keep
    assert "Wait," not in q_keep
    assert "UserJot." not in q_keep


def test_verify_cleaned_transcript_adversarial_accept_and_reject() -> None:
    from ptater.lookback import verify_cleaned_transcript
    from ptater.targeting import DictationContext

    ctx = DictationContext(app_name="Antigravity", window_title="UserJot - Settings")

    # MUST PASS: merge bogus periods, collapse backtrack starter -> standard, fix terms from context, keep profanity
    raw_ok = (
        "Let's do let's do twenty five seats for the starter tier. "
        "Or I'm sorry, not starter tier, standard tier. "
        "This shit is fucking broken in anti-gravity and user jot with UI in UX."
    )
    clean_ok = (
        "Let's do 25 seats for the standard tier. "
        "This shit is fucking broken in Antigravity and UserJot with UI and UX."
    )
    res_ok = verify_cleaned_transcript(raw_ok, clean_ok, context=ctx)
    assert res_ok.ok is True, f"Unexpected reject: {res_ok.notes}"
    assert "fucking broken" in res_ok.text
    assert "Antigravity" in res_ok.text
    assert "UserJot" in res_ok.text

    # MUST PASS: strip leaked [pause] tags and replace accidental em dash
    res_leak = verify_cleaned_transcript(
        "I want to check the database cleanly.",
        "I want [pause 1.8s] to check — the database cleanly.",
    )
    assert res_leak.ok is True
    assert "[pause" not in res_leak.text
    assert "—" not in res_leak.text

    # MUST REJECT: chatbot preamble
    assert not verify_cleaned_transcript("hello world", "Here is the cleaned transcript: Hello world.").ok

    # MUST PASS: legitimate leading "Okay" or "Sure" after stripping a filler
    assert verify_cleaned_transcript("Um, okay, looks good.", "Okay, looks good.").ok is True
    assert verify_cleaned_transcript("Uh, sure, let's do that.", "Sure, let's do that.").ok is True

    # MUST REJECT: leaked Active Context
    assert not verify_cleaned_transcript("hello", "[Active Context] App: Antigravity\nHello.").ok

    # MUST REJECT: profanity censorship
    res_prof = verify_cleaned_transcript(
        "This shit is fucking broken every single time.",
        "This stuff is freaking broken every single time.",
    )
    assert res_prof.ok is False
    assert "profanity_censored" in res_prof.notes

    # MUST REJECT: bloat / answering user prompt
    res_bloat = verify_cleaned_transcript(
        "How do I configure the database connection string?",
        "To configure the database connection string, open your config file and enter your host, port, username, password, and database name carefully before saving changes.",
    )
    assert res_bloat.ok is False
    assert "bloat" in res_bloat.notes

    # MUST REJECT: severe truncation / summarization
    res_trunc = verify_cleaned_transcript(
        "First we need to audit the public feedback page and compare it against the admin feedback page and the support page and also check every button state and permission toggle carefully.",
        "Audit the pages and buttons.",
    )
    assert res_trunc.ok is False
    assert "truncation" in res_trunc.notes

    # MUST REJECT: novel hallucinated content insertion
    res_drift = verify_cleaned_transcript(
        "Let's ship the dashboard page tomorrow morning after testing.",
        "Let's ship the dashboard page tomorrow morning after testing and deploy Kubernetes Prometheus Grafana alerting pipelines.",
    )
    assert res_drift.ok is False

    # MUST PASS: append terminal period on non-terminal outputs, skip in terminals
    assert verify_cleaned_transcript("Mm-hmm.", "Mm-hmm").text == "Mm-hmm."
    term_ctx = DictationContext(app_name="Windows Terminal", is_terminal=True)
    assert verify_cleaned_transcript("git status", "git status", context=term_ctx).text == "git status"

    # MUST REJECT: punctuation collapse on long unpunctuated output
    wall = " ".join(["word"] * 45)
    res_punct = verify_cleaned_transcript(wall, wall)
    assert res_punct.ok is False
    assert "punctuation_collapse" in res_punct.notes


def test_unified_pipeline_runs_full_context_and_falls_back_on_verifier_reject() -> None:
    from ptater.lookback import ContextCleanupPipeline
    from ptater.targeting import DictationContext
    from ptater.vram_guard import select_cleanup_tier

    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()
    seen_contexts: list[object] = []

    class _MockEngine:
        repo_id = "Qwen/Qwen3-8B-GGUF"
        filename = "Qwen3-8B-Q4_K_M.gguf"
        is_loaded = True
        last_used_ts = 5.0

        def load(self, on_status=None):
            del on_status
            return True

        def unload(self):
            self.is_loaded = False

        def clean(self, annotated_text, context=None, vocabulary=None, timeout_s=25.0):
            del vocabulary, timeout_s
            seen_contexts.append(context)
            if "censor_me" in annotated_text:
                return "This stuff is freaking broken right now."
            return "Testing Antigravity cleanup cleanly."

    tier = select_cleanup_tier(12288.0, "cuda", "nvidia", "RTX 4070")
    pipe = ContextCleanupPipeline(spacy_cleaner, engine=_MockEngine(), tier=tier)
    assert pipe.is_hardware_eligible() is True
    assert pipe.tier_info.tier == "mid"

    ctx = DictationContext(app_name="Antigravity", window_title="P-Tater")
    ok_res = pipe.clean_final("testing anti-gravity cleanup cleanly", use_gpu=True, context=ctx)
    assert ok_res.guardrail_intervened is False
    assert ok_res.text == "Testing Antigravity cleanup cleanly."
    assert seen_contexts[-1] == ctx

    rej_res = pipe.clean_final("censor_me this shit is fucking broken right now", use_gpu=True, context=ctx)
    assert rej_res.guardrail_intervened is True
    assert "profanity_censored" in rej_res.guardrail_notes
    assert "fucking broken" in rej_res.text


def test_llama_server_fast_flags_and_legacy_fallback() -> None:
    from pathlib import Path
    from ptater.lookback import _LlamaServerProcess

    srv = _LlamaServerProcess("Qwen/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf", ctx_size=8192)
    exe = Path("llama-server.exe")
    gguf = Path("model.gguf")
    fast_cmd = srv._build_launch_cmd(exe, gguf, 12345, use_fast_flags=True)
    assert "-ctk" in fast_cmd and "q8_0" in fast_cmd
    assert "-ctv" in fast_cmd
    assert "--spec-type" in fast_cmd and "ngram-simple" in fast_cmd

    safe_cmd = srv._build_launch_cmd(exe, gguf, 12345, use_fast_flags=False)
    assert "-ctk" not in safe_cmd
    assert "-ctv" not in safe_cmd
    assert "--spec-type" not in safe_cmd

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, rc: int | None) -> None:
            self.returncode = rc
            self.pid = 42

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            del timeout
            return 0

        def kill(self):
            self.returncode = -9

    def fake_popen(cmd, **_kw):
        seen_cmds.append(list(cmd))
        # First launch exits early as if binary lacks --spec-type; second stays healthy
        return _FakeProc(rc=1 if len(seen_cmds) == 1 else None)

    class _OkResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with (
        patch("ptater.lookback.ensure_local_llama_server", return_value=exe),
        patch("ptater.lookback.ensure_local_gguf_model", return_value=gguf),
        patch("ptater.lookback._pick_free_local_port", return_value=12345),
        patch("ptater.lookback.subprocess.Popen", side_effect=fake_popen),
        patch("ptater.lookback.win32_api.assign_pid_to_job"),
        patch("urllib.request.urlopen", return_value=_OkResp()),
    ):
        assert srv.load() is True
    try:
        assert len(seen_cmds) == 2
        assert "--spec-type" in seen_cmds[0]
        assert "-ctk" in seen_cmds[0]
        assert "--spec-type" not in seen_cmds[1]
        assert "-ctk" not in seen_cmds[1]
    finally:
        srv.unload()


def test_streaming_session_hidden_bg_45s_commit_and_callback() -> None:
    rec = _FakeLazyRecorder()
    eng = _FakeLazyEngine()
    eng.is_loaded = True
    callbacks: list[list[WordSpan]] = []

    sess = StreamingSession(
        rec,
        eng,
        live_preview_enabled=False,
        on_committed_words=lambda words: callbacks.append(words),
    )
    sess.HIDDEN_BG_CHUNK_S = 0.25
    sess.HIDDEN_BG_OVERLAP_S = 0.08
    sess.start()
    try:
        rec.push_speech(0.15)
        time.sleep(0.22)
        assert eng.partial_calls == 0
        assert callbacks == []

        rec.push_speech(0.25)
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline and not callbacks:
            time.sleep(0.03)
        assert eng.partial_calls >= 1
        assert len(callbacks) >= 1
        assert callbacks[0][0].text == "w1"
        assert sess._active_start_sample > 0
    finally:
        sess.cancel()


def test_validate_and_apply_reconcile_patches_guardrails() -> None:
    from ptater.lookback import validate_and_apply_reconcile_patches

    doc = (
        "We checked kestril early on, and then kes trail crashed again. "
        "It hit a bad bar. And the the worker restarted cleanly. "
        "This shit is fucking broken in foo bar. "
        "Later I spelled it out: K-E-S-T-R-E-L, Kestrel and also Xylor. "
        "This sentence is a quick test with hello inside."
    )
    patched, applied, rejected = validate_and_apply_reconcile_patches(
        doc,
        [
            {"find": "kestril", "replace": "Kestrel"},
            {"find": "kes trail", "replace": "Kestrel"},
            {"find": "bar. And", "replace": "bar, and"},
            {"find": "the the", "replace": "the"},
            {"find": "fucking broken", "replace": "freaking broken"},
            {"find": "hello", "replace": "greetings"},
            {"find": "test", "replace": "quick"},
            {"find": "foo bar", "replace": "Xylor"},
        ],
    )
    assert "kestril" not in patched
    assert "kes trail" not in patched
    assert patched.count("Kestrel") == 3
    assert "bar, and" in patched
    assert "the the" not in patched
    assert "fucking broken" in patched
    assert "hello" in patched
    assert "quick test" in patched
    assert "Xylor" in patched
    assert any(r[2] == "profanity_changed" for r in rejected)
    assert any("blocked_non_phonetic" in r[2] for r in rejected)
    assert len(applied) >= 5

    # Anti-truncation: single edit deleting >15% of transcript is blocked
    big_doc = " ".join(f"word{i}" for i in range(40))
    span_del = " ".join(f"word{i}" for i in range(10))
    p_del, _, rej_del = validate_and_apply_reconcile_patches(
        big_doc,
        [{"find": span_del, "replace": "word0"}],
    )
    assert p_del == big_doc
    assert any(r[2] == "single_edit_deletion" for r in rej_del)

    # Anti-truncation: cumulative deletions across multiple valid edits exceeding 20% are blocked
    cum_doc = (
        "alpha alpha alpha alpha alpha "
        + " ".join(f"mid{i}" for i in range(10))
        + " beta beta beta beta beta "
        + " ".join(f"gap{i}" for i in range(10))
        + " gamma gamma gamma gamma gamma"
    )
    edits_cum = [
        {"find": "alpha alpha alpha alpha alpha", "replace": "alpha"},
        {"find": "beta beta beta beta beta", "replace": "beta"},
        {"find": "gamma gamma gamma gamma gamma", "replace": "gamma"},
    ]
    p_cum, app_cum, rej_cum = validate_and_apply_reconcile_patches(cum_doc, edits_cum)
    assert len(app_cum) >= 1
    assert any(r[2] == "total_deletion_limit" for r in rej_cum)
    assert p_cum != ""

    # Lowercase in-document phonetic fix accepted; unrelated in-doc synonym still rejected
    doc_ctx = (
        "The action lines sit too high. These icons should be bigger. "
        "This sentence is a quick test for timing."
    )
    p_ctx, app_ctx, rej_ctx = validate_and_apply_reconcile_patches(
        doc_ctx,
        [
            {"find": "action lines", "replace": "action icons"},
            {"find": "test", "replace": "quick"},
        ],
    )
    assert "action icons" in p_ctx
    assert "quick test" in p_ctx
    assert ("action lines", "action icons") in app_ctx
    assert any("blocked_non_phonetic" in r[2] for r in rej_ctx)

    # Standalone hesitation filler deletion (both "" and capitalized next word)
    doc_fill = "Um, article needs a header. Also, Um, it looks clean."
    p_fill, _, _ = validate_and_apply_reconcile_patches(
        doc_fill,
        [
            {"find": "Um, article", "replace": "Article"},
            {"find": "Um, ", "replace": ""},
        ],
    )
    assert "Um," not in p_fill
    assert "Article needs a header." in p_fill

    # Explicit retraction deletion allowed under 15%, arbitrary deletion to "" blocked
    doc_ret = (
        "We should add a search bar and keep the sidebar open across page transitions on desktop and mobile views while preserving user filter preferences and scroll positions automatically. "
        "We should also confirm the status badges stay aligned cleanly inside every table row without clipping long labels or pushing action buttons off screen on narrow laptops. "
        "Having a tooltip. Never mind, forget I said anything. "
        "Next, make the retry button match the widget behavior cleanly across all states."
    )
    p_ret, app_ret, rej_ret = validate_and_apply_reconcile_patches(
        doc_ret,
        [
            {"find": "Having a tooltip. Never mind, forget I said anything. ", "replace": ""},
            {"find": "keep the sidebar open", "replace": ""},
        ],
    )
    assert "forget I said anything" not in p_ret
    assert "keep the sidebar open" in p_ret
    assert any(r[2] == "empty_replacement" for r in rej_ret)
    assert any("forget I said anything" in a[0] for a in app_ret)

    # 26-word explicit retraction allowed under 15%, plus post-deletion space/cap polish preserving \n\n
    long_filler = " ".join(
        [
            "We need to keep the settings drawer predictable across desktop and laptop screens while preserving saved filters and keyboard navigation behavior for every user session."
        ]
        * 7
    )
    retraction_26 = (
        "Maybe we should also consider adding a tiny experimental animation on the status pill footer for Tuesday. "
        "Never mind, forget I said anything about that idea."
    )
    assert len(retraction_26.split()) == 26
    doc_26 = f"{long_filler} {retraction_26} and then keep going.\n\nNext paragraph stays separate."
    p_26, app_26, rej_26 = validate_and_apply_reconcile_patches(
        doc_26,
        [{"find": retraction_26, "replace": ""}],
    )
    assert app_26 == [(retraction_26, "")]
    assert not rej_26
    assert "And then keep going." in p_26
    assert "\n\nNext paragraph stays separate." in p_26
    assert "  " not in p_26

    # Deleting "Um, " right after a period capitalizes the next sentence start cleanly
    p_cap, _, _ = validate_and_apply_reconcile_patches(
        "First sentence. Um, second sentence.\n\nThird paragraph.",
        [{"find": "Um, ", "replace": ""}],
    )
    assert p_cap == "First sentence. Second sentence.\n\nThird paragraph."

    # Discourse-filler deletion ("you know") inside a verbatim phrase is accepted
    p_df, app_df, rej_df = validate_and_apply_reconcile_patches(
        "When opening a ticket, check the subject line of the you know initial open request carefully before creating a new post.",
        [{"find": "the subject line of the you know initial open request", "replace": "the subject line of the initial open request"}],
    )
    assert "you know" not in p_df
    assert "the subject line of the initial open request" in p_df
    assert len(app_df) == 1 and not rej_df

    # Duplicate (find, replace) entries are deduplicated instead of logged as overlapping_span rejects
    p_dup, app_dup, rej_dup = validate_and_apply_reconcile_patches(
        "At the start of the project we tested Kes Trail early in staging and checked Kes Trail again in production before spelling K-E-S-T-R-E-L, Kestrel.",
        [
            {"find": "Kes Trail", "replace": "Kestrel"},
            {"find": "Kes Trail", "replace": "Kestrel"},
            {"find": "Kes Trail", "replace": "Kestrel"},
        ],
    )
    assert "Kes Trail" not in p_dup
    assert p_dup.count("Kestrel") == 3
    assert len(app_dup) == 2
    assert rej_dup == []


def test_rolling_cleanup_session_flows_and_reconcile_guard() -> None:
    import json
    from ptater.lookback import (
        ContextCleanupPipeline,
        FullContextCleanerEngine,
        LookbackResult,
        RollingCleanupSession,
    )
    from ptater.targeting import DictationContext
    from ptater.vram_guard import select_cleanup_tier

    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()

    class _StubRollingEngine:
        repo_id = "Qwen/Qwen3-14B-GGUF"
        filename = "Qwen3-14B-Q4_K_M.gguf"
        is_loaded = True
        last_used_ts = 1.0

        def __init__(self) -> None:
            self.clean_calls: list[str] = []
            self.reconcile_calls: list[str] = []

        def load(self, on_status=None):
            del on_status
            return True

        def unload(self):
            self.is_loaded = False

        def clean(self, annotated_text, context=None, prior_context="", vocabulary=None, timeout_s=25.0):
            del context, prior_context, vocabulary, timeout_s
            self.clean_calls.append(annotated_text)
            words = [w for w in annotated_text.split() if not w.startswith("[pause")]
            # Produce punctuated output to satisfy verifier
            parts = []
            for idx, w in enumerate(words):
                parts.append(w + ("." if (idx + 1) % 12 == 0 or idx == len(words) - 1 else ""))
            return " ".join(parts)

        def reconcile(self, assembled_text, context=None, vocabulary=None, timeout_s=15.0):
            del context, vocabulary, timeout_s
            self.reconcile_calls.append(assembled_text)
            fixed = assembled_text.replace("kestril", "Kestrel")
            return LookbackResult(
                text=fixed,
                applied_edits=[("kestril", "Kestrel")] if fixed != assembled_text else [],
                rejected_edits=[],
                elapsed_s=0.05,
                used_llm=True,
            )

    tier = select_cleanup_tier(24564.0, "cuda", "nvidia", "RTX 3090 Ti")
    stub_eng = _StubRollingEngine()
    pipe = ContextCleanupPipeline(spacy_cleaner, engine=stub_eng, tier=tier)

    # 1. Short recording bypasses rolling and calls clean_final directly
    short_words = [WordSpan(f"s{i}", i * 0.3, (i + 1) * 0.3) for i in range(10)]
    short_sess = RollingCleanupSession(pipe, context=DictationContext(app_name="Test"))
    short_sess.on_committed_words(short_words)
    assert stub_eng.clean_calls == []
    res_short = short_sess.finalize(" ".join(w.text for w in short_words), words=short_words, use_gpu=True)
    assert "rolling:" not in res_short.guardrail_notes
    assert len(stub_eng.reconcile_calls) == 0

    # 2. 45s trail protection: even 420 words ending within last 45s won't trigger background clean
    trail_words = [WordSpan(f"t{i}", i * 0.1, i * 0.1 + 0.09) for i in range(420)]
    trail_sess = RollingCleanupSession(pipe, context=DictationContext(app_name="Test"))
    trail_sess.on_committed_words(trail_words)
    assert len(stub_eng.clean_calls) == 1  # only short_sess finalize ran
    trail_sess.cancel()

    # 3. Multi-block background clean + tail clean + global reconcile
    stub_eng.clean_calls.clear()
    stub_eng.reconcile_calls.clear()
    long_words: list[WordSpan] = []
    t = 0.0
    for i in range(950):
        tok = "kestril" if i == 10 else f"word{i}"
        long_words.append(WordSpan(tok, t, t + 0.25))
        t += 0.9 if i == 400 else 0.3
    roll_sess = RollingCleanupSession(pipe, context=DictationContext(app_name="Test"))
    roll_sess.on_committed_words(long_words)
    if roll_sess._worker is not None:
        roll_sess._worker.join(timeout=5.0)
    assert len(stub_eng.clean_calls) >= 1
    assert len(roll_sess._cleaned_chunks) >= 1

    res_long = roll_sess.finalize(" ".join(w.text for w in long_words), words=long_words, use_gpu=True)
    assert "rolling:" in res_long.guardrail_notes
    assert "reconcile:1" in res_long.guardrail_notes
    assert "Kestrel" in res_long.text
    assert len(stub_eng.reconcile_calls) == 1

    # 4. Prefix mismatch falls back cleanly to clean_final
    stub_eng.clean_calls.clear()
    stub_eng.reconcile_calls.clear()
    mismatch_sess = RollingCleanupSession(pipe)
    mismatch_sess.on_committed_words(long_words)
    if mismatch_sess._worker is not None:
        mismatch_sess._worker.join(timeout=5.0)
    altered_words = [WordSpan("different", w.start_s, w.end_s) if i == 0 else w for i, w in enumerate(long_words)]
    res_mm = mismatch_sess.finalize(" ".join(w.text for w in altered_words), words=altered_words, use_gpu=True)
    assert "rolling:" not in res_mm.guardrail_notes
    assert len(stub_eng.reconcile_calls) == 0

    # 5. FullContextCleanerEngine.reconcile respects ctx_size word guard and /completion json_schema
    real_eng = FullContextCleanerEngine(ctx_size=100)
    real_eng._server.port = 1
    too_long = " ".join(["w"] * 80)
    with patch.object(type(real_eng._server), "is_loaded", new=True):
        skip_res = real_eng.reconcile(too_long)
    assert skip_res.used_llm is False
    assert skip_res.text == too_long

    captured_body: dict = {}

    class _FakeResp:
        status = 200

        def read(self):
            return json.dumps({"content": json.dumps({"edits": [{"find": "kestril", "replace": "Kestrel"}]})}).encode("utf-8")

    class _FakeConn:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, _method, path, body=None, headers=None):
            del headers
            captured_body["path"] = path
            captured_body["payload"] = json.loads(body.decode("utf-8"))

        def getresponse(self):
            return _FakeResp()

        def close(self) -> None:
            pass

    real_eng2 = FullContextCleanerEngine(ctx_size=4096)
    real_eng2._server.port = 1
    with (
        patch.object(type(real_eng2._server), "is_loaded", new=True),
        patch("http.client.HTTPConnection", _FakeConn),
    ):
        rec_res = real_eng2.reconcile("We saw kestril before spelling K-E-S-T-R-E-L, Kestrel.")
    assert captured_body["path"] == "/completion"
    assert "json_schema" in captured_body["payload"]
    assert captured_body["payload"]["temperature"] == 0.0
    assert rec_res.used_llm is True
    assert "kestril" not in rec_res.text
    assert rec_res.text.count("Kestrel") == 2


def test_rolling_cleanup_keeps_inflight_block_on_finalize() -> None:
    from ptater.lookback import ContextCleanupPipeline, LookbackResult, RollingCleanupSession
    from ptater.targeting import DictationContext
    from ptater.vram_guard import select_cleanup_tier

    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()
    entered_clean = threading.Event()
    allow_finish = threading.Event()

    class _SlowBlockEngine:
        repo_id = "Qwen/Qwen3-14B-GGUF"
        filename = "Qwen3-14B-Q4_K_M.gguf"
        is_loaded = True
        last_used_ts = 1.0

        def __init__(self) -> None:
            self.clean_calls: list[int] = []
            self.reconcile_calls = 0

        def load(self, on_status=None):
            del on_status
            return True

        def unload(self):
            self.is_loaded = False

        def clean(self, annotated_text, context=None, prior_context="", vocabulary=None, timeout_s=25.0):
            import re
            del context, prior_context, vocabulary, timeout_s
            cleaned_in = re.sub(r"\[pause [^\]]+\]", " ", annotated_text)
            words = cleaned_in.split()
            self.clean_calls.append(len(words))
            if len(self.clean_calls) == 1:
                entered_clean.set()
                allow_finish.wait(timeout=3.0)
            parts = []
            for idx, w in enumerate(words):
                parts.append(w + ("." if (idx + 1) % 12 == 0 or idx == len(words) - 1 else ""))
            return " ".join(parts)

        def reconcile(self, assembled_text, context=None, vocabulary=None, timeout_s=15.0):
            del context, vocabulary, timeout_s
            self.reconcile_calls += 1
            return LookbackResult(
                text=assembled_text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=0.01,
                used_llm=True,
            )

    tier = select_cleanup_tier(24564.0, "cuda", "nvidia", "RTX 3090 Ti")
    eng = _SlowBlockEngine()
    pipe = ContextCleanupPipeline(spacy_cleaner, engine=eng, tier=tier)

    long_words: list[WordSpan] = []
    t = 0.0
    for i in range(600):
        long_words.append(WordSpan(f"w{i}", t, t + 0.25))
        t += 0.9 if i == 399 else 0.3

    sess = RollingCleanupSession(pipe, context=DictationContext(app_name="Test"))
    sess.on_committed_words(long_words)
    assert entered_clean.wait(timeout=2.0)

    threading.Timer(0.1, allow_finish.set).start()
    res = sess.finalize(" ".join(w.text for w in long_words), words=long_words, use_gpu=True)

    # First block was preserved (not re-cleaned), only remaining tail cleaned, reconcile ran once
    assert "rolling:1" in res.guardrail_notes
    assert len(eng.clean_calls) == 2
    assert sum(eng.clean_calls) == len(long_words)
    assert eng.reconcile_calls == 1
    assert sess._worker is None


def test_polish_chunk_guards_and_short_bypass() -> None:
    import json
    from ptater.lookback import FullContextCleanerEngine

    eng = FullContextCleanerEngine(ctx_size=8192)
    eng._server.port = 1
    calls: list[str] = []
    next_reply = {"text": ""}

    class _FakeResp:
        status = 200

        def read(self):
            return json.dumps({"content": next_reply["text"]}).encode("utf-8")

    class _FakeConn:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, _method, _path, body=None, headers=None):
            del headers
            calls.append(json.loads(body.decode("utf-8"))["prompt"])

        def getresponse(self):
            return _FakeResp()

        def close(self) -> None:
            pass

    short_p1 = "Just a quick short reply confirming the build passed cleanly."
    assert len(short_p1.split()) < 60
    with patch("http.client.HTTPConnection", _FakeConn):
        out_short = eng._polish_chunk(short_p1, raw_chunk=short_p1, port=1)
    assert out_short == short_p1
    assert calls == []

    long_p1 = (
        "We need to keep the settings drawer predictable across desktop and laptop screens, "
        "preserving saved filters and keyboard navigation behavior for every user session. "
        "This fucking dropdown keeps resetting whenever we switch tabs on the admin panel, "
        "and we need to make sure the border handle sits cleanly along the top edge so resizing feels natural. "
        "Also make sure hover states stay tight around the message bubble without shifting nearby layout items."
    )
    assert len(long_p1.split()) >= 60

    # Valid Pass 2 output is accepted
    valid_p2 = long_p1.replace("Also make sure", "\n\nAlso make sure")
    next_reply["text"] = valid_p2
    with (
        patch.object(type(eng._server), "is_loaded", new=True),
        patch("http.client.HTTPConnection", _FakeConn),
    ):
        out_ok = eng._polish_chunk(long_p1, raw_chunk=long_p1, port=1)
    assert "\n\nAlso make sure" in out_ok
    assert len(calls) == 1

    # Over-trimmed (>22% shorter without retraction cue) falls back to Pass 1
    next_reply["text"] = "We need to keep the settings drawer predictable. This fucking dropdown keeps resetting."
    with (
        patch.object(type(eng._server), "is_loaded", new=True),
        patch("http.client.HTTPConnection", _FakeConn),
    ):
        out_trim = eng._polish_chunk(long_p1, raw_chunk=long_p1, port=1)
    assert out_trim == long_p1

    # Dropped profanity outside an explicit retraction falls back to Pass 1
    next_reply["text"] = long_p1.replace("fucking ", "")
    with (
        patch.object(type(eng._server), "is_loaded", new=True),
        patch("http.client.HTTPConnection", _FakeConn),
    ):
        out_prof = eng._polish_chunk(long_p1, raw_chunk=long_p1, port=1)
    assert out_prof == long_p1


def test_parse_reconcile_edits_json_salvages_truncated_array() -> None:
    from ptater.lookback import _parse_reconcile_edits_json

    valid = '{"edits": [{"find": "blix", "replace": "Blyx"}, {"find": "Um, ", "replace": ""}]}'
    assert _parse_reconcile_edits_json(valid) == [
        {"find": "blix", "replace": "Blyx"},
        {"find": "Um, ", "replace": ""},
    ]

    truncated = (
        '{"edits": [{"find": "kestril", "replace": "Kestrel"}, '
        '{"find": "kes trail", "replace": "Kestrel"}, '
        '{"find": "unfinished item that got cut off mid-str'
    )
    assert _parse_reconcile_edits_json(truncated) == [
        {"find": "kestril", "replace": "Kestrel"},
        {"find": "kes trail", "replace": "Kestrel"},
    ]
    assert _parse_reconcile_edits_json("not json at all") == []


def test_rolling_cleanup_single_block_spacy_fallback_preserves_prior_blocks() -> None:
    from ptater.lookback import ContextCleanupPipeline, LookbackResult, RollingCleanupSession
    from ptater.targeting import DictationContext
    from ptater.vram_guard import select_cleanup_tier

    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()

    class _Block2FailEngine:
        repo_id = "bartowski/Qwen2.5-14B-Instruct-GGUF"
        filename = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        is_loaded = True
        last_used_ts = 1.0

        def __init__(self) -> None:
            self.reconcile_calls = 0

        def load(self, on_status=None):
            del on_status
            return True

        def unload(self):
            self.is_loaded = False

        def clean(self, annotated_text, context=None, prior_context="", vocabulary=None, timeout_s=25.0, allow_polish=True):
            import re
            del context, prior_context, vocabulary, timeout_s, allow_polish
            if "censor_blk2" in annotated_text:
                return "This stuff is freaking broken right now."
            cleaned_in = re.sub(r"\[pause [^\]]+\]", " ", annotated_text)
            words = cleaned_in.split()
            return " ".join(
                w + ("." if (i + 1) % 12 == 0 or i == len(words) - 1 else "")
                for i, w in enumerate(words)
            )

        def reconcile(self, assembled_text, context=None, vocabulary=None, timeout_s=15.0):
            del context, vocabulary, timeout_s
            self.reconcile_calls += 1
            return LookbackResult(
                text=assembled_text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=0.01,
                used_llm=True,
            )

    tier = select_cleanup_tier(24564.0, "cuda", "nvidia", "RTX 3090 Ti")
    eng = _Block2FailEngine()
    pipe = ContextCleanupPipeline(spacy_cleaner, engine=eng, tier=tier)

    # 3 blocks settled behind 45s trail (900 words * 0.3s = 270s total)
    long_words: list[WordSpan] = []
    t = 0.0
    for i in range(900):
        if i == 320:
            tok = "censor_blk2"
        elif i == 321:
            tok = "shit"
        elif i == 322:
            tok = "fucking"
        elif i == 323:
            tok = "broken"
        else:
            tok = f"w{i}"
        long_words.append(WordSpan(tok, t, t + 0.25))
        t += 0.3

    sess = RollingCleanupSession(pipe, context=DictationContext(app_name="Test"))
    sess.on_committed_words(long_words)
    if sess._worker is not None:
        sess._worker.join(timeout=5.0)

    res = sess.finalize(" ".join(w.text for w in long_words), words=long_words, use_gpu=True)
    assert "rolling:" in res.guardrail_notes
    assert "rolling_block_spacy:1" in res.guardrail_notes
    assert res.guardrail_intervened is True
    assert "fucking broken" in res.text
    assert eng.reconcile_calls == 1


def test_retry_instruction_stays_in_system_prompt_and_leak_is_blocked() -> None:
    from ptater.lookback import FullContextCleanerEngine, verify_cleaned_transcript

    eng = FullContextCleanerEngine(ctx_size=8192)
    extra = "IMPORTANT: Keep every original word, detail, and profanity intact while restoring full punctuation."
    prompt = eng._build_prompt("Transcript:\nhello world", extra_instruction=extra)
    sys_part, user_part = prompt.split("<|im_start|>user\n", 1)
    assert extra in sys_part
    assert extra not in user_part

    leaked = verify_cleaned_transcript(
        "Here is a normal spoken sentence about the glossary.",
        f"{extra} Here is a normal spoken sentence about the glossary.",
    )
    assert leaked.ok is False
    assert "prompt_leak" in leaked.notes

    leaked_punct = verify_cleaned_transcript(
        "Here is a normal spoken sentence about the glossary.",
        "IMPORTANT: Restore full natural commas, periods, and question marks throughout. Here is a normal spoken sentence about the glossary.",
    )
    assert leaked_punct.ok is False
    assert "prompt_leak" in leaked_punct.notes


def test_domain_brief_glossary_gate_and_prompt_formatting() -> None:
    import json
    from unittest.mock import patch

    from ptater.lookback import (
        FullContextCleanerEngine,
        format_cleanup_user_message,
        validate_and_apply_reconcile_patches,
    )

    msg = format_cleanup_user_message(
        "Check the lucid icon and violin project.",
        vocabulary=["Votlin (user's software project)"],
        domain_topic="Web chat UI review",
        domain_terms=["Lucide", "tooltip", "action icons"],
    )
    assert "[Inferred Domain Context" in msg
    assert "Web chat UI review" in msg
    assert "Lucide, tooltip, action icons" in msg
    assert "Learned glossary (only map a phonetic mishear when BOTH the sound and sentence context match the hint):" in msg
    assert "Votlin (user's software project)" in msg

    eng = FullContextCleanerEngine(ctx_size=8192)
    eng._server.port = 1
    http_calls = {"count": 0}
    resp_body = {"value": b"{}"}

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return resp_body["value"]

    class _FakeConn:
        def __init__(self, *_a, **_kw) -> None:
            http_calls["count"] += 1

        def request(self, *_a, **_kw) -> None:
            pass

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    sample = " ".join(["review"] * 30)
    with patch.object(type(eng._server), "is_loaded", new=True), patch("http.client.HTTPConnection", _FakeConn):
        resp_body["value"] = json.dumps(
            {"content": json.dumps({"topic": "React chat UI", "terms": ["Lucide", "tooltip", "lucide"]})}
        ).encode("utf-8")
        topic, terms = eng.infer_domain_brief(sample)
        assert topic == "React chat UI"
        assert terms == ["Lucide", "tooltip"]

        resp_body["value"] = b"not json"
        assert eng.infer_domain_brief(sample) == ("", [])

        calls_before = http_calls["count"]
        assert eng.extract_glossary_candidates("Just a quick casual update today.", "Just a quick casual update today.") == []
        assert http_calls["count"] == calls_before

        resp_body["value"] = json.dumps(
            {"content": json.dumps({"entries": [{"term": "Votlin", "hint": "user's software project"}]})}
        ).encode("utf-8")
        extracted = eng.extract_glossary_candidates(
            "My project is called Votlin and it is spelled V O T L I N.",
            "My project is called Votlin.",
        )
        assert http_calls["count"] == calls_before + 1
        assert extracted == [("Votlin", "user's software project")]

    patched, applied, rejected = validate_and_apply_reconcile_patches(
        "The lucid icon and action lines feel fast in the violin repo.",
        [
            {"find": "lucid", "replace": "Lucide"},
            {"find": "action lines", "replace": "action icons"},
            {"find": "fast", "replace": "Lucide"},
            {"find": "violin", "replace": "Votlin"},
        ],
        vocabulary=["Votlin (user's software project)"],
        domain_terms=["Lucide", "action icons"],
    )
    assert "Lucide" in patched
    assert "action icons" in patched
    assert "Votlin" in patched
    assert "feel fast in" in patched
    assert ("lucid", "Lucide") in applied
    assert ("action lines", "action icons") in applied
    assert ("violin", "Votlin") in applied
    assert any(r[0] == "fast" and r[1] == "Lucide" for r in rejected)

    from ptater.targeting import DictationContext

    patched_guard, applied_guard, rejected_guard = validate_and_apply_reconcile_patches(
        "Say public reply, then insert documentation article. Or insert feedback post.",
        [
            {"find": "insert documentation article.", "replace": "insert documentation."},
            {"find": "insert feedback post.", "replace": "insert feedback."},
            {"find": "public reply,", "replace": "public message,"},
        ],
        context=DictationContext(app_name="Antigravity", window_title="Message input in Antigravity"),
    )
    assert applied_guard == []
    assert patched_guard == "Say public reply, then insert documentation article. Or insert feedback post."
    assert any(r[0] == "insert documentation article." and r[2] == "pure_insertion_or_deletion" for r in rejected_guard)
    assert any(r[0] == "insert feedback post." and r[2] == "pure_insertion_or_deletion" for r in rejected_guard)
    assert any(r[0] == "public reply," and "blocked_non_phonetic" in r[2] for r in rejected_guard)

    spaced_out, spaced_app, _ = validate_and_apply_reconcile_patches(
        "Check lucid. Because icons matter.",
        [{"find": "lucid. ", "replace": "Lucide."}],
        domain_terms=["Lucide"],
    )
    assert spaced_out == "Check Lucide. Because icons matter."
    assert ("lucid. ", "Lucide.") in spaced_app

    long_find = "a few more pixels to the left and a lot more pixels right here"
    filler = " ".join(["context"] * 80)
    long_out, long_app, long_rej = validate_and_apply_reconcile_patches(
        f"{filler} Adjust {long_find}.",
        [{"find": long_find, "replace": "more pixels left and right"}],
    )
    assert long_app == []
    assert long_find in long_out
    assert any(r[0] == long_find and r[2] == "span_too_long" for r in long_rej)


def test_verifier_blocks_ungrounded_acronyms_and_silent_clause_drops() -> None:
    from ptater.lookback import verify_cleaned_transcript
    from ptater.phonetic import PhoneticCandidate

    # "the spell kit" -> "the SDK" must be rejected as ungrounded_term.
    bad_sdk = verify_cleaned_transcript(
        "I am not very familiar with the spell kit yet in this project.",
        "I am not very familiar with the SDK yet in this project.",
    )
    assert bad_sdk.ok is False
    assert any(n == "ungrounded_term:SDK" for n in bad_sdk.notes)

    # "spell kits" -> "SQL kits" must be rejected as ungrounded_term.
    bad_sql = verify_cleaned_transcript(
        "I do not know if we are using spell kits here for the pages.",
        "I do not know if we are using SQL kits here for the pages.",
    )
    assert bad_sql.ok is False
    assert any(n == "ungrounded_term:SQL" for n in bad_sql.notes)

    # Invented "Node.js" inserted 24 words before plain "node" must be blocked by tighter local_win.
    spacer = " ".join(["just", "checking", "the", "initial", "setup", "for", "this", "app", "before", "we", "move", "forward", "with", "testing", "everything", "locally", "and", "checking", "results", "here", "for", "the", "first", "time"])
    bad_node = verify_cleaned_transcript(
        f"Can you tell me why we wouldn't be using {spacer} into a node layer?",
        f"Can you tell me why we wouldn't be using Node.js? {spacer} into a Node layer.",
    )
    assert bad_node.ok is False
    assert any(n.startswith("ungrounded_term:Node") for n in bad_node.notes)

    # Phonetically + candidate-grounded "the spell kit" -> "SvelteKit" must pass.
    ok_svelte = verify_cleaned_transcript(
        "I am not very familiar with the spell kit yet in this project.",
        "I am not very familiar with SvelteKit yet in this project.",
        phonetic_candidates=[PhoneticCandidate("spell kit", "SvelteKit", "web framework", 0.91, "lexicon")],
    )
    assert ok_svelte.ok is True
    assert "SvelteKit" in ok_svelte.text

    # Silent non-retraction deletion of a >=12-word clause with >=7 distinct content words must be rejected.
    raw_drop = (
        "We need to build the real database schema now. "
        "Please make sure separate backend migration scripts run cleanly before deploying staging clusters tomorrow morning. "
        "Either way let us start visualizing real data inside the admin dashboard."
    )
    clean_drop = (
        "We need to build the real database schema now. "
        "Either way, let us start visualizing real data inside the admin dashboard."
    )
    bad_drop = verify_cleaned_transcript(raw_drop, clean_drop)
    assert bad_drop.ok is False
    assert "dropped_clause" in bad_drop.notes

    # Reconcile must block glue-only insertions (e.g. "a" / "and").
    from ptater.lookback import validate_and_apply_reconcile_patches

    glue_out, glue_app, glue_rej = validate_and_apply_reconcile_patches(
        "It should be first-class citizen, not a second-class one.",
        [{"find": "first-class citizen, not a second-class one.", "replace": "a first-class citizen, and not a second-class one."}],
    )
    assert glue_app == []
    assert glue_out == "It should be first-class citizen, not a second-class one."
    assert len(glue_rej) == 1

    # Spaced single-character codes assembled into uppercase IDs must pass ungrounded_term.
    ok_codes = verify_cleaned_transcript(
        "My order ID is B L Y X 4 9 and the team code is X Y Z.",
        "My order ID is BLYX49, and the team code is XYZ.",
    )
    assert ok_codes.ok is True

    # Explicit retraction deletion must STILL pass.
    raw_retract = (
        "On the calendar drawer we need a wide scroll bar and maybe swap the footer badge color. "
        "Actually scratch that, forget I said anything about the footer badge color. "
        "Anyway the margin needs a few more pixels."
    )
    clean_retract = (
        "On the calendar drawer, we need a wide scroll bar. "
        "Anyway, the margin needs a few more pixels."
    )
    ok_retract = verify_cleaned_transcript(raw_retract, clean_retract)
    assert ok_retract.ok is True
