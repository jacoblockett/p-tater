"""Unit tests for metrics persistence, llama-server keep-alive/diagnostics, rolling geometry, and bug fixes."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ptater.app import _is_whisper_engine
from ptater.asr_worker import SubprocessASREngine, SubprocessParakeetEngine
from ptater.cleanup.llama_server import LlamaServerProcess
from ptater.cleanup.pipeline import (
    CleanupPipeline,
    RollingCleanupSession,
    _choose_block_end,
    _join_cleaned_blocks,
    _reconcile_reason,
    _sync_cross_block_terms,
)
from ptater.cleanup.verifier import _is_tech_style_term, verify_cleaned_transcript
from ptater.cleaner import PurposeBuiltCleaner
from ptater.metrics import DictationMetrics, MetricsStore, format_metrics_log_line
from ptater.phonetic import PhoneticCandidate
from ptater.targeting import DictationContext
from ptater.transcriber import StreamingSession, WhisperEngine, WordSpan


def test_metrics_store_writes_jsonl_and_rotates(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    store = MetricsStore(path, max_bytes=1024)
    m = DictationMetrics(
        duration_s=150.2,
        raw_words=320,
        clean_words=285,
        mode="cleaned",
        asr_engine="parakeet",
        asr_model="nemo-parakeet-tdt-0.6b-v2",
        asr_device="cuda",
        cleanup_tier="high",
        cleanup_model="Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        llama_fast_flags=True,
        rolling_blocks=2,
        tail_words=28,
        reconcile_ran=False,
        llama_tok_per_s=62.5,
        total_stop_to_paste_ms=640.0,
    )
    line = format_metrics_log_line(m)
    assert "reconcile=skip" in line
    assert "tok/s=62.5" in line

    for _ in range(5):
        store.record(m)
    assert path.is_file()
    backup = tmp_path / "metrics.jsonl.1"
    assert backup.is_file()
    parsed = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert parsed["raw_words"] == 320
    assert parsed["llama_fast_flags"] is True
    assert parsed["ts"]


def test_llama_server_single_slot_and_keep_alive_reconnect() -> None:
    srv = LlamaServerProcess("repo/m", "Qwen2.5-14B-Instruct-Q4_K_M.gguf", ctx_size=4096)
    cmd = srv._build_launch_cmd(Path("llama-server.exe"), Path("m.gguf"), 9999, use_fast_flags=True)
    assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "1"
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "4096"
    assert "-ctk" in cmd and "q8_0" in cmd
    assert "--spec-type" not in cmd

    srv.port = 9999
    attempts = {"count": 0}
    conns_created = {"count": 0}

    class _Resp:
        status = 200

        def read(self) -> bytes:
            return json.dumps(
                {
                    "content": "Clean text.",
                    "timings": {
                        "prompt_n": 100,
                        "cache_n": 400,
                        "predicted_n": 12,
                        "prompt_ms": 20.0,
                        "predicted_ms": 200.0,
                        "predicted_per_second": 60.0,
                    },
                }
            ).encode("utf-8")

    class _FakeConn:
        def __init__(self, *_a, **_kw) -> None:
            conns_created["count"] += 1

        def request(self, *_a, **_kw) -> None:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise http.client.RemoteDisconnected("stale keep-alive")

        def getresponse(self) -> _Resp:
            return _Resp()

        def close(self) -> None:
            pass

    with patch("http.client.HTTPConnection", _FakeConn):
        r1 = srv.post_completion({"prompt": "hi"})
        r2 = srv.post_completion({"prompt": "hi2"})
    assert r1.content == "Clean text."
    assert r1.stats.cache_n == 400
    assert r1.stats.tok_per_s == 60.0
    assert r2.content == "Clean text."
    # First conn disconnected and was replaced; second call reused the replacement conn.
    assert conns_created["count"] == 2
    assert attempts["count"] == 3


def test_join_cleaned_blocks_and_conditional_reconcile_gate() -> None:
    assert _join_cleaned_blocks(["We checked the drawer.", "drawer and fixed the margin."]) == (
        "We checked the drawer. And fixed the margin."
    )
    assert _join_cleaned_blocks(["We checked the", "the drawer."]) == "We checked the drawer."

    # Normal multi-block recording with no explicit spelling/retraction cues skips reconcile
    assert _reconcile_reason(
        "we updated the layout spacing and called it a library framework named foo",
        ["We updated the layout spacing.", "And checked the dark theme colors."],
        [],
        [],
    ) == ""

    # Single block skips reconcile even with explicit spelling cue (full context already seen)
    assert _reconcile_reason(
        "the vendor is spelled B-L-Y-X and it arrived",
        ["The vendor is Blyx."],
        [],
        [],
    ) == ""

    # Multi-block explicit spelling cue triggers reconcile
    assert _reconcile_reason(
        "the vendor is spelled B-L-Y-X and it arrived",
        ["We ordered cedar from blix.", "The vendor is spelled B-L-Y-X, Blyx."],
        [],
        [],
    ) == "spelling_cue"

    # Retraction near start of block 2 triggers reconcile
    assert _reconcile_reason(
        "normal text",
        ["Paint the legs blue.", "Never mind, forget I said that. Keep the oak."],
        [],
        [],
    ) == "cross_block_retraction"

    # Simple cross-block term casing no longer triggers slow LLM reconcile;
    # _sync_cross_block_terms handles canonical tech-style casing deterministically in <1ms.
    cand = PhoneticCandidate(span="spell kit", term="SvelteKit", hint="web framework", score=0.9, source="glossary")
    assert _reconcile_reason(
        "plain text",
        ["We use sveltekit for the frontend.", "Now let us check SvelteKit backend routes."],
        [cand],
        ["SvelteKit"],
    ) == ""
    synced = _sync_cross_block_terms(
        ["We use sveltekit and pyside6 here.", "We also fixed userjot in SvelteKit and PySide6."],
        ["SvelteKit", "PySide6", "UserJot"],
    )
    assert synced[0] == "We use SvelteKit and PySide6 here."


def test_is_tech_style_term_ignores_lowercase_hyphen_compounds() -> None:
    assert _is_tech_style_term("twenty-five") is False
    assert _is_tech_style_term("real-time") is False
    assert _is_tech_style_term("word-only") is False
    assert _is_tech_style_term("built-in") is False
    assert _is_tech_style_term("P-Tater") is True
    assert _is_tech_style_term("gpt-4") is True
    assert _is_tech_style_term("PySide6") is True
    assert _is_tech_style_term("kubectl") is True
    assert _is_tech_style_term("foo_bar") is True


def test_clean_final_retries_on_profanity_censored() -> None:
    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()
    seen_instructions: list[str] = []

    class _MockEngine:
        repo_id = "r"
        filename = "m"
        is_loaded = True
        fast_flags_active = True
        last_used_ts = 1.0

        def clean(self, _text, *, extra_instruction="", **_kw):
            seen_instructions.append(extra_instruction)
            if len(seen_instructions) == 1:
                return "This stuff is freaking broken right now."
            return "This shit is fucking broken right now."

    pipe = CleanupPipeline(spacy_cleaner, engine=_MockEngine())
    res = pipe.clean_final("this shit is fucking broken right now", use_gpu=True)
    assert len(seen_instructions) == 2
    assert "profanity intact" in seen_instructions[1]
    assert res.guardrail_intervened is False
    assert "fucking broken" in res.text


def test_streaming_finalize_keeps_committed_prefix_under_65s() -> None:
    class _Rec:
        def stop(self) -> np.ndarray:
            return np.full(16000 * 30, 0.05, dtype=np.float32)

    class _Eng:
        is_loaded = True
        full_called = False
        seg_calls = 0

        def transcribe_full_audio(self, _audio: np.ndarray):
            self.full_called = True
            return [WordSpan("FULL", 0.0, 1.0)]

        def transcribe_segment(self, _audio: np.ndarray, time_offset_s: float = 0.0, **_kw):
            self.seg_calls += 1
            return [WordSpan("tail", time_offset_s, time_offset_s + 1.0)]

    eng = _Eng()
    sess = StreamingSession(_Rec(), eng, live_preview_enabled=False)
    sess._committed_words = [WordSpan("prefix", 0.0, 15.0)]
    sess._active_start_sample = 16000 * 15

    raw, words, dur = sess.finalize()
    assert eng.full_called is False
    assert eng.seg_calls == 1
    assert raw == "prefix tail"
    assert len(words) == 2
    assert dur == 30.0
    assert sess.last_finalize_stats["used_full_audio"] is False


def test_is_whisper_engine_handles_subprocess_wrappers() -> None:
    assert _is_whisper_engine(SubprocessASREngine("whisper", "large-v3-turbo")) is True
    assert _is_whisper_engine(SubprocessParakeetEngine("nemo-parakeet-tdt-0.6b-v2")) is False
    assert _is_whisper_engine(WhisperEngine("large-v3-turbo")) is True


def test_verifier_allows_retracted_profanity_but_blocks_censorship() -> None:
    retracted = verify_cleaned_transcript(
        "The crash was two days ago, I don't know, fuck it, whatever. We fixed the memory leak cleanly today.",
        "The crash was two days ago. We fixed the memory leak cleanly today.",
    )
    assert retracted.ok is True

    censored = verify_cleaned_transcript(
        "What in the ever-living fuck are they actually doing to make this work properly?",
        "What are they actually doing to make this work properly?",
    )
    assert censored.ok is False
    assert "profanity_censored" in censored.notes


def test_choose_block_end_prefers_sentence_over_thinking_pause_and_avoids_hanging_words() -> None:
    # Build 260 words with a sentence boundary at index 195 and a 0.65s mid-sentence pause at index 230 after "to".
    words: list[WordSpan] = []
    t = 0.0
    for i in range(260):
        if i == 194:
            tok = "cleanly."
        elif i == 229:
            tok = "to"
        else:
            tok = f"w{i}"
        words.append(WordSpan(tok, t, t + 0.25))
        t += 0.9 if i == 229 else 0.3
    assert _choose_block_end(words, 0, len(words), 180, 260) == 195

    # Without sentence punctuation or long >=1.2s pause, wait before safety cap instead of cutting mid-sentence.
    no_punct_words: list[WordSpan] = []
    t = 0.0
    for i in range(260):
        tok = "to" if i == 229 else f"w{i}"
        no_punct_words.append(WordSpan(tok, t, t + 0.25))
        t += 0.9 if i == 229 else 0.3
    assert _choose_block_end(no_punct_words, 0, len(no_punct_words), 180, 260) is None

    # Past safety cap (max_words + 40 = 300), nudge back off a hanging word.
    cap_words: list[WordSpan] = []
    t = 0.0
    for i in range(300):
        tok = "to" if i == 259 else f"w{i}"
        cap_words.append(WordSpan(tok, t, t + 0.25))
        t += 0.3
    assert _choose_block_end(cap_words, 0, len(cap_words), 180, 260) == 259


def test_reconcile_reason_ignores_bare_spelt_and_catches_broken_seam() -> None:
    assert _reconcile_reason(
        "I tried to say spelt and spelt kit in the sentence.",
        ["I tried to say spelt and spelt kit.", "That is the whole idea."],
        [],
        [],
    ) == ""
    assert _reconcile_reason(
        "normal text here",
        ["We need to be able to.", "Do that in a clean way."],
        [],
        [],
    ) == "broken_seam"
    assert _reconcile_reason(
        "normal text here",
        ["We need to fix this.", "right now before shipping."],
        [],
        [],
    ) == "broken_seam"


def test_verifier_catches_id116_dropped_sentence_and_ungrounded_context_overwrite() -> None:
    raw = (
        "When I look at the transcript, it looks like even just me trying to spell out a word "
        "just completely denied its existence. I don't know if that's going to end up in the "
        "final cleanup, but it disappeared in the live transcription anyway. Um, I tried to spell "
        "the word that failed that starts with an s. Anyway, the point is I don't want that word "
        "to switch to the technical term."
    )
    dropped = (
        "When I look at the transcript, it looks like even just me trying to spell out a word "
        "completely denied its existence. I don't know if that's going to end up in the final "
        "cleanup, but it disappeared in the live transcription anyway. Anyway, the point is I "
        "don't want that word to switch to the technical term."
    )
    res_drop = verify_cleaned_transcript(raw, dropped)
    assert res_drop.ok is False
    assert "dropped_clause" in res_drop.notes

    ctx = DictationContext(app_name="Antigravity", window_title="p-tater - Antigravity")
    bad_ctx = verify_cleaned_transcript(
        "I hit control twice to activate this project and check the window title.",
        "I hit control twice to activate the Antigravity application and check the window title.",
        context=ctx,
    )
    assert bad_ctx.ok is False
    assert "ungrounded_term:Antigravity" in bad_ctx.notes

    good_ctx = verify_cleaned_transcript(
        "I am working with the anti-gravity application right now.",
        "I am working with the Antigravity application right now.",
        context=ctx,
    )
    assert good_ctx.ok is True

    # Curly apostrophes normalized to straight ASCII quotes when raw input is straight ASCII.
    norm_q = verify_cleaned_transcript(
        "I don't think it's going to break the build today.",
        "I don\u2019t think it\u2019s going to break the build today.",
    )
    assert norm_q.ok is True
    assert "\u2019" not in norm_q.text
    assert "don't" in norm_q.text and "it's" in norm_q.text
