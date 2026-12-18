"""Unit tests for pause marker formatting and chunk splitting."""

from ptater.transcriber import (
    _SILENCE_HALLUCINATIONS,
    WordSpan,
    format_pause_annotated_text,
    is_silence_hallucination,
    split_annotated_chunks,
)


def test_pause_markers_inserted_by_word_gap():
    words = [
        WordSpan("Hello", 0.0, 0.3),
        WordSpan("world", 0.4, 0.8),
        WordSpan("how", 1.8, 2.0),       # gap 1.0s -> [PAUSE]
        WordSpan("are", 2.1, 2.3),
        WordSpan("you", 4.5, 4.8),       # gap 2.2s -> [LONG_PAUSE]
    ]
    out = format_pause_annotated_text(words, pause_s=0.85, long_pause_s=1.8)
    assert out == "Hello world [PAUSE] how are [LONG_PAUSE] you"


def test_split_annotated_chunks_prefers_pause_boundaries():
    words = []
    for i in range(12):
        words.append(f"w{i}")
        if i in (3, 7):
            words.append("[LONG_PAUSE]")
    annotated = " ".join(words)
    chunks = split_annotated_chunks(annotated, max_words=5)
    assert len(chunks) >= 2
    joined_words = " ".join(chunks).replace("[LONG_PAUSE]", "").split()
    assert joined_words == [f"w{i}" for i in range(12)]



def test_silence_hallucination_filter():
    assert "thank you" in _SILENCE_HALLUCINATIONS
    assert "see you next time" in _SILENCE_HALLUCINATIONS
    assert is_silence_hallucination("...") is True
    assert is_silence_hallucination(". . .") is True
    assert is_silence_hallucination("   ") is True
    assert is_silence_hallucination("Thank you.", no_speech_prob=0.52) is True
    assert is_silence_hallucination("See you next time!", avg_logprob=-0.90) is True
    assert is_silence_hallucination("Random silence artifact", no_speech_prob=0.72) is True
    assert is_silence_hallucination("Looping text", compression_ratio=2.8) is True
    assert (
        is_silence_hallucination(
            "Thank you.", no_speech_prob=0.05, avg_logprob=-0.20, compression_ratio=1.1
        )
        is False
    )
    assert (
        is_silence_hallucination(
            "Hello world.", no_speech_prob=0.08, avg_logprob=-0.25, compression_ratio=1.2
        )
        is False
    )



def test_streaming_session_low_rms_threshold_and_finalize_always_transcribes_soft_speech():
    import numpy as np
    from ptater.transcriber import StreamingSession

    assert StreamingSession.SILENCE_RMS_THRESHOLD <= 0.005

    class _StubRecorder:
        def stop(self):
            return np.zeros(8000, dtype=np.float32)

    class _StubEngine:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_segment(self, audio_slice, *, time_offset_s=0.0, initial_prompt=None, fast_partial=False):
            del audio_slice, time_offset_s, initial_prompt, fast_partial
            self.calls += 1
            return [WordSpan("soft", 0.0, 0.2), WordSpan("hello", 0.25, 0.45)]

    engine = _StubEngine()
    sess = StreamingSession(recorder=_StubRecorder(), engine=engine)
    assert sess._speech_detected_in_active is False
    raw, words, dur = sess.finalize()
    assert engine.calls == 1
    assert raw == "soft hello"
    assert len(words) == 2
    assert abs(dur - 0.5) < 1e-6
