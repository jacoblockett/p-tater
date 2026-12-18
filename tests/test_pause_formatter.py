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
