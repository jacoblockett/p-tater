"""Unit tests for pause marker formatting and chunk splitting."""

from ptater.transcriber import WordSpan, format_pause_annotated_text, split_annotated_chunks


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
