"""Unit tests for silence hallucination filtering, streaming finalization, and Parakeet model repo resolution."""

from pathlib import Path
from unittest.mock import patch

from ptater.transcriber import (
    _SILENCE_HALLUCINATIONS,
    WordSpan,
    ensure_local_parakeet_model,
    is_silence_hallucination,
)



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


def test_streaming_session_long_recording_uses_incremental_tail_and_custom_parakeet_repo(tmp_path: Path):
    import numpy as np
    from ptater.transcriber import SAMPLE_RATE, StreamingSession

    class _LongStubRecorder:
        def __init__(self, samples: int) -> None:
            self._audio = np.zeros(samples, dtype=np.float32)

        def stop(self):
            return self._audio

    class _LongStubEngine:
        def __init__(self) -> None:
            self.full_calls = 0
            self.seg_calls = 0

        def transcribe_full_audio(self, full_audio):
            del full_audio
            self.full_calls += 1
            return [WordSpan("full", 0.0, 1.0)]

        def transcribe_segment(self, audio_slice, *, time_offset_s=0.0, initial_prompt=None, fast_partial=False):
            del audio_slice, initial_prompt, fast_partial
            self.seg_calls += 1
            return [WordSpan("tail", time_offset_s + 0.1, time_offset_s + 0.4)]

    # > 65s recording with committed words uses incremental tail instead of full re-transcription
    rec = _LongStubRecorder(int(SAMPLE_RATE * 70.0))
    eng = _LongStubEngine()
    sess = StreamingSession(recorder=rec, engine=eng)
    sess._committed_words = [WordSpan("already", 0.0, 0.5), WordSpan("done", 60.0, 60.4)]
    sess._active_start_sample = int(SAMPLE_RATE * 62.0)

    raw, words, dur = sess.finalize()
    assert dur == 70.0
    assert eng.full_calls == 0
    assert eng.seg_calls == 1
    assert raw == "already done tail"
    assert [w.text for w in words] == ["already", "done", "tail"]

    # Custom HF repo ID containing "/" is honored instead of hardcoded v2 repo
    seen_repos: list[str] = []

    def fake_dl(repo_id: str, dest: Path) -> None:
        seen_repos.append(repo_id)
        dest.mkdir(parents=True, exist_ok=True)
        for fname in ("encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "nemo128.onnx", "vocab.txt", "config.json"):
            (dest / fname).write_bytes(b"X" * 128)

    with patch("ptater.transcriber.time.sleep", lambda _s: None):
        out_dir = ensure_local_parakeet_model(
            "org/custom-parakeet-onnx",
            download_fn=fake_dl,
            models_root=tmp_path,
            min_encoder_bytes=64,
        )
    assert seen_repos == ["org/custom-parakeet-onnx"]
    assert out_dir.is_dir()
