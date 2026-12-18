"""Local real-time DeepFilterNet3 ONNX noise suppression with selectable strength."""

from __future__ import annotations

import gc
import threading
from typing import Any

import numpy as np

NOISE_SUPPRESSION_LEVELS = ("off", "low", "medium", "high")

_ATTEN_LIM_BY_LEVEL: dict[str, float | None] = {
    "low": 8.0,
    "medium": 16.0,
    "high": None,
}


def normalize_suppression_level(value: str | None) -> str:
    """Normalize noise suppression preference string to one of off, low, medium, or high."""
    if not isinstance(value, str):
        return "medium"
    cleaned = value.strip().lower()
    return cleaned if cleaned in NOISE_SUPPRESSION_LEVELS else "medium"


class DenoiserSession:
    """Per-recording stateful streaming denoiser operating on 16 kHz mono float32 chunks."""

    def __init__(self, stream: Any, sample_rate: int = 16000) -> None:
        self._stream = stream
        self._sample_rate = int(sample_rate)

    def process_chunk(self, mono: np.ndarray) -> np.ndarray:
        """Denoise a single streaming audio chunk, falling back cleanly on error."""
        x = np.ascontiguousarray(mono, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        try:
            out = np.ascontiguousarray(self._stream.process(x, self._sample_rate), dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(out)):
                return x
            return out
        except Exception:
            return x

    def flush(self) -> np.ndarray:
        """Flush buffered tail audio at the end of a recording."""
        try:
            out = np.ascontiguousarray(self._stream.flush(), dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(out)):
                return np.empty((0,), dtype=np.float32)
            return out
        except Exception:
            return np.empty((0,), dtype=np.float32)


class NoiseSuppressor:
    """Thread-safe shared DeepFilterNet3 ONNX model manager."""

    def __init__(self) -> None:
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the shared DeepFilterNet3 ONNX model once into memory."""
        with self._lock:
            if self._model is not None:
                return
            from deepfilter_stream import DeepFilterModel

            self._model = DeepFilterModel()

    def unload(self) -> None:
        """Release the shared DeepFilterNet3 ONNX model from memory."""
        with self._lock:
            if self._model is None:
                return
            self._model = None
        gc.collect()

    def create_session(self, level: str = "medium", sample_rate: int = 16000) -> DenoiserSession | None:
        """Create a fresh streaming DenoiserSession, or None when noise suppression is off."""
        norm = normalize_suppression_level(level)
        if norm == "off":
            return None
        self.load()
        with self._lock:
            atten = _ATTEN_LIM_BY_LEVEL[norm]
            stream = self._model.new_stream(atten_lim_db=atten)
        return DenoiserSession(stream, sample_rate=sample_rate)
