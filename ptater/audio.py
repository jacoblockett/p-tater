"""Unbounded local microphone audio capture for P-Tater."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 512


def extract_voice_bands(
    mono: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    num_bands: int = 32,
) -> list[float]:
    """Compute num_bands log-spaced core vocal-range (100-2000 Hz) FFT magnitudes."""
    if mono.size < 16 or num_bands <= 0:
        return [0.0] * max(0, num_bands)

    win = np.hanning(mono.size).astype(np.float32)
    mag = np.abs(np.fft.rfft(mono * win)) / float(mono.size)
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sample_rate))
    hi_limit = min(2000.0, float(sample_rate) * 0.48)
    edges = np.geomspace(100.0, max(110.0, hi_limit), num_bands + 1)

    bands: list[float] = []
    denom = float(max(1, num_bands - 1))
    for i in range(num_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            val = float(np.max(mag[mask]))
        else:
            center = 0.5 * (edges[i] + edges[i + 1])
            nearest = int(np.argmin(np.abs(freqs - center)))
            val = float(mag[nearest])
        tilt = 1.0 + 0.75 * (i / denom)
        bands.append(val * tilt)
    return bands


def list_input_devices() -> list[tuple[int, str]]:
    """Return available audio input devices as (device_index, display_name)."""
    devices: list[tuple[int, str]] = []
    try:
        all_devs = sd.query_devices()
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels", 0)) > 0:
                devices.append((idx, str(dev.get("name", f"Device {idx}"))))
    except Exception:
        pass
    return devices


class AudioRecorder:
    """Continuous 16 kHz mono float32 microphone recorder with no duration cap."""

    def __init__(
        self,
        device: int | str | None = None,
        on_level: Callable[[float, float], None] | None = None,
        on_spectrum: Callable[[list[float]], None] | None = None,
        denoiser: Any | None = None,
    ) -> None:
        self._device = device
        self._on_level = on_level
        self._on_spectrum = on_spectrum
        self._denoiser = denoiser
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._total_samples = 0
        self._stream: sd.InputStream | None = None
        self._start_ts = 0.0
        self._running = False
        self._latest_rms = 0.0
        self._raw_queue: queue.Queue[np.ndarray | None] | None = None
        self._worker_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def elapsed_seconds(self) -> float:
        if not self._running or not self._start_ts:
            return self._total_samples / float(SAMPLE_RATE)
        return max(0.0, time.monotonic() - self._start_ts)

    @property
    def total_samples(self) -> int:
        with self._lock:
            return self._total_samples

    def _append_and_emit(self, chunk: np.ndarray) -> None:
        if chunk.size == 0:
            return
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        with self._lock:
            self._frames.append(chunk)
            self._total_samples += int(chunk.shape[0])
            self._latest_rms = rms
        if self._on_level is not None:
            try:
                self._on_level(rms, self.elapsed_seconds)
            except Exception:
                pass
        if self._on_spectrum is not None:
            try:
                bands = extract_voice_bands(chunk, SAMPLE_RATE, 32)
                self._on_spectrum(bands)
            except Exception:
                pass

    def _denoise_worker(self) -> None:
        q = self._raw_queue
        denoiser = self._denoiser
        if q is None or denoiser is None:
            return
        while True:
            item = q.get()
            if item is None:
                break
            cleaned = denoiser.process_chunk(item)
            self._append_and_emit(cleaned)

    def start(self, device: int | str | None = None) -> None:
        if device is not None or self._device is not None:
            target_dev = device if device is not None else self._device
        else:
            target_dev = None

        with self._lock:
            self._frames.clear()
            self._total_samples = 0
            self._latest_rms = 0.0

        self._start_ts = time.monotonic()
        self._running = True

        if self._denoiser is not None:
            self._raw_queue = queue.Queue()
            self._worker_thread = threading.Thread(
                target=self._denoise_worker, name="PTaterAudioDenoise", daemon=True
            )
            self._worker_thread.start()
        else:
            self._raw_queue = None
            self._worker_thread = None

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            del frames, time_info, status
            if not self._running:
                return
            mono = np.array(indata[:, 0], dtype=np.float32, copy=True)
            if self._raw_queue is not None:
                self._raw_queue.put(mono)
            else:
                self._append_and_emit(mono)

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            device=target_dev,
            callback=callback,
        )
        self._stream.start()

    def get_audio_slice(self, start_sample: int, end_sample: int | None = None) -> tuple[np.ndarray, int]:
        """Return contiguous float32 audio from start_sample to end_sample (or latest)."""
        with self._lock:
            total = self._total_samples
            stop = total if end_sample is None else min(end_sample, total)
            if start_sample >= stop or not self._frames:
                return np.empty((0,), dtype=np.float32), stop

            all_audio = np.concatenate(self._frames)
            return all_audio[start_sample:stop].copy(), stop

    def get_recent_rms(self, num_samples: int = 4096) -> float:
        with self._lock:
            if not self._frames:
                return 0.0
            collected: list[np.ndarray] = []
            needed = num_samples
            for chunk in reversed(self._frames):
                collected.append(chunk)
                needed -= len(chunk)
                if needed <= 0:
                    break
            tail = np.concatenate(list(reversed(collected)))[-num_samples:]
            return float(np.sqrt(np.mean(tail * tail))) if tail.size else 0.0

    def stop(self) -> np.ndarray:
        """Stop capturing and return the complete recorded audio buffer."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._raw_queue is not None and self._worker_thread is not None:
            self._raw_queue.put(None)
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
            self._raw_queue = None
            if self._denoiser is not None:
                tail = self._denoiser.flush()
                if tail.size:
                    with self._lock:
                        self._frames.append(tail)
                        self._total_samples += int(tail.shape[0])

        with self._lock:
            if not self._frames:
                return np.empty((0,), dtype=np.float32)
            return np.concatenate(self._frames)
