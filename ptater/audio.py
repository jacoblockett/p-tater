"""Unbounded local microphone audio capture for P-Tater."""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
import functools
import logging
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import sounddevice as sd

_LOG = logging.getLogger("ptater")

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 512


@functools.lru_cache(maxsize=8)
def _voice_band_plan(
    n_samples: int,
    sample_rate: int,
    num_bands: int,
) -> tuple[np.ndarray, tuple[tuple[int, int, float], ...]]:
    """Precompute Hann window, FFT bin slices, and tilt weights for vocal-range band extraction."""
    win = np.hanning(n_samples).astype(np.float32)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate))
    hi_limit = min(2000.0, float(sample_rate) * 0.48)
    edges = np.geomspace(100.0, max(110.0, hi_limit), num_bands + 1)

    denom = float(max(1, num_bands - 1))
    slices: list[tuple[int, int, float]] = []
    for i in range(num_bands):
        lo = int(np.searchsorted(freqs, edges[i], side="left"))
        hi = int(np.searchsorted(freqs, edges[i + 1], side="left"))
        if hi <= lo:
            center = 0.5 * (edges[i] + edges[i + 1])
            nearest = int(np.argmin(np.abs(freqs - center)))
            lo, hi = nearest, nearest + 1
        tilt = 1.0 + 0.75 * (i / denom)
        slices.append((lo, hi, tilt))
    return win, tuple(slices)


def extract_voice_bands(
    mono: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    num_bands: int = 32,
) -> list[float]:
    """Compute num_bands log-spaced core vocal-range (100-2000 Hz) FFT magnitudes."""
    if mono.size < 16 or num_bands <= 0:
        return [0.0] * max(0, num_bands)

    win, band_slices = _voice_band_plan(int(mono.size), int(sample_rate), int(num_bands))
    mag = np.abs(np.fft.rfft(mono * win)) / float(mono.size)
    return [float(np.max(mag[lo:hi])) * tilt for lo, hi, tilt in band_slices]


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


def resolve_input_device(device: int | str | None) -> int | str | None:
    """Resolve a persisted device name or index to an active input device index (or None for default)."""
    if device is None:
        return None
    if isinstance(device, int):
        return device
    target = str(device).strip()
    if not target:
        return None
    devices = list_input_devices()
    for idx, name in devices:
        if name == target:
            return idx
    low_target = target.lower()
    for idx, name in devices:
        if name.lower() == low_target:
            return idx
    _LOG.warning("Configured microphone %r is unavailable; falling back to system default.", target)
    return None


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
        self._frame_starts: list[int] = []
        self._rms_chunks: deque[tuple[int, float]] = deque(maxlen=64)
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
        sum_sq = float(np.dot(chunk, chunk))
        rms = float(np.sqrt(sum_sq / float(chunk.size)))
        with self._lock:
            self._frame_starts.append(self._total_samples)
            self._frames.append(chunk)
            n_samples = int(chunk.shape[0])
            self._rms_chunks.append((n_samples, sum_sq))
            self._total_samples += n_samples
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

    def _audio_worker(self) -> None:
        q = self._raw_queue
        denoiser = self._denoiser
        if q is None:
            return
        while True:
            item = q.get()
            if item is None:
                break
            chunk = denoiser.process_chunk(item) if denoiser is not None else item
            self._append_and_emit(chunk)

    def start(self, device: int | str | None = None) -> None:
        raw_dev = device if device is not None else self._device
        target_dev = resolve_input_device(raw_dev)

        with self._lock:
            self._frames.clear()
            self._frame_starts.clear()
            self._rms_chunks.clear()
            self._total_samples = 0
            self._latest_rms = 0.0

        self._start_ts = time.monotonic()
        self._running = True

        self._raw_queue = queue.Queue()
        self._worker_thread = threading.Thread(
            target=self._audio_worker, name="PTaterAudioWorker", daemon=True
        )
        self._worker_thread.start()

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            del frames, time_info, status
            if not self._running:
                return
            mono = np.array(indata[:, 0], dtype=np.float32, copy=True)
            q = self._raw_queue
            if q is not None:
                q.put_nowait(mono)

        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=BLOCK_SIZE,
                device=target_dev,
                callback=callback,
            )
            self._stream.start()
        except Exception:
            self._running = False
            if self._stream is not None:
                try:
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            if self._raw_queue is not None and self._worker_thread is not None:
                self._raw_queue.put(None)
                self._worker_thread.join(timeout=2.0)
            self._raw_queue = None
            self._worker_thread = None
            raise

    def get_audio_slice(self, start_sample: int, end_sample: int | None = None) -> tuple[np.ndarray, int]:
        """Return contiguous float32 audio from start_sample to end_sample (or latest)."""
        with self._lock:
            total = self._total_samples
            stop = total if end_sample is None else min(int(end_sample), total)
            start = max(0, int(start_sample))
            if start >= stop or not self._frames:
                return np.empty((0,), dtype=np.float32), stop

            first_idx = max(0, bisect_right(self._frame_starts, start) - 1)
            last_idx = max(first_idx, bisect_right(self._frame_starts, stop - 1) - 1)
            chunks = self._frames[first_idx : last_idx + 1]
            first_start = self._frame_starts[first_idx]

        joined = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return joined[start - first_start : stop - first_start].copy(), stop

    def get_recent_rms(self, num_samples: int = 4096) -> float:
        """Compute exact RMS over the trailing num_samples without concatenating buffers."""
        target = max(0, int(num_samples))
        if target == 0:
            return 0.0
        with self._lock:
            if not self._frames:
                return 0.0
            total_sq = 0.0
            used = 0
            needed = target
            n_frames = len(self._frames)
            n_rms = len(self._rms_chunks)
            for idx in range(1, n_frames + 1):
                chunk = self._frames[-idx]
                c_len = int(chunk.shape[0])
                if needed >= c_len:
                    if idx <= n_rms:
                        _, chunk_sq = self._rms_chunks[-idx]
                    else:
                        chunk_sq = float(np.dot(chunk, chunk))
                    total_sq += chunk_sq
                    used += c_len
                    needed -= c_len
                    if needed == 0:
                        break
                else:
                    sub = chunk[-needed:]
                    total_sq += float(np.dot(sub, sub))
                    used += needed
                    break
            return float(np.sqrt(total_sq / float(used))) if used > 0 else 0.0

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

        worker_alive = False
        if self._raw_queue is not None and self._worker_thread is not None:
            worker = self._worker_thread
            self._raw_queue.put(None)
            worker.join(timeout=2.0)
            worker_alive = worker.is_alive()
            self._worker_thread = None
            self._raw_queue = None
            if self._denoiser is not None and not worker_alive:
                tail = self._denoiser.flush()
                if tail.size:
                    with self._lock:
                        self._frame_starts.append(self._total_samples)
                        self._frames.append(tail)
                        self._total_samples += int(tail.shape[0])

        with self._lock:
            if not self._frames:
                return np.empty((0,), dtype=np.float32)
            return np.concatenate(self._frames)
