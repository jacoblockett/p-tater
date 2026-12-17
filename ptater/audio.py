"""Unbounded local microphone audio capture for P-Tater."""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 512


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
    ) -> None:
        self._device = device
        self._on_level = on_level
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._total_samples = 0
        self._stream: sd.InputStream | None = None
        self._start_ts = 0.0
        self._running = False
        self._latest_rms = 0.0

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

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if not self._running:
                return
            mono = np.array(indata[:, 0], dtype=np.float32, copy=True)
            rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
            level = min(1.0, rms * 14.0)
            with self._lock:
                self._frames.append(mono)
                self._total_samples += int(mono.shape[0])
                self._latest_rms = rms
            if self._on_level is not None:
                try:
                    self._on_level(level, self.elapsed_seconds)
                except Exception:
                    pass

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

        with self._lock:
            if not self._frames:
                return np.empty((0,), dtype=np.float32)
            return np.concatenate(self._frames)
