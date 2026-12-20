"""Lightweight pure-NumPy acoustic pitch-contour prosody cues for pause boundaries."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _estimate_frame_f0_yin(
    frame: np.ndarray,
    sample_rate: int,
    lag_min: int,
    lag_max: int,
    threshold: float = 0.25,
) -> float | None:
    """Estimate frame fundamental frequency via FFT-accelerated YIN CMNDF."""
    n = int(frame.size)
    if n <= lag_max + 2:
        return None

    x = frame - float(np.mean(frame))
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=fft_len)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_len)[: lag_max + 1]

    sq = x * x
    prefix = np.empty(n + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(sq, out=prefix[1:])
    total_energy = prefix[n]

    taus = np.arange(1, lag_max + 1)
    # Sum of squares for [0 .. n - tau) and [tau .. n)
    energy_left = prefix[n - taus]
    energy_right = total_energy - prefix[taus]
    diff = np.maximum(0.0, energy_left + energy_right - 2.0 * acf[1 : lag_max + 1])

    cmndf = np.ones(lag_max + 1, dtype=np.float64)
    running = np.cumsum(diff)
    nonzero = running > 1e-12
    cmndf[1:][nonzero] = diff[nonzero] * taus[nonzero] / running[nonzero]

    search = cmndf[lag_min : lag_max + 1]
    if search.size == 0:
        return None

    # Prefer the first local minimum below threshold to avoid octave doubling.
    below = np.flatnonzero(search < threshold)
    best_lag: int | None = None
    if below.size > 0:
        idx = int(below[0])
        while idx + 1 < search.size and search[idx + 1] < search[idx]:
            idx += 1
        best_lag = lag_min + idx
    else:
        return None

    # Parabolic interpolation around best_lag for sub-sample precision.
    lag_f = float(best_lag)
    if 1 < best_lag < lag_max:
        y0 = cmndf[best_lag - 1]
        y1 = cmndf[best_lag]
        y2 = cmndf[best_lag + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            shift = (y0 - y2) / denom
            if -1.0 <= shift <= 1.0:
                lag_f += shift

    if lag_f <= 0.0:
        return None
    return float(sample_rate) / lag_f


def estimate_pause_pitch_contour(audio_slice: np.ndarray, sample_rate: int = 16000) -> str:
    """Classify the pitch contour immediately preceding a pause as falling, rising, flat, or neutral."""
    if audio_slice is None:
        return "neutral"
    mono = np.asarray(audio_slice, dtype=np.float32).reshape(-1)
    sr = int(sample_rate)
    if sr <= 0 or mono.size == 0:
        return "neutral"

    frame_len = max(160, int(round(sr * 0.040)))
    hop_len = max(80, int(round(sr * 0.015)))
    if mono.size < frame_len:
        return "neutral"

    lag_min = max(2, int(round(sr / 355.0)))
    lag_max = min(frame_len // 2, int(round(sr / 75.0)))
    if lag_max <= lag_min + 2:
        return "neutral"

    win = np.hanning(frame_len).astype(np.float64)
    starts = range(0, mono.size - frame_len + 1, hop_len)
    frames: list[np.ndarray] = []
    rms_vals: list[float] = []
    for s in starts:
        seg = mono[s : s + frame_len].astype(np.float64)
        rms = float(np.sqrt(np.mean(seg * seg)))
        frames.append(seg)
        rms_vals.append(rms)

    if not rms_vals:
        return "neutral"

    peak_rms = max(rms_vals)
    min_rms = max(0.008, 0.25 * peak_rms)
    if peak_rms < 0.008:
        return "neutral"

    f0_vals: list[float] = []
    for seg, rms in zip(frames, rms_vals):
        if rms < min_rms:
            continue
        if not np.all(np.isfinite(seg)):
            continue
        f0 = _estimate_frame_f0_yin(seg * win, sr, lag_min, lag_max, threshold=0.25)
        if f0 is not None and 70.0 <= f0 <= 360.0:
            f0_vals.append(f0)

    if len(f0_vals) < 4:
        return "neutral"

    semitones = 12.0 * np.log2(np.asarray(f0_vals, dtype=np.float64) / 100.0)
    n_voiced = int(semitones.size)
    if n_voiced < 6:
        split = n_voiced // 2
        early = semitones[:split]
        late = semitones[split:]
    else:
        tail_n = max(2, n_voiced // 3)
        early = semitones[:-tail_n]
        late = semitones[-tail_n:]

    if early.size == 0 or late.size == 0:
        return "neutral"

    delta_st = float(np.median(late) - np.median(early))
    if delta_st <= -1.5:
        return "falling"
    if delta_st >= 1.5:
        return "rising"
    return "flat"


def make_array_slice_fn(
    full_audio: np.ndarray | None,
    sample_rate: int = 16000,
) -> Callable[[float, float], np.ndarray] | None:
    """Create a safe time-based slicer backed by an in-memory mono float32 audio array."""
    if full_audio is None:
        return None
    mono = np.asarray(full_audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return None
    sr = float(sample_rate)

    def _slice(start_s: float, end_s: float) -> np.ndarray:
        s_idx = max(0, min(mono.size, int(round(max(0.0, float(start_s)) * sr))))
        e_idx = max(s_idx, min(mono.size, int(round(max(0.0, float(end_s)) * sr))))
        return mono[s_idx:e_idx]

    return _slice


def make_recorder_slice_fn(
    recorder: Any,
    sample_rate: int = 16000,
) -> Callable[[float, float], np.ndarray] | None:
    """Create a safe time-based slicer backed by an active AudioRecorder."""
    if recorder is None or not callable(getattr(recorder, "get_audio_slice", None)):
        return None
    sr = float(sample_rate)

    def _slice(start_s: float, end_s: float) -> np.ndarray:
        s_idx = max(0, int(round(max(0.0, float(start_s)) * sr)))
        e_idx = max(s_idx, int(round(max(0.0, float(end_s)) * sr)))
        if e_idx <= s_idx:
            return np.empty((0,), dtype=np.float32)
        audio_arr, _ = recorder.get_audio_slice(s_idx, e_idx)
        return np.asarray(audio_arr, dtype=np.float32).reshape(-1)

    return _slice
