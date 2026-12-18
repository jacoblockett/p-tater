"""NVML VRAM telemetry and automatic fullscreen game / VRAM pressure unloading."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from typing import Callable

from ptater.win32_api import is_fullscreen_d3d_active

_LOG = logging.getLogger("ptater")

_NVML_LOCK = threading.Lock()
_NVML_LIB: ctypes.CDLL | None = None
_NVML_INITIALIZED = False


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def _load_nvml() -> ctypes.CDLL | None:
    global _NVML_LIB, _NVML_INITIALIZED
    lib_name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
    if _NVML_LIB is None:
        try:
            lib = ctypes.CDLL(lib_name)
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            _NVML_LIB = lib
        except Exception:
            return None
    if not _NVML_INITIALIZED:
        try:
            rc = _NVML_LIB.nvmlInit_v2()
            if rc != 0:
                return None
            _NVML_INITIALIZED = True
        except Exception:
            return None
    return _NVML_LIB


def _gpu_index_from_env() -> int:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        first = raw.split(",", 1)[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def query_nvidia_vram_mb() -> tuple[float, float, float] | None:
    """Return (total_mb, used_mb, free_mb) for the active NVIDIA GPU via NVML, or None if unavailable."""
    global _NVML_INITIALIZED
    gpu_idx = _gpu_index_from_env()
    with _NVML_LOCK:
        lib = _load_nvml()
        if lib is None:
            return None
        handle = ctypes.c_void_p()
        rc = lib.nvmlDeviceGetHandleByIndex_v2(gpu_idx, ctypes.byref(handle))
        if rc == 1:  # NVML_ERROR_UNINITIALIZED
            _NVML_INITIALIZED = False
            if lib.nvmlInit_v2() == 0:
                _NVML_INITIALIZED = True
                rc = lib.nvmlDeviceGetHandleByIndex_v2(gpu_idx, ctypes.byref(handle))
        if rc != 0 or not handle.value:
            return None
        mem = _NvmlMemory()
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
            return None
        mib = 1048576.0
        return (mem.total / mib, mem.used / mib, mem.free / mib)


def has_sufficient_gpu_vram(min_total_mb: float = 15500.0) -> bool:
    """Return True if primary NVIDIA GPU has at least min_total_mb of total VRAM."""
    info = query_nvidia_vram_mb()
    return bool(info is not None and info[0] >= float(min_total_mb))


def is_fullscreen_gpu_app_active() -> bool:
    """Return True on Windows when an exclusive fullscreen D3D/GPU app is running."""
    return is_fullscreen_d3d_active()


class VramPressureMonitor:
    """Polls NVML VRAM and fullscreen state while idle to release GPU memory under pressure."""

    def __init__(
        self,
        is_loaded_fn: Callable[[], bool],
        is_idle_fn: Callable[[], bool],
        on_pressure_unload: Callable[[str], None],
        *,
        vram_query_fn: Callable[[], tuple[float, float, float] | None] = query_nvidia_vram_mb,
        fullscreen_check_fn: Callable[[], bool] = is_fullscreen_gpu_app_active,
        poll_interval_s: float = 1.5,
        min_free_mb: float = 4096.0,
        external_spike_mb: float = 2048.0,
    ) -> None:
        self._is_loaded_fn = is_loaded_fn
        self._is_idle_fn = is_idle_fn
        self._on_pressure_unload = on_pressure_unload
        self._vram_query_fn = vram_query_fn
        self._fullscreen_check_fn = fullscreen_check_fn
        self._poll_interval_s = max(0.2, float(poll_interval_s))
        self._min_free_mb = float(min_free_mb)
        self._external_spike_mb = float(external_spike_mb)

        self._state_lock = threading.Lock()
        self._baseline_used_mb: float | None = None
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    def mark_models_loaded(self) -> None:
        """Record post-load VRAM usage baseline so external allocations can be detected cleanly."""
        info = None
        try:
            info = self._vram_query_fn()
        except Exception:
            info = None
        with self._state_lock:
            self._baseline_used_mb = info[1] if info is not None else None
        self._wake_event.set()

    def mark_models_unloaded(self) -> None:
        """Reset recorded post-load VRAM baseline."""
        with self._state_lock:
            self._baseline_used_mb = None

    def check_once(self) -> str | None:
        """Evaluate GPU pressure once; trigger unload callback and return reason if triggered."""
        try:
            if not self._is_loaded_fn() or not self._is_idle_fn():
                return None
        except Exception:
            return None

        try:
            if self._fullscreen_check_fn():
                self._notify_pressure("fullscreen_gpu_app")
                return "fullscreen_gpu_app"
        except Exception:
            pass

        try:
            info = self._vram_query_fn()
        except Exception:
            info = None
        if info is None:
            return None

        _total_mb, used_mb, free_mb = info
        if free_mb < self._min_free_mb:
            self._notify_pressure("low_free_vram")
            return "low_free_vram"

        trigger_spike = False
        with self._state_lock:
            if self._baseline_used_mb is None:
                self._baseline_used_mb = used_mb
            elif (used_mb - self._baseline_used_mb) > self._external_spike_mb:
                trigger_spike = True

        if trigger_spike:
            self._notify_pressure("external_vram_spike")
            return "external_vram_spike"

        return None

    def _notify_pressure(self, reason: str) -> None:
        _LOG.info("VRAM pressure trigger (%s); requesting GPU model unload", reason)
        self.mark_models_unloaded()
        try:
            self._on_pressure_unload(reason)
        except Exception:
            _LOG.exception("Error inside on_pressure_unload callback")

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.set()
            self._thread = threading.Thread(
                target=self._run_loop, name="PTaterVramGuard", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._state_lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            loaded = False
            try:
                loaded = bool(self._is_loaded_fn())
            except Exception:
                loaded = False
            if not loaded:
                self._wake_event.wait()
                continue
            if self._stop_event.wait(self._poll_interval_s):
                break
            self.check_once()
