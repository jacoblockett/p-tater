"""NVML/DXGI/DRM VRAM telemetry, tiered cleanup backend selection, and pressure unloading."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Callable

from ptater.win32_api import is_fullscreen_d3d_active

_LOG = logging.getLogger("ptater")

_NVML_LOCK = threading.Lock()
_NVML_LIB: ctypes.CDLL | None = None
_NVML_INITIALIZED = False

_VENDOR_MAP: dict[int, str] = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
}


@dataclass(frozen=True)
class GpuCleanupTier:
    """Selected local cleanup backend and quantized model tier for the active hardware."""

    backend: str
    vendor: str
    device_name: str
    total_vram_mb: float
    tier: str
    repo_id: str | None
    filename: str | None
    label: str
    ctx_size: int


def select_cleanup_tier(
    total_vram_mb: float,
    backend: str,
    vendor: str = "",
    device_name: str = "",
) -> GpuCleanupTier:
    """Map GPU VRAM capacity and backend into an appropriate Qwen2.5-Instruct cleanup tier or CPU fallback."""
    norm_backend = str(backend or "cpu").strip().lower()
    norm_vendor = str(vendor or ("cpu" if norm_backend == "cpu" else "other")).strip().lower()
    vram = max(0.0, float(total_vram_mb))
    dev_name = str(device_name or "").strip() or (
        "NVIDIA GPU" if norm_vendor == "nvidia" else f"{norm_vendor.upper()} GPU" if norm_vendor != "cpu" else "CPU"
    )
    be_label = "CUDA" if norm_backend == "cuda" else "Vulkan" if norm_backend == "vulkan" else "CPU"

    if norm_backend in ("cuda", "vulkan"):
        if vram >= 14500.0:
            return GpuCleanupTier(
                backend=norm_backend,
                vendor=norm_vendor,
                device_name=dev_name,
                total_vram_mb=vram,
                tier="high",
                repo_id="bartowski/Qwen2.5-14B-Instruct-GGUF",
                filename="Qwen2.5-14B-Instruct-Q4_K_M.gguf",
                label=f"Qwen2.5-14B ({be_label})",
                ctx_size=8192,
            )
        if vram >= 7500.0:
            return GpuCleanupTier(
                backend=norm_backend,
                vendor=norm_vendor,
                device_name=dev_name,
                total_vram_mb=vram,
                tier="mid",
                repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
                filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                label=f"Qwen2.5-7B ({be_label})",
                ctx_size=6144,
            )
        if vram >= 4500.0:
            return GpuCleanupTier(
                backend=norm_backend,
                vendor=norm_vendor,
                device_name=dev_name,
                total_vram_mb=vram,
                tier="entry",
                repo_id="bartowski/Qwen2.5-3B-Instruct-GGUF",
                filename="Qwen2.5-3B-Instruct-Q4_K_M.gguf",
                label=f"Qwen2.5-3B ({be_label})",
                ctx_size=4096,
            )

    return GpuCleanupTier(
        backend="cpu",
        vendor="cpu",
        device_name=dev_name if norm_backend == "cpu" else "CPU",
        total_vram_mb=0.0,
        tier="cpu",
        repo_id=None,
        filename=None,
        label="CPU (spaCy)",
        ctx_size=0,
    )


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


def _make_guid(guid_str: str) -> ctypes.Structure:
    import uuid

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    u = uuid.UUID(guid_str)
    g = _GUID()
    g.Data1 = u.time_low
    g.Data2 = u.time_mid
    g.Data3 = u.time_hi_version
    for i, b in enumerate(u.bytes[8:]):
        g.Data4[i] = b
    return g


def query_dxgi_gpu_vram_mb() -> tuple[float, str, str] | None:
    """Return (total_vram_mb, vendor, device_name) for the largest hardware GPU on Windows via DXGI."""
    if sys.platform != "win32":
        return None
    try:
        dxgi = ctypes.WinDLL("dxgi.dll")
        iid = _make_guid("770aae78-f26f-4dba-a829-253c83d1b387")
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class _DXGIAdapterDesc1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", ctypes.c_uint32),
            ]

        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return None

        release_proto = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)
        enum_proto = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
        )
        get_desc1_proto = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGIAdapterDesc1)
        )

        f_vtable = ctypes.cast(
            ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p)).contents,
            ctypes.POINTER(ctypes.c_void_p),
        )
        f_release = release_proto(f_vtable[2])
        f_enum_adapters1 = enum_proto(f_vtable[12])

        best: tuple[float, str, str] | None = None
        try:
            idx = 0
            while idx < 16:
                adapter = ctypes.c_void_p()
                ahr = f_enum_adapters1(factory, idx, ctypes.byref(adapter))
                idx += 1
                if ahr != 0 or not adapter.value:
                    break
                a_vtable = ctypes.cast(
                    ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p)).contents,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                a_release = release_proto(a_vtable[2])
                a_get_desc1 = get_desc1_proto(a_vtable[10])
                try:
                    desc = _DXGIAdapterDesc1()
                    if a_get_desc1(adapter, ctypes.byref(desc)) != 0:
                        continue
                    if desc.Flags & 2:  # DXGI_ADAPTER_FLAG_SOFTWARE
                        continue
                    vram_mb = float(desc.DedicatedVideoMemory) / 1048576.0
                    vendor = _VENDOR_MAP.get(int(desc.VendorId), "other")
                    name = str(desc.Description or "").strip()
                    if best is None or vram_mb > best[0]:
                        best = (vram_mb, vendor, name)
                finally:
                    a_release(adapter)
        finally:
            f_release(factory)
        return best
    except Exception:
        return None


def query_linux_drm_vram_mb() -> tuple[float, str, str] | None:
    """Return (total_vram_mb, vendor, device_name) for the largest DRM GPU on Linux."""
    if not sys.platform.startswith("linux"):
        return None
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return None
    best: tuple[float, str, str] | None = None
    try:
        for card_dir in sorted(drm_root.glob("card[0-9]*")):
            dev_dir = card_dir / "device"
            vram_file = dev_dir / "mem_info_vram_total"
            vendor_file = dev_dir / "vendor"
            if not vram_file.is_file():
                continue
            try:
                vram_bytes = int(vram_file.read_text(encoding="utf-8").strip())
                vram_mb = vram_bytes / 1048576.0
            except (OSError, ValueError):
                continue
            vendor = "other"
            try:
                raw_vendor = vendor_file.read_text(encoding="utf-8").strip().lower()
                vendor_id = int(raw_vendor, 16)
                vendor = _VENDOR_MAP.get(vendor_id, "other")
            except (OSError, ValueError):
                pass
            name = f"{vendor.upper()} GPU" if vendor != "other" else "Vulkan GPU"
            if best is None or vram_mb > best[0]:
                best = (vram_mb, vendor, name)
    except Exception:
        return None
    return best


def detect_gpu_cleanup_tier() -> GpuCleanupTier:
    """Detect the best local cleanup backend (CUDA, Vulkan, or CPU) and model tier."""
    nv_info = query_nvidia_vram_mb()
    if nv_info is not None and nv_info[0] >= 4500.0:
        return select_cleanup_tier(nv_info[0], "cuda", "nvidia", "NVIDIA GPU")

    if sys.platform == "win32":
        dxgi_info = query_dxgi_gpu_vram_mb()
        if dxgi_info is not None and dxgi_info[0] >= 4500.0:
            vram_mb, vendor, name = dxgi_info
            backend = "cuda" if vendor == "nvidia" else "vulkan"
            return select_cleanup_tier(vram_mb, backend, vendor, name)
    elif sys.platform.startswith("linux"):
        drm_info = query_linux_drm_vram_mb()
        if drm_info is not None and drm_info[0] >= 4500.0:
            vram_mb, vendor, name = drm_info
            return select_cleanup_tier(vram_mb, "vulkan", vendor, name)

    return select_cleanup_tier(0.0, "cpu", "cpu", "CPU")


def has_sufficient_gpu_vram(min_total_mb: float = 4500.0) -> bool:
    """Return True if a local NVIDIA (CUDA) or supported GPU meets min_total_mb VRAM."""
    info = query_nvidia_vram_mb()
    if info is not None and info[0] >= float(min_total_mb):
        return True
    if sys.platform == "win32":
        dxgi_info = query_dxgi_gpu_vram_mb()
        if dxgi_info is not None and dxgi_info[0] >= float(min_total_mb):
            return True
    elif sys.platform.startswith("linux"):
        drm_info = query_linux_drm_vram_mb()
        if drm_info is not None and drm_info[0] >= float(min_total_mb):
            return True
    return False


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
