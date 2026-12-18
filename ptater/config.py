"""Persistent application configuration for P-Tater."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from ptater.denoiser import normalize_suppression_level
from ptater.hotkey import normalize_hotkey_mode


def get_app_data_dir() -> Path:
    """Return %APPDATA%\\P-Tater on Windows or XDG config dir on Linux."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home()
        data_dir = base / "P-Tater"
    else:
        xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
        data_dir = base / "p-tater"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_runtime_dir() -> Path:
    """Return writable per-user runtime directory for locks and transient files."""
    if sys.platform == "win32":
        return get_app_data_dir()
    xdg_rt = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_rt:
        rt_path = Path(xdg_rt)
        if rt_path.is_dir() and os.access(rt_path, os.W_OK):
            return rt_path
    return Path("/tmp")


def get_default_config_path() -> Path:
    return get_app_data_dir() / "config.json"


def normalize_asr_engine(value: object) -> str:
    raw = str(value or "parakeet").strip().lower()
    return "whisper" if raw == "whisper" else "parakeet"


@dataclass
class AppConfig:
    hotkey_mode: str = "double_tap"
    hotkey_key: str = "rctrl"
    double_tap_ms: int = 380
    cleanup_enabled: bool = True
    gpu_context_cleanup: bool = True
    hide_live_transcription: bool = False
    asr_engine: str = "parakeet"
    parakeet_model: str = "nemo-parakeet-tdt-0.6b-v2"
    whisper_model: str = "large-v3-turbo"
    input_device: int | str | None = None
    noise_suppression: str = "medium"
    pause_threshold_s: float = 0.85
    long_pause_threshold_s: float = 1.8
    idle_unload_minutes: int = 5
    preload_whisper: bool = False
    start_with_windows: bool = False
    auto_update: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp_int(val: Any, minimum: int, maximum: int, default: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        num = int(val)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, num))


def _clamp_float(val: Any, minimum: float, maximum: float, default: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(minimum, min(maximum, num))


def load_config(path: Path | None = None) -> AppConfig:
    """Load AppConfig from JSON, returning defaults if missing or corrupt."""
    target = path or get_default_config_path()
    if not target.is_file():
        return AppConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return AppConfig()
    if not isinstance(raw, dict):
        return AppConfig()

    valid_keys = {f.name for f in fields(AppConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    if "hotkey_mode" in filtered:
        filtered["hotkey_mode"] = normalize_hotkey_mode(filtered["hotkey_mode"])
    if "asr_engine" in filtered:
        filtered["asr_engine"] = normalize_asr_engine(filtered["asr_engine"])
    if "noise_suppression" in filtered:
        filtered["noise_suppression"] = normalize_suppression_level(filtered["noise_suppression"])
    filtered["double_tap_ms"] = _clamp_int(filtered.get("double_tap_ms"), 150, 1200, 380)
    pause_s = _clamp_float(filtered.get("pause_threshold_s"), 0.2, 4.0, 0.85)
    filtered["pause_threshold_s"] = pause_s
    long_min = max(0.5, pause_s + 0.1)
    filtered["long_pause_threshold_s"] = _clamp_float(
        filtered.get("long_pause_threshold_s"), long_min, 10.0, max(1.8, pause_s + 0.2)
    )
    filtered["idle_unload_minutes"] = _clamp_int(filtered.get("idle_unload_minutes"), 0, 240, 5)
    filtered["cleanup_enabled"] = bool(filtered.get("cleanup_enabled", True))
    filtered["gpu_context_cleanup"] = bool(filtered.get("gpu_context_cleanup", True))
    filtered["hide_live_transcription"] = bool(filtered.get("hide_live_transcription", False))
    filtered["preload_whisper"] = bool(filtered.get("preload_whisper", False))
    filtered["start_with_windows"] = bool(filtered.get("start_with_windows", False))
    filtered["auto_update"] = bool(filtered.get("auto_update", True))
    return AppConfig(**filtered)


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    """Persist AppConfig atomically as formatted JSON."""
    target = path or get_default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), indent=2)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=".tmp_config_",
            suffix=".json",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target
