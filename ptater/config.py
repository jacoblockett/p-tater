"""Persistent application configuration for P-Tater."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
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


def normalize_custom_vocabulary(value: object) -> list[str]:
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in items:
        term = raw.strip()
        if term and term.lower() not in seen:
            seen.add(term.lower())
            cleaned.append(term)
    return cleaned


@dataclass
class AppConfig:
    hotkey_mode: str = "double_tap"
    hotkey_key: str = "rctrl"
    double_tap_ms: int = 380
    cleanup_enabled: bool = True
    asr_engine: str = "parakeet"
    parakeet_model: str = "nemo-parakeet-tdt-0.6b-v2"
    whisper_model: str = "large-v3-turbo"
    context_lookback_enabled: bool = False
    custom_vocabulary: list[str] = field(default_factory=list)
    input_device: int | str | None = None
    noise_suppression: str = "medium"
    pause_threshold_s: float = 0.85
    long_pause_threshold_s: float = 1.8
    idle_unload_minutes: int = 0
    preload_whisper: bool = True
    overlay_pos: list[int] | None = None
    start_with_windows: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    if "custom_vocabulary" in filtered:
        filtered["custom_vocabulary"] = normalize_custom_vocabulary(filtered["custom_vocabulary"])
    if "noise_suppression" in filtered:
        filtered["noise_suppression"] = normalize_suppression_level(filtered["noise_suppression"])
    filtered["context_lookback_enabled"] = bool(filtered.get("context_lookback_enabled", False))
    return AppConfig(**filtered)


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    """Persist AppConfig as formatted JSON."""
    target = path or get_default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    return target
