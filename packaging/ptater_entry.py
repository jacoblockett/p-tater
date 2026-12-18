"""Frozen executable entry point for P-Tater with self-healing override promotion and rollback."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

_BASE_RUNTIME_VERSION = "1.0.0"


def _get_app_data_dir() -> Path | None:
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        return (Path(appdata) / "P-Tater") if appdata else None
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    return base / "p-tater"


def _read_json(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, data: dict[str, object]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def _handle_staged_override_and_rollback(data_dir: Path | None = None) -> None:
    """Promote staged thin updates and automatically roll back crashing overrides."""
    app_data = data_dir if data_dir is not None else _get_app_data_dir()
    if app_data is None:
        return

    updates_dir = app_data / "updates"
    override_dir = app_data / "app_override"
    prev_dir = app_data / "app_override_prev"
    staged_dir = updates_dir / "staged_override"
    staged_meta_path = updates_dir / "staged.json"
    boot_state_path = updates_dir / "boot_state.json"

    boot_state = _read_json(boot_state_path) if boot_state_path.is_file() else {}
    status = str(boot_state.get("status") or "")
    attempts = int(boot_state.get("attempts") or 0) if str(boot_state.get("attempts") or "").isdigit() else 0

    if status == "pending" and attempts >= 2:
        failed_version = str(boot_state.get("version") or "")
        if override_dir.exists():
            shutil.rmtree(override_dir, ignore_errors=True)
        if prev_dir.is_dir():
            try:
                os.replace(prev_dir, override_dir)
            except OSError:
                pass
        _write_json_atomic(
            boot_state_path,
            {"status": "rolled_back", "rolled_back_version": failed_version},
        )
        return

    if staged_meta_path.is_file() and (staged_dir / "ptater" / "__init__.py").is_file():
        staged_meta = _read_json(staged_meta_path)
        if staged_meta.get("kind") == "thin":
            staged_ver = str(staged_meta.get("version") or "")
            try:
                if prev_dir.exists():
                    shutil.rmtree(prev_dir, ignore_errors=True)
                if override_dir.is_dir():
                    os.replace(override_dir, prev_dir)
                os.replace(staged_dir, override_dir)
                staged_meta_path.unlink(missing_ok=True)
                _write_json_atomic(
                    boot_state_path,
                    {"status": "pending", "version": staged_ver, "attempts": 1},
                )
            except OSError:
                pass
            return

    if status == "pending":
        boot_state["attempts"] = attempts + 1
        _write_json_atomic(boot_state_path, boot_state)


def _record_base_runtime_version() -> None:
    os.environ.setdefault("PTATER_BASE_RUNTIME_VERSION", _BASE_RUNTIME_VERSION)


def _prepend_override_paths() -> None:
    """Allow lightweight Python source overrides without rebuilding the frozen runtime."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "app")
    app_data = _get_app_data_dir()
    if app_data is not None:
        candidates.append(app_data / "app_override")
    for cand in reversed(candidates):
        if (cand / "ptater" / "__init__.py").is_file():
            text = str(cand)
            if text not in sys.path:
                sys.path.insert(0, text)


_record_base_runtime_version()
_handle_staged_override_and_rollback()
_prepend_override_paths()

from ptater.__main__ import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
