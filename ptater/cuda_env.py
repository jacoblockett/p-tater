"""Register bundled CUDA DLL directories on Windows before importing CTranslate2."""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

_CONFIGURED = False
_DLL_HANDLES: list[object] = []


def _candidate_site_packages() -> list[Path]:
    candidates: list[Path] = []
    for entry in site.getsitepackages():
        candidates.append(Path(entry))
    if not os.environ.get("PYTHONNOUSERSITE"):
        user_site = site.getusersitepackages()
        if user_site:
            candidates.append(Path(user_site))
    candidates.append(Path(sys.prefix) / "Lib" / "site-packages")

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            unique.append(resolved)
    return unique


def configure_cuda_dlls() -> list[Path]:
    """Register torch/lib and nvidia/*/bin DLL directories for Windows CUDA."""
    global _CONFIGURED
    if _CONFIGURED or os.name != "nt":
        return []

    added: list[Path] = []
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    existing_path = {p.lower() for p in path_parts if p}

    for sp in _candidate_site_packages():
        torch_lib = sp / "torch" / "lib"
        if torch_lib.is_dir():
            added.append(torch_lib)

        nvidia_dir = sp / "nvidia"
        if nvidia_dir.is_dir():
            for bin_dir in sorted(nvidia_dir.glob("*/bin")):
                if bin_dir.is_dir():
                    added.append(bin_dir)

    for dll_dir in added:
        dll_str = str(dll_dir)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(dll_str))
            except OSError:
                pass
        if dll_str.lower() not in existing_path:
            path_parts.insert(0, dll_str)
            existing_path.add(dll_str.lower())

    if added:
        os.environ["PATH"] = os.pathsep.join(path_parts)

    _CONFIGURED = True
    return added
