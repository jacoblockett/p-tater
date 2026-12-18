"""Register bundled CUDA shared libraries on Windows and Linux before importing CTranslate2."""

from __future__ import annotations

import ctypes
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
    candidates.append(
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    )

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _configure_linux_cuda_libs() -> list[Path]:
    loaded: list[Path] = []
    seen: set[Path] = set()
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0x100)
    patterns = (
        "libcudart.so*",
        "libcublasLt.so*",
        "libcublas.so*",
        "libcudnn*.so*",
    )

    lib_dirs: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        for frozen_root in (meipass, str(Path(sys.executable).parent)):
            if frozen_root:
                fp = Path(frozen_root)
                if fp.is_dir():
                    lib_dirs.append(fp)

    for sp in _candidate_site_packages():
        nvidia_dir = sp / "nvidia"
        if nvidia_dir.is_dir():
            for lib_dir in sorted(nvidia_dir.glob("*/lib")):
                if lib_dir.is_dir():
                    lib_dirs.append(lib_dir)
        torch_lib = sp / "torch" / "lib"
        if torch_lib.is_dir():
            lib_dirs.append(torch_lib)

    for lib_dir in lib_dirs:
        for pattern in patterns:
            for so_path in sorted(lib_dir.glob(pattern)):
                resolved = so_path.resolve()
                if not so_path.is_file() or resolved in seen:
                    continue
                try:
                    _DLL_HANDLES.append(ctypes.CDLL(str(so_path), mode=rtld_global))
                    seen.add(resolved)
                    loaded.append(so_path)
                except OSError:
                    continue
    return loaded


def configure_cuda_dlls() -> list[Path]:
    """Register torch/lib and nvidia/* shared library directories for CUDA."""
    global _CONFIGURED
    if _CONFIGURED:
        return []
    if sys.platform.startswith("linux"):
        loaded = _configure_linux_cuda_libs()
        _CONFIGURED = True
        return loaded
    if os.name != "nt":
        return []

    added: list[Path] = []
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    existing_path = {p.lower() for p in path_parts if p}

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        for frozen_root in (meipass, str(Path(sys.executable).parent)):
            if frozen_root:
                fp = Path(frozen_root)
                if fp.is_dir():
                    added.append(fp)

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
