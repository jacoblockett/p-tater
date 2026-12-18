"""Register and optionally provision CUDA shared libraries before importing CTranslate2."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import ctypes
import fnmatch
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import site
import sys
import tempfile
import urllib.request
import zipfile

_LOG = logging.getLogger("ptater")

_CONFIGURED = False
_DLL_HANDLES: list[object] = []
_ADDED_DLL_DIRS: set[str] = set()
_LOADED_LINUX_SOS: set[Path] = set()
_CUBLAS_OK: bool | None = None
_CUDNN_OK: bool | None = None

WIN_CUBLAS_FILES = ("cublas64_12.dll", "cublasLt64_12.dll")
WIN_CUDNN_REQUIRED_FILES = (
    "cudnn64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_adv64_9.dll",
)
WIN_CUDNN_FILES = (
    *WIN_CUDNN_REQUIRED_FILES,
    "cudnn_heuristic64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_engines_tensor_ir64_9.dll",
)
WIN_CUDNN_WHEEL_PATTERNS = ("cudnn*64_9.dll",)
LINUX_CUBLAS_FILES = ("libcublas.so.12", "libcublasLt.so.12")
LINUX_CUDNN_REQUIRED_FILES = (
    "libcudnn.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
)
LINUX_CUDNN_FILES = (
    *LINUX_CUDNN_REQUIRED_FILES,
    "libcudnn_heuristic.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_engines_tensor_ir.so.9",
)
LINUX_CUDNN_WHEEL_PATTERNS = ("libcudnn*.so.9",)


def get_managed_cuda_dir() -> Path:
    """Return persistent per-user directory for on-demand CUDA runtime libraries."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home()
        return base / "P-Tater" / "cuda"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    return base / "p-tater" / "cuda"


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
    managed = get_managed_cuda_dir()
    if managed.is_dir():
        lib_dirs.append(managed)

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
                if not so_path.is_file() or resolved in seen or resolved in _LOADED_LINUX_SOS:
                    continue
                try:
                    _DLL_HANDLES.append(ctypes.CDLL(str(so_path), mode=rtld_global))
                    _LOADED_LINUX_SOS.add(resolved)
                    seen.add(resolved)
                    loaded.append(so_path)
                except OSError:
                    continue
    return loaded


@contextmanager
def _win_suppress_error_mode():
    """Suppress Windows critical error dialogs while probing DLLs on this thread."""
    if sys.platform != "win32":
        yield
        return
    kernel32 = None
    old_mode = ctypes.c_uint(0)
    changed = False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        sem_failcriticalerrors = 0x0001
        sem_noopenfileerrorbox = 0x8000
        changed = bool(
            kernel32.SetThreadErrorMode(sem_failcriticalerrors | sem_noopenfileerrorbox, ctypes.byref(old_mode))
        )
    except Exception:
        changed = False
    try:
        yield
    finally:
        if changed and kernel32 is not None:
            try:
                kernel32.SetThreadErrorMode(old_mode.value, None)
            except Exception:
                pass


def _candidate_win_cuda_dirs() -> list[Path]:
    """Return existing Windows CUDA DLL directories in strict priority order."""
    raw: list[Path] = []
    frozen = getattr(sys, "frozen", False)

    def _add_frozen_dirs() -> None:
        meipass = getattr(sys, "_MEIPASS", None)
        for frozen_root in (meipass, str(Path(sys.executable).parent)):
            if frozen_root:
                raw.append(Path(frozen_root))

    def _add_site_package_dirs() -> None:
        for sp in _candidate_site_packages():
            nvidia_dir = sp / "nvidia"
            if nvidia_dir.is_dir():
                for bin_dir in sorted(nvidia_dir.glob("*/bin")):
                    raw.append(bin_dir)
            raw.append(sp / "torch" / "lib")

    def _add_cuda_path_bin() -> None:
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            raw.append(Path(cuda_path) / "bin")

    if frozen:
        _add_frozen_dirs()
        _add_cuda_path_bin()
        raw.append(get_managed_cuda_dir())
    else:
        _add_site_package_dirs()
        _add_cuda_path_bin()
        raw.append(get_managed_cuda_dir())

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in raw:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if path.is_dir() and resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _has_cublas_pair(directory: Path) -> bool:
    """Return True if a directory contains both matching cuBLAS 12 DLLs."""
    return (directory / "cublas64_12.dll").is_file() and (directory / "cublasLt64_12.dll").is_file()


def _load_win_cublas_pair_from_dir(directory: Path) -> bool:
    """Load cublasLt64_12.dll then cublas64_12.dll from one matched directory."""
    cublas_lt = directory / "cublasLt64_12.dll"
    cublas = directory / "cublas64_12.dll"
    if not cublas_lt.is_file() or not cublas.is_file():
        return False
    with _win_suppress_error_mode():
        try:
            lt_handle = ctypes.WinDLL(str(cublas_lt))
            bl_handle = ctypes.WinDLL(str(cublas))
            _DLL_HANDLES.extend((lt_handle, bl_handle))
            return True
        except OSError:
            return False


def _has_cudnn_files(directory: Path) -> bool:
    """Return True if a directory contains all required Windows cuDNN 9 shared libraries."""
    return all((directory / fname).is_file() for fname in WIN_CUDNN_REQUIRED_FILES)


def _load_win_cudnn_from_dir(directory: Path) -> bool:
    """Preload cuDNN 9 DLLs from one directory while suppressing Windows dialogs."""
    if not _has_cudnn_files(directory):
        return False
    with _win_suppress_error_mode():
        try:
            for fname in WIN_CUDNN_REQUIRED_FILES:
                _DLL_HANDLES.append(ctypes.WinDLL(str(directory / fname)))
        except OSError:
            return False
        loaded_req = set(WIN_CUDNN_REQUIRED_FILES)
        extras = sorted(
            p for p in directory.glob("cudnn*64_9.dll") if p.is_file() and p.name not in loaded_req
        )
        for fp in extras:
            try:
                _DLL_HANDLES.append(ctypes.WinDLL(str(fp)))
            except OSError:
                continue
        return True


def _load_linux_cudnn_set(directory: Path | None) -> bool:
    """Attempt to load all required Linux cuDNN 9 libraries from one directory or system path."""
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0x100)
    if directory is not None:
        if not all((directory / fname).is_file() for fname in LINUX_CUDNN_REQUIRED_FILES):
            return False
        try:
            for fname in LINUX_CUDNN_REQUIRED_FILES:
                _DLL_HANDLES.append(ctypes.CDLL(str(directory / fname), mode=rtld_global))
        except OSError:
            return False
        loaded_req = set(LINUX_CUDNN_REQUIRED_FILES)
        extras = sorted(
            p for p in directory.glob("libcudnn*.so.9") if p.is_file() and p.name not in loaded_req
        )
        for fp in extras:
            try:
                _DLL_HANDLES.append(ctypes.CDLL(str(fp), mode=rtld_global))
            except OSError:
                continue
        return True
    try:
        for fname in LINUX_CUDNN_REQUIRED_FILES:
            _DLL_HANDLES.append(ctypes.CDLL(fname, mode=rtld_global))
        return True
    except OSError:
        return False


def is_cudnn_available() -> bool:
    """Return True if cuDNN 9 and its required sublibraries can be loaded."""
    global _CUDNN_OK
    configure_cuda_dlls()
    if _CUDNN_OK is True:
        return True
    if sys.platform == "win32":
        for candidate_dir in _candidate_win_cuda_dirs():
            if _load_win_cudnn_from_dir(candidate_dir):
                _CUDNN_OK = True
                return True
        with _win_suppress_error_mode():
            try:
                base = ctypes.WinDLL("cudnn64_9.dll")
                adv = ctypes.WinDLL("cudnn_adv64_9.dll")
                _DLL_HANDLES.extend((base, adv))
                _CUDNN_OK = True
                return True
            except OSError:
                return False
    if sys.platform.startswith("linux"):
        candidate_dirs = [get_managed_cuda_dir()]
        for sp in _candidate_site_packages():
            nvidia_dir = sp / "nvidia"
            if nvidia_dir.is_dir():
                candidate_dirs.extend(p for p in nvidia_dir.glob("*/lib") if p.is_dir())
            torch_lib = sp / "torch" / "lib"
            if torch_lib.is_dir():
                candidate_dirs.append(torch_lib)
        for cand_dir in candidate_dirs:
            if _load_linux_cudnn_set(cand_dir):
                _CUDNN_OK = True
                return True
        if _load_linux_cudnn_set(None):
            _CUDNN_OK = True
            return True
        return False
    return False


def configure_cuda_dlls(*, force: bool = False) -> list[Path]:
    """Register managed, frozen, and site-packages CUDA library directories."""
    global _CONFIGURED, _CUBLAS_OK, _CUDNN_OK
    if _CONFIGURED and not force:
        return []
    if not _DLL_HANDLES:
        _ADDED_DLL_DIRS.clear()
        _LOADED_LINUX_SOS.clear()
    if force:
        _CUBLAS_OK = None
        _CUDNN_OK = None
    if sys.platform.startswith("linux"):
        loaded = _configure_linux_cuda_libs()
        _CONFIGURED = True
        return loaded
    if os.name != "nt":
        return []

    candidates = _candidate_win_cuda_dirs()
    matched_pair = next((d for d in candidates if _has_cublas_pair(d)), None)
    if matched_pair is not None:
        selected = [matched_pair]
        if not _has_cudnn_files(matched_pair):
            cudnn_dir = next((d for d in candidates if d != matched_pair and _has_cudnn_files(d)), None)
            if cudnn_dir is not None:
                _load_win_cublas_pair_from_dir(matched_pair)
                selected.append(cudnn_dir)
    else:
        selected = candidates

    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    selected_lower = {str(d).lower() for d in selected}
    remaining_path = [p for p in path_parts if p.lower() not in selected_lower]

    new_entries: list[str] = []
    for dll_dir in selected:
        dll_str = str(dll_dir)
        if hasattr(os, "add_dll_directory") and dll_str not in _ADDED_DLL_DIRS:
            try:
                _DLL_HANDLES.append(os.add_dll_directory(dll_str))
                _ADDED_DLL_DIRS.add(dll_str)
            except OSError:
                pass
        new_entries.append(dll_str)

    if new_entries:
        os.environ["PATH"] = os.pathsep.join(new_entries + remaining_path)

    _CONFIGURED = True
    return selected


def is_cublas_available() -> bool:
    """Return True if cuBLAS 12 can be loaded in the current process."""
    global _CUBLAS_OK
    configure_cuda_dlls()
    if _CUBLAS_OK is True:
        return True
    if sys.platform == "win32":
        for candidate_dir in _candidate_win_cuda_dirs():
            if _load_win_cublas_pair_from_dir(candidate_dir):
                _CUBLAS_OK = True
                return True
        with _win_suppress_error_mode():
            try:
                _DLL_HANDLES.append(ctypes.WinDLL("cublas64_12.dll"))
                _CUBLAS_OK = True
                return True
            except OSError:
                return False

    if sys.platform.startswith("linux"):
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0x100)
        for cand in (get_managed_cuda_dir() / "libcublas.so.12", "libcublas.so.12"):
            if isinstance(cand, Path) and not cand.is_file():
                continue
            try:
                _DLL_HANDLES.append(ctypes.CDLL(str(cand), mode=rtld_global))
                _CUBLAS_OK = True
                return True
            except OSError:
                continue
    return False


def _matches_platform_wheel(filename: str, platform_tag: str) -> bool:
    low = filename.lower()
    if not low.endswith(".whl"):
        return False
    if platform_tag == "win_amd64":
        return "win_amd64" in low
    if "manylinux" in platform_tag or platform_tag == "linux_x86_64":
        return ("manylinux" in low or "linux_x86_64" in low) and "x86_64" in low
    return platform_tag.lower() in low


def select_wheel_from_pypi_meta(
    meta: dict[str, object],
    *,
    platform_tag: str,
) -> tuple[str, str] | None:
    """Select the newest non-yanked matching wheel URL and SHA-256 hex digest from PyPI JSON."""
    url_groups: list[list[dict[str, object]]] = []
    latest_urls = meta.get("urls")
    if isinstance(latest_urls, list):
        url_groups.append(latest_urls)

    releases = meta.get("releases")
    if isinstance(releases, dict):
        for rel_files in reversed(list(releases.values())):
            if isinstance(rel_files, list):
                url_groups.append(rel_files)

    for group in url_groups:
        for entry in group:
            if not isinstance(entry, dict):
                continue
            if entry.get("yanked"):
                continue
            if entry.get("packagetype") != "bdist_wheel":
                continue
            filename = str(entry.get("filename") or "")
            if not _matches_platform_wheel(filename, platform_tag):
                continue
            url = str(entry.get("url") or "")
            digests = entry.get("digests")
            sha256 = str(digests.get("sha256") or "") if isinstance(digests, dict) else ""
            if url and sha256:
                return (url, sha256.lower())
    return None


def _user_agent() -> str:
    from ptater import __version__

    return f"P-Tater/{__version__}"


def _default_fetch_json(url: str) -> dict[str, object]:
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    with urllib.request.urlopen(req, timeout=180.0) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _matches_target_binary(basename: str, targets: tuple[str, ...]) -> bool:
    for tgt in targets:
        if "*" in tgt or "?" in tgt:
            if fnmatch.fnmatch(basename, tgt):
                return True
        elif basename == tgt or basename.startswith(tgt + "."):
            return True
    return False


def download_and_extract_cuda_wheel(
    package_name: str,
    target_filenames: tuple[str, ...],
    dest_dir: Path,
    *,
    platform_tag: str | None = None,
    fetch_json_fn: Callable[[str], dict[str, object]] | None = None,
    download_fn: Callable[[str, Path], None] | None = None,
) -> list[Path]:
    """Download a PyPI wheel, verify its SHA-256 digest, and extract target runtime binaries."""
    tag = platform_tag or ("win_amd64" if sys.platform == "win32" else "manylinux_x86_64")
    fetcher = fetch_json_fn or _default_fetch_json
    downloader = download_fn or _default_download_file

    meta = fetcher(f"https://pypi.org/pypi/{package_name}/json")
    picked = select_wheel_from_pypi_meta(meta, platform_tag=tag)
    if picked is None:
        raise RuntimeError(f"No matching {tag} wheel found for {package_name} on PyPI.")
    url, expected_sha = picked

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tempfile.NamedTemporaryFile(suffix=".whl", delete=False) as tmp:
        tmp_wheel = Path(tmp.name)

    try:
        downloader(url, tmp_wheel)
        actual_sha = _sha256_file(tmp_wheel)
        if actual_sha != expected_sha.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {package_name}: expected {expected_sha}, got {actual_sha}"
            )

        with zipfile.ZipFile(tmp_wheel, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                basename = PurePosixPath(member.filename).name
                if not _matches_target_binary(basename, target_filenames):
                    continue
                tmp_out = dest_dir / f".tmp_{basename}"
                final_out = dest_dir / basename
                with zf.open(member, "r") as src, tmp_out.open("wb") as dst:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        dst.write(buf)
                os.replace(tmp_out, final_out)
                extracted.append(final_out)
    finally:
        tmp_wheel.unlink(missing_ok=True)

    return extracted


def _has_cuda_device() -> bool:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False


def has_cuda_device() -> bool:
    """Return True if at least one CUDA device is visible."""
    return _has_cuda_device()


def has_cuda_files_on_disk(*, include_cudnn: bool = False) -> bool:
    """Check whether required cuBLAS/cuDNN shared libraries exist on disk without loading them."""
    if sys.platform == "win32":
        dirs = _candidate_win_cuda_dirs()
        has_cublas = any(_has_cublas_pair(d) for d in dirs)
        if not include_cudnn:
            return has_cublas
        return has_cublas and any(_has_cudnn_files(d) for d in dirs)
    if sys.platform.startswith("linux"):
        dirs = [get_managed_cuda_dir()]
        for sp in _candidate_site_packages():
            nvidia_dir = sp / "nvidia"
            if nvidia_dir.is_dir():
                dirs.extend(p for p in nvidia_dir.glob("*/lib") if p.is_dir())
            torch_lib = sp / "torch" / "lib"
            if torch_lib.is_dir():
                dirs.append(torch_lib)
        has_cublas = any((d / "libcublas.so.12").is_file() for d in dirs if d.is_dir())
        if not include_cudnn:
            return has_cublas
        return has_cublas and any(
            all((d / fname).is_file() for fname in LINUX_CUDNN_REQUIRED_FILES)
            for d in dirs
            if d.is_dir()
        )
    return False


def ensure_cuda_runtime(
    *,
    include_cudnn: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> bool:
    """Ensure NVIDIA cuBLAS (and optional cuDNN) libraries exist when an NVIDIA GPU is present."""
    configure_cuda_dlls()
    if not _has_cuda_device():
        return False

    need_cublas = not is_cublas_available()
    need_cudnn = bool(include_cudnn and not is_cudnn_available())
    managed_dir = get_managed_cuda_dir()
    if sys.platform == "win32":
        cublas_pkg, cublas_files = "nvidia-cublas-cu12", WIN_CUBLAS_FILES
        cudnn_pkg, cudnn_files = "nvidia-cudnn-cu12", WIN_CUDNN_WHEEL_PATTERNS
    elif sys.platform.startswith("linux"):
        cublas_pkg, cublas_files = "nvidia-cublas-cu12", LINUX_CUBLAS_FILES
        cudnn_pkg, cudnn_files = "nvidia-cudnn-cu12", LINUX_CUDNN_WHEEL_PATTERNS
    else:
        return False

    if not need_cublas and not need_cudnn:
        return True

    try:
        if need_cublas:
            if on_status:
                on_status("Downloading NVIDIA CUDA runtime (one-time)...")
            _LOG.info("Downloading %s runtime libraries to %s", cublas_pkg, managed_dir)
            download_and_extract_cuda_wheel(cublas_pkg, cublas_files, managed_dir)

        if need_cudnn:
            if on_status:
                on_status("Downloading NVIDIA cuDNN runtime (one-time)...")
            _LOG.info("Downloading %s runtime libraries to %s", cudnn_pkg, managed_dir)
            download_and_extract_cuda_wheel(cudnn_pkg, cudnn_files, managed_dir)

        configure_cuda_dlls(force=True)
        return is_cublas_available()
    except Exception as exc:
        _LOG.warning("On-demand CUDA provisioning failed; CPU fallback remains active: %s", exc)
        return is_cublas_available()
