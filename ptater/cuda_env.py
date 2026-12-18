"""Register and optionally provision CUDA shared libraries before importing CTranslate2."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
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

WIN_CUBLAS_FILES = ("cublas64_12.dll", "cublasLt64_12.dll")
WIN_CUDNN_FILES = ("cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll")
LINUX_CUBLAS_FILES = ("libcublas.so.12", "libcublasLt.so.12")
LINUX_CUDNN_FILES = ("libcudnn.so.9", "libcudnn_graph.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9")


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
                if not so_path.is_file() or resolved in seen:
                    continue
                try:
                    _DLL_HANDLES.append(ctypes.CDLL(str(so_path), mode=rtld_global))
                    seen.add(resolved)
                    loaded.append(so_path)
                except OSError:
                    continue
    return loaded


def configure_cuda_dlls(*, force: bool = False) -> list[Path]:
    """Register managed, frozen, and site-packages CUDA library directories."""
    global _CONFIGURED
    if _CONFIGURED and not force:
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

    managed = get_managed_cuda_dir()
    if managed.is_dir():
        added.append(managed)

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


def is_cublas_available() -> bool:
    """Return True if cuBLAS 12 can be loaded in the current process."""
    configure_cuda_dlls()
    if sys.platform == "win32":
        candidates = [
            get_managed_cuda_dir() / "cublas64_12.dll",
            "cublas64_12.dll",
        ]
        for cand in candidates:
            if isinstance(cand, Path) and not cand.is_file():
                continue
            try:
                ctypes.WinDLL(str(cand))
                return True
            except OSError:
                continue
        return False

    if sys.platform.startswith("linux"):
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0x100)
        for cand in (get_managed_cuda_dir() / "libcublas.so.12", "libcublas.so.12"):
            if isinstance(cand, Path) and not cand.is_file():
                continue
            try:
                ctypes.CDLL(str(cand), mode=rtld_global)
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


def _default_fetch_json(url: str) -> dict[str, object]:
    req = urllib.request.Request(url, headers={"User-Agent": "P-Tater/0.1.0"})
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "P-Tater/0.1.0"})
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
        if basename == tgt or basename.startswith(tgt + "."):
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
    managed_dir = get_managed_cuda_dir()
    if sys.platform == "win32":
        cublas_pkg, cublas_files = "nvidia-cublas-cu12", WIN_CUBLAS_FILES
        cudnn_pkg, cudnn_files = "nvidia-cudnn-cu12", WIN_CUDNN_FILES
    elif sys.platform.startswith("linux"):
        cublas_pkg, cublas_files = "nvidia-cublas-cu12", LINUX_CUBLAS_FILES
        cudnn_pkg, cudnn_files = "nvidia-cudnn-cu12", LINUX_CUDNN_FILES
    else:
        return False

    if not need_cublas and not include_cudnn:
        return True

    try:
        if need_cublas:
            if on_status:
                on_status("Downloading NVIDIA CUDA runtime (one-time)...")
            _LOG.info("Downloading %s runtime libraries to %s", cublas_pkg, managed_dir)
            download_and_extract_cuda_wheel(cublas_pkg, cublas_files, managed_dir)

        if include_cudnn:
            if on_status:
                on_status("Downloading NVIDIA cuDNN runtime (one-time)...")
            _LOG.info("Downloading %s runtime libraries to %s", cudnn_pkg, managed_dir)
            download_and_extract_cuda_wheel(cudnn_pkg, cudnn_files, managed_dir)

        configure_cuda_dlls(force=True)
        return is_cublas_available()
    except Exception as exc:
        _LOG.warning("On-demand CUDA provisioning failed; CPU fallback remains active: %s", exc)
        return is_cublas_available()
