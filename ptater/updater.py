"""Hybrid thin-code override and full-installer auto-updater backed by GitHub Releases."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable
from urllib.parse import urlparse
import urllib.request
import zipfile

from ptater import __runtime_version__, __version__
from ptater.config import get_app_data_dir

_LOG = logging.getLogger("ptater")

GITHUB_REPO = "jacoblockett/p-tater"
LATEST_RELEASE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
MANIFEST_ASSET_NAME = "ptater-update-manifest.json"
_ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VERSION_PART_RE = re.compile(r"^v?(\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class UpdateCandidate:
    version: str
    kind: str  # "thin" or "installer"
    asset_name: str
    download_url: str
    sha256: str
    min_runtime_version: str
    release_url: str = ""
    notes: str = ""


@dataclass(frozen=True)
class StagedUpdate:
    version: str
    kind: str  # "thin" or "installer"
    staged_path: Path
    sha256: str


def _resolve_data_dir(app_data_dir: Path | None = None) -> Path:
    return app_data_dir if app_data_dir is not None else get_app_data_dir()


def get_updates_dir(app_data_dir: Path | None = None) -> Path:
    return _resolve_data_dir(app_data_dir) / "updates"


def get_override_dir(app_data_dir: Path | None = None) -> Path:
    return _resolve_data_dir(app_data_dir) / "app_override"


def get_override_backup_dir(app_data_dir: Path | None = None) -> Path:
    return _resolve_data_dir(app_data_dir) / "app_override_prev"


def get_staged_override_dir(app_data_dir: Path | None = None) -> Path:
    return get_updates_dir(app_data_dir) / "staged_override"


def get_staged_meta_path(app_data_dir: Path | None = None) -> Path:
    return get_updates_dir(app_data_dir) / "staged.json"


def get_boot_state_path(app_data_dir: Path | None = None) -> Path:
    return get_updates_dir(app_data_dir) / "boot_state.json"


def get_base_runtime_version() -> str:
    env_ver = os.environ.get("PTATER_BASE_RUNTIME_VERSION", "").strip()
    return env_ver if env_ver else __runtime_version__


def parse_version(raw: str) -> tuple[int, ...]:
    """Parse a semantic-like version string such as 'v0.3.1' into a tuple of ints."""
    text = str(raw or "").strip()
    match = _VERSION_PART_RE.match(text)
    if not match:
        return (0,)
    return tuple(int(part) for part in match.group(1).split("."))


def is_newer_version(candidate: str, current: str) -> bool:
    """Return True if candidate version is strictly newer than current."""
    cand_t = parse_version(candidate)
    curr_t = parse_version(current)
    width = max(len(cand_t), len(curr_t))
    cand_pad = cand_t + (0,) * (width - len(cand_t))
    curr_pad = curr_t + (0,) * (width - len(curr_t))
    return cand_pad > curr_pad


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _validate_https_github_url(url: str) -> None:
    parsed = urlparse(str(url or ""))
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS update URL: {url!r}")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_DOWNLOAD_HOSTS:
        raise ValueError(f"Refusing untrusted update host: {host!r}")


def _user_agent() -> str:
    return f"P-Tater/{__version__}"


def _default_fetch_json(url: str) -> dict[str, Any]:
    _validate_https_github_url(url)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _user_agent(),
            "Accept": "application/vnd.github+json, application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else {}


def _default_download_file(url: str, dest: Path) -> None:
    _validate_https_github_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    with urllib.request.urlopen(req, timeout=120.0) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def get_rolled_back_version(app_data_dir: Path | None = None) -> str | None:
    """Return the version string of a recently rolled-back override, if any."""
    state = _read_json(get_boot_state_path(app_data_dir))
    if state.get("status") == "rolled_back":
        ver = str(state.get("rolled_back_version") or "").strip()
        return ver or None
    return None


def mark_boot_healthy(app_data_dir: Path | None = None) -> None:
    """Mark the current boot healthy and drop the previous override backup."""
    boot_path = get_boot_state_path(app_data_dir)
    if boot_path.is_file():
        state = _read_json(boot_path)
        if state.get("status") == "pending":
            boot_path.unlink(missing_ok=True)
    prev_dir = get_override_backup_dir(app_data_dir)
    if prev_dir.exists():
        shutil.rmtree(prev_dir, ignore_errors=True)


def select_update_from_manifest(
    manifest: dict[str, Any],
    release_assets: list[dict[str, Any]],
    *,
    current_version: str = __version__,
    base_runtime_version: str | None = None,
    platform_name: str = sys.platform,
    rolled_back_version: str | None = None,
) -> UpdateCandidate | None:
    """Choose a thin override update or installer fallback from a release manifest."""
    target_ver = str(manifest.get("version") or "").strip().lstrip("vV")
    if not target_ver or not is_newer_version(target_ver, current_version):
        return None
    if rolled_back_version and target_ver == rolled_back_version.strip().lstrip("vV"):
        return None

    asset_urls: dict[str, str] = {}
    for entry in release_assets:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        url = str(entry.get("browser_download_url") or "").strip()
        if name and url:
            asset_urls[name] = url

    runtime_ver = base_runtime_version if base_runtime_version is not None else get_base_runtime_version()
    min_runtime = str(manifest.get("min_runtime_version") or "0.0.0").strip().lstrip("vV")
    release_url = str(manifest.get("release_url") or "").strip()
    notes = str(manifest.get("notes") or "").strip()

    runtime_ok = parse_version(runtime_ver) >= parse_version(min_runtime)

    def _build_candidate(section: Any, kind: str) -> UpdateCandidate | None:
        if not isinstance(section, dict):
            return None
        asset_name = str(section.get("asset") or "").strip()
        sha = str(section.get("sha256") or "").strip().lower()
        dl_url = asset_urls.get(asset_name, "")
        if not asset_name or not dl_url or not _SHA256_RE.match(sha):
            return None
        try:
            _validate_https_github_url(dl_url)
        except ValueError:
            return None
        return UpdateCandidate(
            version=target_ver,
            kind=kind,
            asset_name=asset_name,
            download_url=dl_url,
            sha256=sha,
            min_runtime_version=min_runtime,
            release_url=release_url,
            notes=notes,
        )

    if runtime_ok:
        thin_cand = _build_candidate(manifest.get("thin"), "thin")
        if thin_cand is not None:
            return thin_cand

    if platform_name == "win32":
        return _build_candidate(manifest.get("windows_installer"), "installer")

    return None


def check_for_update(
    *,
    current_version: str = __version__,
    base_runtime_version: str | None = None,
    fetch_json_fn: Callable[[str], dict[str, Any]] | None = None,
    app_data_dir: Path | None = None,
) -> UpdateCandidate | None:
    """Query GitHub Releases for a newer compatible P-Tater update."""
    fetcher = fetch_json_fn or _default_fetch_json
    release = fetcher(LATEST_RELEASE_URL)
    assets = release.get("assets")
    if not isinstance(assets, list):
        return None
    manifest_url = ""
    for entry in assets:
        if isinstance(entry, dict) and entry.get("name") == MANIFEST_ASSET_NAME:
            manifest_url = str(entry.get("browser_download_url") or "").strip()
            break
    if not manifest_url:
        return None
    manifest = fetcher(manifest_url)
    if "version" not in manifest and release.get("tag_name"):
        manifest = dict(manifest)
        manifest["version"] = str(release["tag_name"])
    if "release_url" not in manifest and release.get("html_url"):
        manifest = dict(manifest)
        manifest["release_url"] = str(release["html_url"])
    return select_update_from_manifest(
        manifest,
        assets,
        current_version=current_version,
        base_runtime_version=base_runtime_version,
        rolled_back_version=get_rolled_back_version(app_data_dir),
    )


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename.replace("\\", "/")
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or ":" in name:
                raise ValueError(f"Unsafe path in update archive: {member.filename!r}")
            target = (dest_resolved / Path(*pure.parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive path escapes target dir: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)


def stage_update(
    candidate: UpdateCandidate,
    *,
    download_fn: Callable[[str, Path], None] | None = None,
    app_data_dir: Path | None = None,
) -> StagedUpdate:
    """Download, verify SHA-256, and stage a thin override or installer update."""
    _validate_https_github_url(candidate.download_url)
    downloader = download_fn or _default_download_file
    updates_dir = get_updates_dir(app_data_dir)
    updates_dir.mkdir(parents=True, exist_ok=True)

    suffix = ".zip" if candidate.kind == "thin" else ".exe"
    with tempfile.NamedTemporaryFile(dir=str(updates_dir), prefix=".dl_", suffix=suffix, delete=False) as tmp:
        tmp_dl = Path(tmp.name)

    tmp_extract: Path | None = None
    try:
        downloader(candidate.download_url, tmp_dl)
        actual_sha = _sha256_file(tmp_dl)
        if actual_sha != candidate.sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {candidate.asset_name}: expected {candidate.sha256}, got {actual_sha}"
            )

        if candidate.kind == "thin":
            tmp_extract = updates_dir / ".tmp_extract"
            if tmp_extract.exists():
                shutil.rmtree(tmp_extract, ignore_errors=True)
            tmp_extract.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(tmp_dl, tmp_extract)
            if not (tmp_extract / "ptater" / "__init__.py").is_file():
                raise RuntimeError("Downloaded thin update archive is missing ptater/__init__.py.")
            staged_target = get_staged_override_dir(app_data_dir)
            if staged_target.exists():
                shutil.rmtree(staged_target, ignore_errors=True)
            os.replace(tmp_extract, staged_target)
            tmp_extract = None
            staged_path = staged_target
        elif candidate.kind == "installer":
            safe_name = Path(candidate.asset_name).name
            staged_path = updates_dir / safe_name
            os.replace(tmp_dl, staged_path)
        else:
            raise ValueError(f"Unsupported update kind: {candidate.kind!r}")

        meta = {
            "version": candidate.version,
            "kind": candidate.kind,
            "asset_name": candidate.asset_name,
            "staged_path": str(staged_path),
            "sha256": actual_sha,
        }
        _write_json_atomic(get_staged_meta_path(app_data_dir), meta)
        return StagedUpdate(
            version=candidate.version,
            kind=candidate.kind,
            staged_path=staged_path,
            sha256=actual_sha,
        )
    finally:
        tmp_dl.unlink(missing_ok=True)
        if tmp_extract is not None and tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)


def load_staged_update(
    *,
    current_version: str = __version__,
    app_data_dir: Path | None = None,
) -> StagedUpdate | None:
    """Load an already-staged newer update from disk, cleaning stale entries."""
    meta_path = get_staged_meta_path(app_data_dir)
    if not meta_path.is_file():
        return None
    meta = _read_json(meta_path)
    version = str(meta.get("version") or "").strip().lstrip("vV")
    kind = str(meta.get("kind") or "").strip()
    staged_raw = str(meta.get("staged_path") or "").strip()
    sha = str(meta.get("sha256") or "").strip().lower()
    if not version or kind not in ("thin", "installer") or not staged_raw:
        meta_path.unlink(missing_ok=True)
        return None
    staged_path = Path(staged_raw)
    valid_path = (
        (staged_path / "ptater" / "__init__.py").is_file()
        if kind == "thin"
        else staged_path.is_file()
    )
    if not valid_path or not is_newer_version(version, current_version):
        meta_path.unlink(missing_ok=True)
        return None
    return StagedUpdate(version=version, kind=kind, staged_path=staged_path, sha256=sha)


def promote_staged_thin_update(staged: StagedUpdate, *, app_data_dir: Path | None = None) -> None:
    """Atomically promote a staged thin override and mark boot state pending."""
    if staged.kind != "thin":
        raise ValueError("promote_staged_thin_update only accepts thin updates")
    override_dir = get_override_dir(app_data_dir)
    prev_dir = get_override_backup_dir(app_data_dir)
    staged_dir = staged.staged_path
    if not (staged_dir / "ptater" / "__init__.py").is_file():
        raise RuntimeError(f"Staged override directory missing ptater/__init__.py: {staged_dir}")

    if prev_dir.exists():
        shutil.rmtree(prev_dir, ignore_errors=True)
    if override_dir.is_dir():
        os.replace(override_dir, prev_dir)
    os.replace(staged_dir, override_dir)
    get_staged_meta_path(app_data_dir).unlink(missing_ok=True)
    _write_json_atomic(
        get_boot_state_path(app_data_dir),
        {"status": "pending", "version": staged.version, "attempts": 1},
    )


def spawn_relaunch_process(staged: StagedUpdate, *, project_root: Path | None = None) -> None:
    """Spawn a detached process to relaunch P-Tater or run a silent installer upgrade."""
    if getattr(sys, "frozen", False):
        target_cmd = [sys.executable]
        target_exe = sys.executable
    elif project_root is not None and (project_root / "P-Tater.exe").is_file():
        exe = str(project_root / "P-Tater.exe")
        target_cmd = [exe]
        target_exe = exe
    else:
        target_cmd = [sys.executable, "-m", "ptater"]
        target_exe = sys.executable

    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        kwargs["creationflags"] = no_win | detached
    else:
        kwargs["start_new_session"] = True

    if staged.kind == "installer" and os.name == "nt":
        cmd_line = f'"{staged.staged_path}" /VERYSILENT /NORESTART && start "" "{target_exe}"'
        subprocess.Popen(["cmd.exe", "/C", cmd_line], **kwargs)
        return

    subprocess.Popen(target_cmd, **kwargs)
