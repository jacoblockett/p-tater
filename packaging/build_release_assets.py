"""Build thin-code update archive and JSON manifest for GitHub Releases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_version_constants(init_path: Path) -> tuple[str, str]:
    text = init_path.read_text(encoding="utf-8")
    ver_m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    rt_m = re.search(r'__runtime_version__\s*=\s*"([^"]+)"', text)
    version = ver_m.group(1) if ver_m else "1.3.0"
    runtime_version = rt_m.group(1) if rt_m else version
    return version, runtime_version


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def build_release_assets(
    repo_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    installer_path: Path | None = None,
) -> tuple[Path, Path]:
    """Create ptater-app-vX.Y.Z.zip and ptater-update-manifest.json."""
    version, runtime_version = _read_version_constants(repo_root / "ptater" / "__init__.py")
    release_dir = out_dir if out_dir is not None else (repo_root / "dist" / "release")
    release_dir.mkdir(parents=True, exist_ok=True)

    thin_name = f"ptater-app-v{version}.zip"
    thin_path = release_dir / thin_name

    with zipfile.ZipFile(thin_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        ptater_dir = repo_root / "ptater"
        for src in sorted(ptater_dir.rglob("*.py")):
            if "__pycache__" in src.parts:
                continue
            zf.write(src, arcname=src.relative_to(repo_root).as_posix())
        assets_dir = repo_root / "assets"
        if assets_dir.is_dir():
            for src in sorted(assets_dir.rglob("*")):
                if not src.is_file() or src.name == "generate_icons.py" or "__pycache__" in src.parts:
                    continue
                zf.write(src, arcname=src.relative_to(repo_root).as_posix())

    manifest: dict[str, object] = {
        "version": version,
        "min_runtime_version": runtime_version,
        "thin": {
            "asset": thin_name,
            "sha256": _sha256_file(thin_path),
        },
    }

    cand_installer = (
        installer_path
        if installer_path is not None
        else (repo_root / "dist" / "installer" / f"P-Tater-Setup-v{version}.exe")
    )
    if cand_installer.is_file():
        manifest["windows_installer"] = {
            "asset": cand_installer.name,
            "sha256": _sha256_file(cand_installer),
        }

    manifest_path = release_dir / "ptater-update-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return thin_path, manifest_path


def main() -> int:
    thin_path, manifest_path = build_release_assets()
    size_kb = thin_path.stat().st_size / 1024.0
    print(f"Built thin archive: {thin_path} ({size_kb:.1f} KB)")
    print(f"Built manifest:     {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
