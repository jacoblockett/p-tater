"""Pure-Python builder for the native Debian/Ubuntu package."""

from __future__ import annotations

import io
from pathlib import Path
import re
import tarfile
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
_INIT_TEXT = (REPO_ROOT / "ptater" / "__init__.py").read_text(encoding="utf-8")
_VER_MATCH = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', _INIT_TEXT)
if not _VER_MATCH:
    raise RuntimeError("Could not parse __version__ from ptater/__init__.py")
VERSION = _VER_MATCH.group(1)
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "installer" / f"p-tater_{VERSION}_all.deb"

CONTROL_TEXT = f"""Package: p-tater
Version: {VERSION}
Section: sound
Priority: optional
Architecture: all
Maintainer: Jacob Lockett <jacoblockett@users.noreply.github.com>
Depends: python3 (>= 3.10), python3-venv, libportaudio2, wl-clipboard | xclip | xsel, ydotool | wtype | xdotool
Description: Local system tray voice dictation
 P-Tater is a 100% local system tray dictation app supporting unlimited
 speech length, sub-50ms spaCy verbatim cleanup, and X11/Wayland auto-paste.
"""

POSTINST_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    configure)
        INSTALL_DIR="/opt/p-tater"
        VENV_DIR="$INSTALL_DIR/.venv"
        export PYTHONNOUSERSITE=1

        PYTHON_BIN=""
        for cand in python3.12 python3.11 python3.10 python3; do
            if command -v "$cand" >/dev/null 2>&1; then
                if "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
                    PYTHON_BIN="$(command -v "$cand")"
                    break
                fi
            fi
        done

        if [[ -z "$PYTHON_BIN" ]]; then
            echo "Error: Python 3.10 or newer is required." >&2
            exit 1
        fi

        if [[ ! -x "$VENV_DIR/bin/python" ]]; then
            "$PYTHON_BIN" -m venv "$VENV_DIR"
        fi

        "$VENV_DIR/bin/python" -m pip install --upgrade pip
        "$VENV_DIR/bin/python" -m pip install -e "$INSTALL_DIR"
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
            "$VENV_DIR/bin/python" -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 onnxruntime-gpu || true
        fi
        "$VENV_DIR/bin/python" -m spacy download en_core_web_sm

        if command -v modprobe >/dev/null 2>&1; then
            modprobe uinput >/dev/null 2>&1 || true
        fi
        if command -v udevadm >/dev/null 2>&1; then
            udevadm control --reload-rules >/dev/null 2>&1 || true
            udevadm trigger /dev/uinput >/dev/null 2>&1 || true
        fi
        if command -v update-desktop-database >/dev/null 2>&1; then
            update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
        fi
        if command -v gtk-update-icon-cache >/dev/null 2>&1; then
            gtk-update-icon-cache -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
        fi

        echo ""
        echo "P-Tater installed cleanly to $INSTALL_DIR."
        echo "Note: For global hotkeys, add your desktop user to the input group once:"
        echo "  sudo usermod -aG input <your-username>"
        echo "Then log out and back in."
        ;;
esac
exit 0
"""

POSTRM_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    remove|purge)
        rm -rf /opt/p-tater/.venv
        rmdir /opt/p-tater >/dev/null 2>&1 || rm -rf /opt/p-tater || true
        if command -v update-desktop-database >/dev/null 2>&1; then
            update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
        fi
        if command -v gtk-update-icon-cache >/dev/null 2>&1; then
            gtk-update-icon-cache -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
        fi
        ;;
esac
exit 0
"""

LAUNCHER_SCRIPT = """#!/usr/bin/env bash
export PYTHONNOUSERSITE=1
VENV_DIR="/opt/p-tater/.venv"
for _lib_dir in "$VENV_DIR"/lib/python*/site-packages/nvidia/*/lib "$VENV_DIR"/lib/python*/site-packages/ctranslate2.libs; do
    if [[ -d "$_lib_dir" ]]; then
        export LD_LIBRARY_PATH="$_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
cd /opt/p-tater
exec "$VENV_DIR/bin/python" -m ptater "$@"
"""

DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=P-Tater
Comment=Local system tray voice dictation
Exec=/usr/bin/p-tater
Icon=p-tater
Terminal=false
Categories=AudioVideo;Utility;
StartupNotify=false
"""

UDEV_RULE = """KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"
"""


def _add_tar_bytes(
    tf: tarfile.TarFile,
    arcname: str,
    data: bytes,
    *,
    mode: int,
    mtime: int,
) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = mtime
    tf.addfile(info, io.BytesIO(data))


def _add_tar_dir(tf: tarfile.TarFile, src_dir: Path, prefix: str, *, mtime: int) -> None:
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        rel = path.relative_to(src_dir).as_posix()
        _add_tar_bytes(
            tf,
            f"{prefix}/{rel}",
            path.read_bytes(),
            mode=0o644,
            mtime=mtime,
        )


def _ar_entry(name: str, payload: bytes, *, mtime: int) -> bytes:
    header = (
        f"{name:<16}"
        f"{mtime:<12}"
        f"{'0':<6}"
        f"{'0':<6}"
        f"{'100644':<8}"
        f"{len(payload):<10}"
        "`\n"
    ).encode("ascii")
    assert len(header) == 60, f"Invalid ar header length: {len(header)}"
    pad = b"\n" if (len(payload) % 2 == 1) else b""
    return header + payload + pad


def build_deb(repo_root: Path = REPO_ROOT, output_path: Path = DEFAULT_OUTPUT) -> Path:
    """Build a Debian .deb package and return its output path."""
    mtime = int(time.time())

    ctrl_buf = io.BytesIO()
    with tarfile.open(fileobj=ctrl_buf, mode="w:gz") as tf:
        _add_tar_bytes(
            tf,
            "./control",
            CONTROL_TEXT.replace("\r\n", "\n").encode("utf-8"),
            mode=0o644,
            mtime=mtime,
        )
        _add_tar_bytes(
            tf,
            "./postinst",
            POSTINST_SCRIPT.replace("\r\n", "\n").encode("utf-8"),
            mode=0o755,
            mtime=mtime,
        )
        _add_tar_bytes(
            tf,
            "./postrm",
            POSTRM_SCRIPT.replace("\r\n", "\n").encode("utf-8"),
            mode=0o755,
            mtime=mtime,
        )

    data_buf = io.BytesIO()
    with tarfile.open(fileobj=data_buf, mode="w:gz") as tf:
        _add_tar_dir(tf, repo_root / "ptater", "./opt/p-tater/ptater", mtime=mtime)
        _add_tar_dir(tf, repo_root / "assets", "./opt/p-tater/assets", mtime=mtime)
        for root_file in ("pyproject.toml", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.txt"):
            src = repo_root / root_file
            if src.is_file():
                _add_tar_bytes(
                    tf,
                    f"./opt/p-tater/{root_file}",
                    src.read_bytes(),
                    mode=0o644,
                    mtime=mtime,
                )
        _add_tar_bytes(
            tf,
            "./usr/bin/p-tater",
            LAUNCHER_SCRIPT.replace("\r\n", "\n").encode("utf-8"),
            mode=0o755,
            mtime=mtime,
        )
        _add_tar_bytes(
            tf,
            "./usr/share/applications/p-tater.desktop",
            DESKTOP_ENTRY.replace("\r\n", "\n").encode("utf-8"),
            mode=0o644,
            mtime=mtime,
        )
        _add_tar_bytes(
            tf,
            "./usr/share/icons/hicolor/256x256/apps/p-tater.png",
            (repo_root / "assets" / "potato.png").read_bytes(),
            mode=0o644,
            mtime=mtime,
        )
        _add_tar_bytes(
            tf,
            "./etc/udev/rules.d/80-p-tater-uinput.rules",
            UDEV_RULE.replace("\r\n", "\n").encode("utf-8"),
            mode=0o644,
            mtime=mtime,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    deb_bytes = b"".join(
        [
            b"!<arch>\n",
            _ar_entry("debian-binary", b"2.0\n", mtime=mtime),
            _ar_entry("control.tar.gz", ctrl_buf.getvalue(), mtime=mtime),
            _ar_entry("data.tar.gz", data_buf.getvalue(), mtime=mtime),
        ]
    )
    output_path.write_bytes(deb_bytes)
    return output_path


if __name__ == "__main__":
    out = build_deb()
    print(f"Built Debian package: {out} ({out.stat().st_size} bytes)")
