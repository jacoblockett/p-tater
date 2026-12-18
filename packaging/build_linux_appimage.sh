#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$REPO_ROOT/dist/AppDir"
OUT_DIR="$REPO_ROOT/dist/installer"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v appimagetool >/dev/null 2>&1; then
    echo "Error: appimagetool not found in PATH." >&2
    exit 1
fi

cd "$REPO_ROOT"
export PYTHONNOUSERSITE=1

"$PYTHON_BIN" -m PyInstaller --noconfirm --clean "$REPO_ROOT/packaging/ptater.spec"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/usr/bin" "$BUILD_DIR/usr/share/applications" "$BUILD_DIR/usr/share/icons/hicolor/256x256/apps" "$OUT_DIR"

cp -R "$REPO_ROOT/dist/P-Tater/"* "$BUILD_DIR/usr/bin/"
cp "$REPO_ROOT/assets/potato.png" "$BUILD_DIR/p-tater.png"
cp "$REPO_ROOT/assets/potato.png" "$BUILD_DIR/usr/share/icons/hicolor/256x256/apps/p-tater.png"

cat > "$BUILD_DIR/p-tater.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=P-Tater
Comment=Local system tray voice dictation
Exec=P-Tater
Icon=p-tater
Terminal=false
Categories=AudioVideo;Utility;
StartupNotify=false
EOF
cp "$BUILD_DIR/p-tater.desktop" "$BUILD_DIR/usr/share/applications/p-tater.desktop"

cat > "$BUILD_DIR/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/usr/bin/P-Tater" "$@"
EOF
chmod +x "$BUILD_DIR/AppRun"

VERSION="$("$PYTHON_BIN" -c 'import pathlib, re; m = re.search(r"__version__\s*=\s*\"([^\"]+)\"", pathlib.Path("ptater/__init__.py").read_text(encoding="utf-8")); print(m.group(1) if m else "1.0.0")')"
OUT_APPIMAGE="$OUT_DIR/P-Tater-${VERSION}-x86_64.AppImage"
ARCH=x86_64 appimagetool "$BUILD_DIR" "$OUT_APPIMAGE"
echo "Built AppImage: $OUT_APPIMAGE"
