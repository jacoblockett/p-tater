#!/usr/bin/env bash
set -euo pipefail

XDG_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
XDG_CFG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}"
INSTALL_DIR="$XDG_DATA_DIR/p-tater"
BIN_DIR="$HOME/.local/bin"
PURGE_DATA=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --prefix DIR     Installed P-Tater directory (default: \$XDG_DATA_HOME/p-tater)
  --bin-dir DIR    Launcher directory (default: ~/.local/bin)
  --purge-data     Also delete config and transcript history in \$XDG_CONFIG_HOME/p-tater
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --bin-dir)
            BIN_DIR="$2"
            shift 2
            ;;
        --purge-data)
            PURGE_DATA=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

rm -f "$BIN_DIR/p-tater"
rm -f "$XDG_DATA_DIR/applications/p-tater.desktop"
rm -f "$XDG_CFG_DIR/autostart/p-tater.desktop"
rm -f "$XDG_DATA_DIR/icons/hicolor/256x256/apps/p-tater.png"

if [[ -d "$INSTALL_DIR" ]]; then
    rm -rf "$INSTALL_DIR"
fi

DATA_DIR="$XDG_CFG_DIR/p-tater"
if [[ "$PURGE_DATA" -eq 1 && -d "$DATA_DIR" ]]; then
    rm -rf "$DATA_DIR"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$XDG_DATA_DIR/applications" >/dev/null 2>&1 || true
fi

echo "P-Tater uninstalled from $INSTALL_DIR."
if [[ "$PURGE_DATA" -eq 1 ]]; then
    echo "Removed configuration and history at $DATA_DIR."
elif [[ -d "$DATA_DIR" ]]; then
    echo "User config and history preserved at $DATA_DIR (pass --purge-data to delete)."
fi
