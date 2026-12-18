#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

XDG_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
INSTALL_DIR="$XDG_DATA_DIR/p-tater"
BIN_DIR="$HOME/.local/bin"
SKIP_MODELS=0
CPU_ONLY=0
SETUP_UDEV=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --prefix DIR     Install P-Tater into DIR (default: \$XDG_DATA_HOME/p-tater)
  --bin-dir DIR    Install launcher symlink/script into DIR (default: ~/.local/bin)
  --skip-models    Skip downloading Whisper and DeepFilterNet3 models during install
  --cpu-only       Install CPU PyTorch instead of CUDA even if NVIDIA GPU is present
  --setup-udev     Configure input group and /etc/udev/rules.d/80-uinput.rules via sudo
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
        --skip-models)
            SKIP_MODELS=1
            shift
            ;;
        --cpu-only)
            CPU_ONLY=1
            shift
            ;;
        --setup-udev)
            SETUP_UDEV=1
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

echo "Checking system dependencies for your Linux session..."
SESSION_TYPE="${XDG_SESSION_TYPE:-}"
if [[ -z "$SESSION_TYPE" ]]; then
    if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        SESSION_TYPE="wayland"
    elif [[ -n "${DISPLAY:-}" ]]; then
        SESSION_TYPE="x11"
    else
        SESSION_TYPE="unknown"
    fi
fi

MISSING_TOOLS=()
if [[ "$SESSION_TYPE" == "wayland" ]]; then
    command -v wl-copy >/dev/null 2>&1 || MISSING_TOOLS+=("wl-clipboard")
    if ! command -v ydotool >/dev/null 2>&1 && ! command -v wtype >/dev/null 2>&1; then
        MISSING_TOOLS+=("ydotool")
    fi
else
    if ! command -v xclip >/dev/null 2>&1 && ! command -v xsel >/dev/null 2>&1; then
        MISSING_TOOLS+=("xclip")
    fi
    command -v xdotool >/dev/null 2>&1 || MISSING_TOOLS+=("xdotool")
fi

if [[ ${#MISSING_TOOLS[@]} -gt 0 ]]; then
    echo "Notice: Recommended desktop tools missing for $SESSION_TYPE: ${MISSING_TOOLS[*]}"
    echo "  Debian/Ubuntu: sudo apt install libportaudio2 ${MISSING_TOOLS[*]}"
    echo "  Fedora:        sudo dnf install portaudio ${MISSING_TOOLS[*]}"
    echo "  Arch:          sudo pacman -S portaudio ${MISSING_TOOLS[*]}"
fi

echo "Installing P-Tater into $INSTALL_DIR..."
mkdir -p "$INSTALL_DIR" "$BIN_DIR"
REAL_INSTALL_DIR="$(cd "$INSTALL_DIR" && pwd -P)"
REAL_REPO_ROOT="$(cd "$REPO_ROOT" && pwd -P)"

if [[ "$REAL_INSTALL_DIR" != "$REAL_REPO_ROOT" ]]; then
    rm -rf "$INSTALL_DIR/ptater" "$INSTALL_DIR/assets"
    cp -R "$REPO_ROOT/ptater" "$INSTALL_DIR/ptater"
    cp -R "$REPO_ROOT/assets" "$INSTALL_DIR/assets"
    cp "$REPO_ROOT/pyproject.toml" "$INSTALL_DIR/pyproject.toml"
    cp "$REPO_ROOT/README.md" "$INSTALL_DIR/README.md"
fi
cp "$REPO_ROOT/scripts/uninstall_linux.sh" "$INSTALL_DIR/uninstall.sh"
chmod +x "$INSTALL_DIR/uninstall.sh"

VENV_DIR="$INSTALL_DIR/.venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Creating virtual environment in $VENV_DIR..."
    if ! "$PYTHON_BIN" -m venv "$VENV_DIR"; then
        echo "Error: failed to create virtual environment. Ensure python3-venv is installed (for example: sudo apt install python3-venv)." >&2
        exit 1
    fi
fi

VENV_PY="$VENV_DIR/bin/python"
export PYTHONNOUSERSITE=1

"$VENV_PY" -m pip install --upgrade pip
if [[ "$CPU_ONLY" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected. Installing PyTorch with CUDA 12.6..."
    "$VENV_PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
else
    echo "Installing CPU PyTorch..."
    "$VENV_PY" -m pip install torch
fi

(
    cd "$INSTALL_DIR"
    "$VENV_PY" -m pip install -e .
)

echo "Installing spaCy English language model..."
"$VENV_PY" -m spacy download en_core_web_sm

if [[ "$SKIP_MODELS" -eq 0 ]]; then
    echo "Pre-downloading Whisper and DeepFilterNet3 models..."
    (
        cd "$INSTALL_DIR"
        "$VENV_PY" -m ptater --download-models
    )
fi

LAUNCHER_PATH="$BIN_DIR/p-tater"
cat > "$LAUNCHER_PATH" <<EOF
#!/usr/bin/env bash
export PYTHONNOUSERSITE=1
for _cuda_dir in "$VENV_DIR"/lib/python*/site-packages/nvidia/*/lib "$VENV_DIR"/lib/python*/site-packages/torch/lib; do
    if [[ -d "\$_cuda_dir" ]]; then
        export LD_LIBRARY_PATH="\$_cuda_dir\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
    fi
done
cd "$INSTALL_DIR"
exec "$VENV_PY" -m ptater "\$@"
EOF
chmod +x "$LAUNCHER_PATH"

ICON_DEST_DIR="$XDG_DATA_DIR/icons/hicolor/256x256/apps"
APPS_DIR="$XDG_DATA_DIR/applications"
mkdir -p "$ICON_DEST_DIR" "$APPS_DIR"
cp "$INSTALL_DIR/assets/potato.png" "$ICON_DEST_DIR/p-tater.png"

if [[ "$LAUNCHER_PATH" == *" "* ]]; then
    DESKTOP_EXEC="\"$LAUNCHER_PATH\""
else
    DESKTOP_EXEC="$LAUNCHER_PATH"
fi

cat > "$APPS_DIR/p-tater.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=P-Tater
Comment=Local system tray voice dictation
Exec=$DESKTOP_EXEC
Icon=p-tater
Terminal=false
Categories=AudioVideo;Utility;
StartupNotify=false
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
fi

if [[ "$SETUP_UDEV" -eq 1 ]]; then
    echo "Configuring global hotkey permissions (sudo required)..."
    sudo usermod -aG input "$USER"
    echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/80-uinput.rules >/dev/null
    sudo modprobe uinput || true
    sudo udevadm control --reload-rules
    sudo udevadm trigger /dev/uinput || true
    if [[ "$SESSION_TYPE" == "wayland" ]] && command -v ydotool >/dev/null 2>&1; then
        systemctl --user enable --now ydotool >/dev/null 2>&1 || true
    fi
    echo "Permissions configured. Log out and back in for group membership to take effect."
else
    if ! id -nG "$USER" | tr ' ' '\n' | grep -qx "input"; then
        echo ""
        echo "Important one-time step for global hotkeys and Wayland paste:"
        echo "  sudo usermod -aG input \"$USER\""
        echo "  echo 'KERNEL==\"uinput\", GROUP=\"input\", MODE=\"0660\"' | sudo tee /etc/udev/rules.d/80-uinput.rules"
        echo "Then log out and back in."
    fi
fi

if [[ "$SESSION_TYPE" == "wayland" ]] && command -v ydotool >/dev/null 2>&1; then
    if ! pgrep -x ydotoold >/dev/null 2>&1; then
        echo ""
        echo "Note: Wayland auto-paste uses ydotoold. Start it with: systemctl --user enable --now ydotool (or run ydotoold &)"
    fi
fi

if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    echo ""
    echo "Warning: $BIN_DIR is not in your PATH. Add export PATH=\"$BIN_DIR:\$PATH\" to your shell profile."
fi

echo ""
echo "P-Tater installed successfully."
echo "  Launcher  : $LAUNCHER_PATH"
echo "  App files : $INSTALL_DIR"
echo "  Uninstall : $INSTALL_DIR/uninstall.sh"
echo "  Check env : $LAUNCHER_PATH --check-env"
