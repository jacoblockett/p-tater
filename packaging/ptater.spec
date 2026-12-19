# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for P-Tater standalone single-executable distribution."""

from __future__ import annotations

from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

REPO = Path(SPECPATH).resolve().parent
IS_WIN = sys.platform == "win32"

datas: list[tuple[str, str]] = [
    (str(REPO / "assets"), "assets"),
    (str(REPO / "THIRD_PARTY_NOTICES.txt"), "."),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "ptater",
    "ptater.__main__",
    "ptater.app",
    "ptater.asr_worker",
    "ptater.audio",
    "ptater.cleaner",
    "ptater.cleanup",
    "ptater.cleanup.llama_server",
    "ptater.cleanup.pipeline",
    "ptater.cleanup.prompts",
    "ptater.cleanup.verifier",
    "ptater.config",
    "ptater.cuda_env",
    "ptater.denoiser",
    "ptater.glossary",
    "ptater.hotkey",
    "ptater.http_utils",
    "ptater.lookback",
    "ptater.metrics",
    "ptater.phonetic",
    "ptater.platform_linux",
    "ptater.storage",
    "ptater.targeting",
    "ptater.transcriber",
    "ptater.ui",
    "ptater.ui.history_dialog",
    "ptater.ui.overlay",
    "ptater.ui.settings_dialog",
    "ptater.ui.theme",
    "ptater.updater",
    "ptater.vram_guard",
    "ptater.win32_api",
    "deepfilter_stream",
    "onnx_asr",
    "onnxruntime",
    "soxr",
    "sounddevice",
    "ctranslate2",
    "faster_whisper",
    "tokenizers",
    "huggingface_hub",
    "spacy",
]

for pkg in ("faster_whisper", "deepfilter_stream", "_sounddevice_data"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

for full_pkg in (
    "en_core_web_sm",
    "spacy",
    "thinc",
    "blis",
    "cymem",
    "preshed",
    "murmurhash",
    "srsly",
    "catalogue",
    "spacy_legacy",
    "spacy_loggers",
    "langcodes",
    "language_data",
    "ctranslate2",
    "onnx_asr",
    "onnxruntime",
):
    try:
        p_datas, p_bins, p_hidden = collect_all(full_pkg)
        datas += p_datas
        binaries += p_bins
        hiddenimports += p_hidden
    except Exception:
        pass

if IS_WIN:
    hiddenimports += ["comtypes", "comtypes.client", "comtypes.stream", "winreg"]
    try:
        hiddenimports += collect_submodules("comtypes")
    except Exception:
        pass
else:
    hiddenimports += ["evdev", "fcntl", "select"]

excludes = [
    "av",
    "PIL",
    "Pillow",
    "transformers",
    "sympy",
    "networkx",
    "pyarrow",
    "pandas",
    "datasets",
    "onnx",
    "torch",
    "torchvision",
    "torchaudio",
    "tkinter",
    "matplotlib",
    "scipy",
    "IPython",
    "jupyter",
    "pytest",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtRemoteObjects",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtWebSockets",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHttpServer",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
]

a = Analysis(
    [str(REPO / "packaging" / "ptater_entry.py")],
    pathex=[str(REPO)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(REPO / "packaging" / "rthook_stub_av.py")],
    excludes=excludes,
    noarchive=False,
)


def _keep_bundle_entry(entry: tuple[str, str, str]) -> bool:
    dest = entry[0].replace("\\", "/").lower()
    blocked_prefixes = (
        "torch/",
        "transformers/",
        "av/",
        "av.libs/",
        "pil/",
        "pil.libs/",
        "pyside6/translations/",
        "pyside6/qml/",
        "matplotlib/",
        "scipy/",
        "pandas/",
        "onnx/",
    )
    if dest.startswith(blocked_prefixes):
        return False
    if dest == "assets/generate_icons.py":
        return False
    if dest.startswith("ctranslate2/converters/"):
        return False
    if "/tests/" in dest or dest.startswith("tests/"):
        return False
    if dest.startswith("spacy/lang/"):
        sub = dest[len("spacy/lang/") :]
        head = sub.split("/", 1)[0]
        if "/" in sub and head not in ("en", "xx", "__pycache__"):
            return False
    if dest.endswith("opengl32sw.dll") or dest == "pyside6/opengl32sw.dll":
        return False
    if "onnxruntime_providers_tensorrt" in dest:
        return False
    base = dest.rsplit("/", 1)[-1]
    cuda_tokens = ("cublas", "cudnn", "cudart", "nvrtc", "curand", "cufft", "cusparse", "cusolver")
    if any(token in base for token in cuda_tokens):
        return False
    if dest.startswith("_sounddevice_data/"):
        if IS_WIN:
            return dest.endswith("libportaudio64bit.dll")
        return "portaudio" in base and ".so" in base
    return True


a.binaries = [e for e in a.binaries if _keep_bundle_entry(e)]
a.datas = [e for e in a.datas if _keep_bundle_entry(e)]

pyz = PYZ(a.pure)
icon_file = str(REPO / "assets" / ("potato.ico" if IS_WIN else "potato.png"))

exe_gui = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="P-Tater",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=icon_file,
)

coll = COLLECT(
    exe_gui,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="P-Tater",
)
