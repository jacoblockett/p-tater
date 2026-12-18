# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for P-Tater standalone multi-executable distribution."""

from __future__ import annotations

import os
from pathlib import Path
import site
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

REPO = Path(SPECPATH).resolve().parent
IS_WIN = sys.platform == "win32"

datas: list[tuple[str, str]] = [
    (str(REPO / "assets"), "assets"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "ptater",
    "ptater.__main__",
    "ptater.app",
    "ptater.audio",
    "ptater.cleaner",
    "ptater.config",
    "ptater.cuda_env",
    "ptater.denoiser",
    "ptater.guardrail",
    "ptater.hotkey",
    "ptater.platform_linux",
    "ptater.storage",
    "ptater.targeting",
    "ptater.transcriber",
    "ptater.ui",
    "ptater.ui.history_dialog",
    "ptater.ui.overlay",
    "ptater.ui.settings_dialog",
    "deepfilter_stream",
    "onnxruntime",
    "soxr",
    "sounddevice",
    "ctranslate2",
    "faster_whisper",
    "tokenizers",
    "huggingface_hub",
    "spacy",
]

for pkg in ("faster_whisper", "deepfilter_stream", "sounddevice", "_sounddevice_data"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

for full_pkg in ("en_core_web_sm", "spacy", "thinc", "blis", "cymem", "preshed", "murmurhash", "srsly", "catalogue", "spacy_legacy", "spacy_loggers", "langcodes", "language_data", "ctranslate2", "onnxruntime"):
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

    cuda_dll_names = (
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cudart64_12.dll",
        "cudnn64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_ops64_9.dll",
        "cudnn_cnn64_9.dll",
    )
    search_roots: list[Path] = []
    for sp_str in site.getsitepackages() + [str(Path(sys.prefix) / "Lib" / "site-packages")]:
        sp = Path(sp_str)
        torch_lib = sp / "torch" / "lib"
        if torch_lib.is_dir():
            search_roots.append(torch_lib)
        nvidia_dir = sp / "nvidia"
        if nvidia_dir.is_dir():
            search_roots.extend(sorted(p for p in nvidia_dir.glob("*/bin") if p.is_dir()))

    found_dlls: set[str] = set()
    for root in search_roots:
        for dll_name in cuda_dll_names:
            if dll_name in found_dlls:
                continue
            cand = root / dll_name
            if cand.is_file():
                binaries.append((str(cand), "."))
                found_dlls.add(dll_name)
else:
    hiddenimports += ["evdev", "fcntl", "select"]

excludes = [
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
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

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

exe_console = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="P-TaterConsole",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=icon_file,
)

coll = COLLECT(
    exe_gui,
    exe_console,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="P-Tater",
)
