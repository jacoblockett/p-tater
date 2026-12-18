"""Settings dialog for P-Tater."""

from __future__ import annotations

from pathlib import Path
import sys
import winreg

from PySide6.QtCore import Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ptater.audio import list_input_devices
from ptater.config import AppConfig
from ptater.ui.overlay import (
    BG_ELEVATED,
    BG_HOVER,
    BG_SURFACE,
    BORDER_HOVER,
    BORDER_MAIN,
    TEXT_MUTED,
    TEXT_PRIMARY,
)

RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE_NAME = "P-Tater"


def set_windows_startup(enabled: bool, project_root: Path) -> None:
    """Register or remove HKCU Run entry pointing to P-Tater.exe (or pythonw fallback)."""
    exe_path = project_root / "P-Tater.exe"
    if exe_path.is_file():
        cmd = f'"{exe_path}"'
    else:
        pyw = Path(sys.executable).with_name("pythonw.exe")
        runner = pyw if pyw.is_file() else Path(sys.executable)
        cmd = f'"{runner}" -m ptater'

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, RUN_VALUE_NAME, 0, winreg.REG_SZ, cmd)
        else:
            try:
                winreg.DeleteValue(key, RUN_VALUE_NAME)
            except FileNotFoundError:
                pass


class SettingsDialog(QDialog):
    """Configuration dialog for hotkeys, audio input, cleanup, and VRAM lifecycle."""

    config_saved = Signal(object)

    def __init__(
        self,
        config: AppConfig,
        project_root: Path,
        icon_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._project_root = project_root
        self.setWindowTitle("P-Tater Settings")
        if icon_path and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(470, 390)
        self._build_ui()
        self.setStyleSheet(
            f"""
            QDialog, QWidget, QLabel, QCheckBox {{
                background-color: {BG_SURFACE};
                color: {TEXT_PRIMARY};
            }}
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                border-radius: 6px;
                padding: 4px 8px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                selection-background-color: {BG_HOVER};
                selection-color: {TEXT_PRIMARY};
            }}
            QPushButton {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                border-radius: 6px;
                padding: 5px 14px;
            }}
            QPushButton:hover {{
                background-color: {BG_HOVER};
                border-color: {BORDER_HOVER};
            }}
            QCheckBox::indicator {{
                width: 15px;
                height: 15px;
                border: 1px solid {BORDER_MAIN};
                border-radius: 3px;
                background-color: {BG_ELEVATED};
            }}
            QCheckBox::indicator:checked {{
                background-color: {TEXT_PRIMARY};
                border-color: {TEXT_PRIMARY};
            }}
            """
        )
        self._populate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        form = QFormLayout()
        root.addLayout(form)

        self._hotkey_mode = QComboBox(self)
        self._hotkey_mode.addItem("Double-tap modifier key", "double_tap")
        self._hotkey_mode.addItem("Chord or single key", "chord")
        self._hotkey_mode.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Hotkey Mode:", self._hotkey_mode)

        self._hotkey_key = QComboBox(self)
        self._hotkey_key.setEditable(True)
        form.addRow("Hotkey Key / Chord:", self._hotkey_key)

        self._double_tap_ms = QSpinBox(self)
        self._double_tap_ms.setRange(180, 900)
        self._double_tap_ms.setSuffix(" ms")
        form.addRow("Double-tap Window:", self._double_tap_ms)

        self._cleanup_enabled = QCheckBox("Enable Stage 2 Verbatim Cleanup (spaCy fast disfluency cleaner)", self)
        form.addRow("Cleanup Mode:", self._cleanup_enabled)

        self._mic_combo = QComboBox(self)
        form.addRow("Microphone:", self._mic_combo)

        self._noise_combo = QComboBox(self)
        self._noise_combo.addItem("Off", "off")
        self._noise_combo.addItem("Low", "low")
        self._noise_combo.addItem("Medium (Recommended)", "medium")
        self._noise_combo.addItem("High", "high")
        form.addRow("Noise Cancellation:", self._noise_combo)

        self._pause_s = QDoubleSpinBox(self)
        self._pause_s.setRange(0.3, 3.0)
        self._pause_s.setSingleStep(0.05)
        self._pause_s.setSuffix(" s")
        form.addRow("Sentence Pause Cue:", self._pause_s)

        self._long_pause_s = QDoubleSpinBox(self)
        self._long_pause_s.setRange(0.8, 6.0)
        self._long_pause_s.setSingleStep(0.1)
        self._long_pause_s.setSuffix(" s")
        form.addRow("Long Pause Break:", self._long_pause_s)

        self._idle_unload_min = QSpinBox(self)
        self._idle_unload_min.setRange(0, 120)
        self._idle_unload_min.setSuffix(" min (0 = keep loaded)")
        form.addRow("Unload Whisper VRAM After:", self._idle_unload_min)

        self._whisper_model = QLineEdit(self)
        form.addRow("Whisper Model:", self._whisper_model)

        self._preload_whisper = QCheckBox("Preload Whisper into VRAM at startup", self)
        form.addRow("", self._preload_whisper)

        self._start_with_windows = QCheckBox("Launch P-Tater at Windows sign-in", self)
        form.addRow("", self._start_with_windows)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save", self)
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

    def _on_mode_changed(self) -> None:
        mode = self._hotkey_mode.currentData()
        current_text = self._hotkey_key.currentText()
        self._hotkey_key.clear()
        if mode == "double_tap":
            self._hotkey_key.addItems(["rctrl", "ralt", "lctrl", "lalt", "rshift"])
            self._double_tap_ms.setEnabled(True)
        else:
            self._hotkey_key.addItems(["ctrl+alt+space", "win+shift+space", "f9", "f10", "scrolllock"])
            self._double_tap_ms.setEnabled(False)
        if current_text:
            self._hotkey_key.setCurrentText(current_text)

    def _populate(self) -> None:
        idx = self._hotkey_mode.findData(self._config.hotkey_mode)
        self._hotkey_mode.setCurrentIndex(max(0, idx))
        self._on_mode_changed()
        self._hotkey_key.setCurrentText(self._config.hotkey_key)
        self._double_tap_ms.setValue(self._config.double_tap_ms)
        self._cleanup_enabled.setChecked(self._config.cleanup_enabled)

        self._mic_combo.clear()
        self._mic_combo.addItem("System Default Microphone", None)
        for dev_idx, dev_name in list_input_devices():
            self._mic_combo.addItem(f"[{dev_idx}] {dev_name}", dev_idx)
        if self._config.input_device is not None:
            mic_idx = self._mic_combo.findData(self._config.input_device)
            if mic_idx >= 0:
                self._mic_combo.setCurrentIndex(mic_idx)

        noise_idx = self._noise_combo.findData(self._config.noise_suppression)
        self._noise_combo.setCurrentIndex(max(0, noise_idx))

        self._pause_s.setValue(self._config.pause_threshold_s)
        self._long_pause_s.setValue(self._config.long_pause_threshold_s)
        self._idle_unload_min.setValue(self._config.idle_unload_minutes)
        self._whisper_model.setText(self._config.whisper_model)
        self._preload_whisper.setChecked(self._config.preload_whisper)
        self._start_with_windows.setChecked(self._config.start_with_windows)

    def _on_save(self) -> None:
        self._config.hotkey_mode = str(self._hotkey_mode.currentData())
        self._config.hotkey_key = self._hotkey_key.currentText().strip() or "rctrl"
        self._config.double_tap_ms = int(self._double_tap_ms.value())
        self._config.cleanup_enabled = bool(self._cleanup_enabled.isChecked())
        self._config.input_device = self._mic_combo.currentData()
        self._config.noise_suppression = str(self._noise_combo.currentData() or "medium")
        self._config.pause_threshold_s = float(self._pause_s.value())
        self._config.long_pause_threshold_s = float(self._long_pause_s.value())
        self._config.idle_unload_minutes = int(self._idle_unload_min.value())
        self._config.whisper_model = self._whisper_model.text().strip() or "large-v3-turbo"
        self._config.preload_whisper = bool(self._preload_whisper.isChecked())
        self._config.start_with_windows = bool(self._start_with_windows.isChecked())

        try:
            set_windows_startup(self._config.start_with_windows, self._project_root)
        except Exception:
            pass

        self.config_saved.emit(self._config)
        self.accept()
