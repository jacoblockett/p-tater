"""Transcript history viewer dialog for P-Tater."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ptater.storage import HistoryStore, TranscriptEntry
from ptater.targeting import write_clipboard_text
from ptater.ui.overlay import (
    BG_ELEVATED,
    BG_HOVER,
    BG_SURFACE,
    BORDER_HOVER,
    BORDER_MAIN,
    TEXT_MUTED,
    TEXT_PRIMARY,
)


class HistoryDialog(QDialog):
    """Browse recent dictations with raw vs cleaned comparison."""

    def __init__(
        self,
        store: HistoryStore,
        icon_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._entries: list[TranscriptEntry] = []
        self.setWindowTitle("P-Tater History")
        if icon_path and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(860, 560)
        self._build_ui()
        self.setStyleSheet(
            f"""
            QDialog, QWidget {{
                background-color: {BG_SURFACE};
                color: {TEXT_PRIMARY};
            }}
            QListWidget, QPlainTextEdit {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                border-radius: 6px;
                padding: 4px;
            }}
            QListWidget::item:selected {{
                background-color: {BG_HOVER};
                color: {TEXT_PRIMARY};
            }}
            QPushButton {{
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_MAIN};
                border-radius: 6px;
                padding: 5px 12px;
            }}
            QPushButton:hover {{
                background-color: {BG_HOVER};
                border-color: {BORDER_HOVER};
            }}
            QSplitter::handle {{
                background-color: {BORDER_MAIN};
            }}
            """
        )
        self.reload()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        layout.addWidget(splitter, 1)

        self._list = QListWidget(splitter)
        self._list.currentRowChanged.connect(self._on_select)
        self._list.setMinimumWidth(260)

        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)

        self._meta_label = QLabel("Select a transcript", right)
        self._meta_label.setWordWrap(True)
        right_layout.addWidget(self._meta_label)

        self._guardrail_label = QLabel("", right)
        self._guardrail_label.setWordWrap(True)
        right_layout.addWidget(self._guardrail_label)

        right_layout.addWidget(QLabel("Cleaned Output:", right))
        self._cleaned_edit = QPlainTextEdit(right)
        self._cleaned_edit.setReadOnly(True)
        right_layout.addWidget(self._cleaned_edit, 1)

        right_layout.addWidget(QLabel("Raw Whisper Transcript:", right))
        self._raw_edit = QPlainTextEdit(right)
        self._raw_edit.setReadOnly(True)
        right_layout.addWidget(self._raw_edit, 1)

        actions = QHBoxLayout()
        right_layout.addLayout(actions)

        copy_clean_btn = QPushButton("Copy Cleaned", right)
        copy_clean_btn.clicked.connect(lambda: self._copy_current(cleaned=True))
        actions.addWidget(copy_clean_btn)

        copy_raw_btn = QPushButton("Copy Raw", right)
        copy_raw_btn.clicked.connect(lambda: self._copy_current(cleaned=False))
        actions.addWidget(copy_raw_btn)

        del_btn = QPushButton("Delete Entry", right)
        del_btn.clicked.connect(self._delete_current)
        actions.addWidget(del_btn)

        actions.addStretch(1)

        clear_btn = QPushButton("Clear All", right)
        clear_btn.clicked.connect(self._clear_all)
        actions.addWidget(clear_btn)

        splitter.setSizes([280, 560])

    def reload(self) -> None:
        self._entries = self._store.list_recent(limit=150)
        self._list.clear()
        for entry in self._entries:
            snippet = (entry.cleaned_text or entry.raw_text).replace("\n", " ").strip()
            if len(snippet) > 48:
                snippet = snippet[:45].rstrip() + "..."
            label = f"{entry.created_at[:19].replace('T', ' ')}  |  {entry.duration_s:.1f}s\n{entry.target_label}\n{snippet}"
            self._list.addItem(QListWidgetItem(label))
        if self._entries:
            self._list.setCurrentRow(0)
        else:
            self._meta_label.setText("No transcripts recorded yet.")
            self._guardrail_label.setText("")
            self._cleaned_edit.clear()
            self._raw_edit.clear()

    def _current_entry(self) -> TranscriptEntry | None:
        row = self._list.currentRow()
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def _on_select(self, row: int) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        self._meta_label.setText(
            f"Time: {entry.created_at} | Duration: {entry.duration_s:.1f}s | Mode: {entry.mode} | Target: {entry.target_label}"
        )
        if entry.guardrail_notes:
            self._guardrail_label.setText(f"Guardrail Active: {entry.guardrail_notes}")
            self._guardrail_label.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600;")
        else:
            self._guardrail_label.setText("Guardrail: Clean pass (no rewrite detected)")
            self._guardrail_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self._cleaned_edit.setPlainText(entry.cleaned_text)
        self._raw_edit.setPlainText(entry.raw_text)

    def _copy_current(self, cleaned: bool) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        text = entry.cleaned_text if cleaned else entry.raw_text
        write_clipboard_text(text)

    def _delete_current(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        self._store.delete_entry(entry.id)
        self.reload()

    def _clear_all(self) -> None:
        reply = QMessageBox.question(
            self,
            "Clear History",
            "Delete all saved transcripts from local history?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._store.clear_all()
            self.reload()
