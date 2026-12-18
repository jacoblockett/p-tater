"""Transcript history viewer dialog for P-Tater matching the monochrome overlay design system."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ptater.storage import HistoryStore, TranscriptEntry
from ptater.targeting import write_clipboard_text
from ptater.ui.theme import (
    BG_HOVER,
    BG_SURFACE,
    CARD_BG as _CARD_BG,
    CARD_BORDER as _CARD_BORDER,
    SCROLLBAR_QSS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    _HairlineDivider,
    _VectorPillButton,
    _clean_font,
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
        self.resize(900, 580)
        self.setMinimumSize(740, 480)
        self._build_ui()
        self._apply_styles()
        self.reload()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {BG_SURFACE};
                color: {TEXT_PRIMARY};
            }}
            QFrame#HistoryPanel {{
                background-color: {_CARD_BG};
                border: 1px solid {_CARD_BORDER};
                border-radius: 12px;
            }}
            QListWidget {{
                background: transparent;
                color: {TEXT_PRIMARY};
                border: none;
                outline: 0;
                padding: 4px;
            }}
            QListWidget::item {{
                background: transparent;
                border-radius: 8px;
                padding: 9px 10px;
                margin: 2px 0px;
            }}
            QListWidget::item:hover {{
                background-color: #181818;
            }}
            QListWidget::item:selected {{
                background-color: {BG_HOVER};
                color: {TEXT_PRIMARY};
            }}
            QPlainTextEdit {{
                background: transparent;
                color: {TEXT_PRIMARY};
                border: none;
                padding: 0px;
                selection-background-color: {TEXT_PRIMARY};
                selection-color: {BG_SURFACE};
            }}
            QSplitter::handle {{
                background: transparent;
                width: 10px;
            }}
            {SCROLLBAR_QSS}
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        header = QWidget(self)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 16, 24, 14)
        hl.setSpacing(10)

        title = QLabel("Dictation History", header)
        title.setFont(_clean_font(13.5, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        hl.addWidget(title)

        self._count_label = QLabel("0 entries", header)
        self._count_label.setFont(_clean_font(9.0))
        self._count_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        hl.addWidget(self._count_label)
        hl.addStretch(1)
        root.addWidget(header)
        root.addWidget(_HairlineDivider(self))

        body = QWidget(self)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 16, 20, 16)
        bl.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal, body)
        bl.addWidget(splitter, 1)

        # Left list card
        left_card = QFrame(splitter)
        left_card.setObjectName("HistoryPanel")
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(6, 6, 6, 6)
        self._list = QListWidget(left_card)
        self._list.setFont(_clean_font(9.0))
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._list.setWordWrap(True)
        self._list.currentRowChanged.connect(self._on_select)
        self._list.setMinimumWidth(285)
        ll.addWidget(self._list, 1)

        # Right inspector column
        right = QWidget(splitter)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(10)

        meta_card = QFrame(right)
        meta_card.setObjectName("HistoryPanel")
        ml = QVBoxLayout(meta_card)
        ml.setContentsMargins(14, 10, 14, 10)
        ml.setSpacing(4)

        self._meta_label = QLabel("Select a transcript", meta_card)
        self._meta_label.setFont(_clean_font(9.0, QFont.Weight.Medium))
        self._meta_label.setWordWrap(True)
        self._meta_label.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        ml.addWidget(self._meta_label)

        self._guardrail_label = QLabel("", meta_card)
        self._guardrail_label.setFont(_clean_font(8.5))
        self._guardrail_label.setWordWrap(True)
        self._guardrail_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        ml.addWidget(self._guardrail_label)
        rl.addWidget(meta_card)

        clean_card = QFrame(right)
        clean_card.setObjectName("HistoryPanel")
        cl = QVBoxLayout(clean_card)
        cl.setContentsMargins(14, 10, 14, 12)
        cl.setSpacing(6)
        clean_head = QLabel("CLEANED OUTPUT", clean_card)
        clean_head.setFont(_clean_font(8.0, QFont.Weight.Bold))
        clean_head.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        cl.addWidget(clean_head)
        self._cleaned_edit = QPlainTextEdit(clean_card)
        self._cleaned_edit.setFrameShape(QPlainTextEdit.Shape.NoFrame)
        self._cleaned_edit.setReadOnly(True)
        self._cleaned_edit.setFont(_clean_font(10.0))
        cl.addWidget(self._cleaned_edit, 1)
        rl.addWidget(clean_card, 1)

        raw_card = QFrame(right)
        raw_card.setObjectName("HistoryPanel")
        rwl = QVBoxLayout(raw_card)
        rwl.setContentsMargins(14, 10, 14, 12)
        rwl.setSpacing(6)
        raw_head = QLabel("RAW SPEECH TRANSCRIPT", raw_card)
        raw_head.setFont(_clean_font(8.0, QFont.Weight.Bold))
        raw_head.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        rwl.addWidget(raw_head)
        self._raw_edit = QPlainTextEdit(raw_card)
        self._raw_edit.setFrameShape(QPlainTextEdit.Shape.NoFrame)
        self._raw_edit.setReadOnly(True)
        self._raw_edit.setFont(_clean_font(10.0))
        rwl.addWidget(self._raw_edit, 1)
        rl.addWidget(raw_card, 1)

        splitter.setSizes([290, 560])
        root.addWidget(body, 1)

        # Sticky footer action bar
        root.addWidget(_HairlineDivider(self))
        footer = QWidget(self)
        actions = QHBoxLayout(footer)
        actions.setContentsMargins(20, 12, 20, 14)
        actions.setSpacing(8)

        self._copy_clean_btn = _VectorPillButton(
            "Copy Cleaned", primary=True, height=30, font_pt=9.0, parent=footer
        )
        self._copy_clean_btn.clicked.connect(lambda: self._copy_current(cleaned=True))
        actions.addWidget(self._copy_clean_btn)

        self._copy_raw_btn = _VectorPillButton(
            "Copy Raw", primary=False, height=30, font_pt=9.0, parent=footer
        )
        self._copy_raw_btn.clicked.connect(lambda: self._copy_current(cleaned=False))
        actions.addWidget(self._copy_raw_btn)

        del_btn = _VectorPillButton("Delete", primary=False, height=30, font_pt=9.0, parent=footer)
        del_btn.clicked.connect(self._delete_current)
        actions.addWidget(del_btn)

        actions.addStretch(1)

        clear_btn = _VectorPillButton("Clear All", primary=False, height=30, font_pt=9.0, parent=footer)
        clear_btn.clicked.connect(self._clear_all)
        actions.addWidget(clear_btn)
        root.addWidget(footer)

    def reload(self) -> None:
        self._entries = self._store.list_recent(limit=150)
        self._list.clear()
        self._count_label.setText(
            f"{len(self._entries)} entry" if len(self._entries) == 1 else f"{len(self._entries)} entries"
        )
        for entry in self._entries:
            snippet = (entry.cleaned_text or entry.raw_text).replace("\n", " ").strip()
            if len(snippet) > 46:
                snippet = snippet[:43].rstrip() + "..."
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
        del row
        entry = self._current_entry()
        if entry is None:
            return
        self._meta_label.setText(
            f"Time: {entry.created_at}  |  Duration: {entry.duration_s:.1f}s  |  Mode: {entry.mode}  |  Target: {entry.target_label}"
        )
        if entry.guardrail_notes:
            parts = [p.strip() for p in entry.guardrail_notes.split(";") if p.strip()]
            interventions = [
                p
                for p in parts
                if p in ("s1_guardrail_fallback", "s1_error_fallback", "s1_spacy_fallback")
                or p.startswith("patch_rejected:")
            ]
            if interventions:
                self._guardrail_label.setText(f"Guardrail Fallback: {'; '.join(parts)}")
                self._guardrail_label.setStyleSheet(
                    f"color: {TEXT_PRIMARY}; font-weight: 600; background: transparent; border: none;"
                )
            else:
                self._guardrail_label.setText(f"Pipeline: {'; '.join(parts)}")
                self._guardrail_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        else:
            self._guardrail_label.setText("Guardrail: Clean pass (no rewrite detected)")
            self._guardrail_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        self._cleaned_edit.setPlainText(entry.cleaned_text)
        self._raw_edit.setPlainText(entry.raw_text)

    def _copy_current(self, cleaned: bool) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        text = entry.cleaned_text if cleaned else entry.raw_text
        write_clipboard_text(text)
        btn = self._copy_clean_btn if cleaned else self._copy_raw_btn
        btn.flash_label("Copied ✓", duration_ms=1100)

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
