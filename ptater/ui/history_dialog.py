"""Transcript history viewer dialog for P-Tater matching the monochrome design system."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

from PySide6.QtCore import (
    QAbstractListModel,
    QItemSelectionModel,
    QModelIndex,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QShortcut,
    QTextBlockFormat,
    QTextCursor,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QMessageBox,
    QPlainTextEdit,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ptater.storage import HistoryStore, TranscriptEntry
from ptater.targeting import write_clipboard_text
from ptater.ui.theme import (
    BG_SURFACE,
    DIVIDER_COLOR,
    SCROLLBAR_QSS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    _HairlineDivider,
    _SearchInput,
    _SegmentedToggle,
    _VectorPillButton,
    _clean_font,
)

_LIST_BG = "#0E0E0E"
_ROW_HOVER_BG = "#171717"
_ROW_SELECTED_BG = "#212121"
_ROW_SELECTED_BORDER = "#303030"
_HEADER_TEXT = "#686868"
_PREVIEW_TEXT = "#E2E2E2"
_META_SELECTED_TEXT = "#969696"
_READER_TEXT = "#E0E0E0"

_ROW_KIND_ROLE = Qt.ItemDataRole.UserRole + 1
_ROW_HEADER_ROLE = Qt.ItemDataRole.UserRole + 2
_ROW_ENTRY_ROLE = Qt.ItemDataRole.UserRole + 3

_HISTORY_FETCH_LIMIT = 500
_HEADER_ROW_HEIGHT = 28
_ENTRY_ROW_HEIGHT = 76
_IN_APP_RE = re.compile(r"\bin\s+(.+)$", re.IGNORECASE)


def _local_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now().astimezone()
    if now.tzinfo is None:
        return now.astimezone()
    return now.astimezone()


def parse_entry_datetime(created_at: str) -> datetime | None:
    """Parse an ISO timestamp string into local timezone-aware datetime."""
    raw = (created_at or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return dt.astimezone()


def format_duration(seconds: float) -> str:
    """Format recording duration concisely for humans."""
    try:
        val = max(0.0, float(seconds))
    except (TypeError, ValueError):
        val = 0.0
    if val < 1.0:
        return "<1s"
    total = int(round(val))
    if total < 60:
        return f"{total}s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if secs == 0:
        return f"{minutes}m"
    return f"{minutes}m {secs}s"


def format_short_time(dt: datetime | None) -> str:
    """Format a local datetime as '2:18 PM' without platform-specific strftime flags."""
    if dt is None:
        return ""
    local_dt = dt.astimezone() if dt.tzinfo is not None else dt
    hour24 = local_dt.hour
    suffix = "AM" if hour24 < 12 else "PM"
    hour12 = hour24 % 12 or 12
    return f"{hour12}:{local_dt.minute:02d} {suffix}"


def _short_month_day(dt: datetime, include_year: bool) -> str:
    month = dt.strftime("%b")
    if include_year:
        return f"{month} {dt.day}, {dt.year}"
    return f"{month} {dt.day}"


def format_relative_date_group(dt: datetime | None, now: datetime | None = None) -> str:
    """Return a clean chronological bucket name for grouping history rows."""
    if dt is None:
        return "Earlier"
    ref = _local_now(now)
    local_dt = dt.astimezone(ref.tzinfo) if dt.tzinfo is not None else dt.replace(tzinfo=ref.tzinfo)
    delta_days = (ref.date() - local_dt.date()).days
    if delta_days <= 0:
        return "Today"
    if delta_days == 1:
        return "Yesterday"
    if delta_days < 7:
        return "This Week"
    return _short_month_day(local_dt, include_year=(local_dt.year != ref.year))


def format_detail_timestamp(dt: datetime | None, now: datetime | None = None) -> str:
    """Format timestamp cleanly for the reader header."""
    if dt is None:
        return "Unknown time"
    ref = _local_now(now)
    local_dt = dt.astimezone(ref.tzinfo) if dt.tzinfo is not None else dt.replace(tzinfo=ref.tzinfo)
    time_part = format_short_time(local_dt)
    delta_days = (ref.date() - local_dt.date()).days
    if delta_days == 0:
        return f"Today at {time_part}"
    if delta_days == 1:
        return f"Yesterday at {time_part}"
    date_part = _short_month_day(local_dt, include_year=(local_dt.year != ref.year))
    return f"{date_part} at {time_part}"


def format_app_badge(target_app: str, target_label: str) -> str:
    """Extract a concise human-readable app name from target fields."""
    app = (target_app or "").strip()
    if app.lower().endswith(".exe"):
        app = app[:-4].strip()
    if app and app.lower() != "unknown":
        return app
    label = (target_label or "").strip()
    if label:
        match = _IN_APP_RE.search(label)
        if match:
            candidate = match.group(1).strip()
            if candidate.lower().endswith(".exe"):
                candidate = candidate[:-4].strip()
            if candidate:
                return candidate
        return label
    return "Unknown"


def format_destination_label(target_app: str, target_label: str) -> str:
    """Build a friendly destination string for the reader subheader."""
    badge = format_app_badge(target_app, target_label)
    label = (target_label or "").strip()
    if not label or label.lower() == "unknown":
        return f"Sent to {badge}"
    if badge != "Unknown" and label.lower() == badge.lower():
        return f"Sent to {badge}"
    if badge != "Unknown" and badge.lower() not in label.lower():
        return f"Sent to {badge} \u2014 {label}"
    return f"Sent to {label}"


def format_word_count(text: str) -> str:
    """Count whitespace-separated words and format with proper pluralization."""
    count = len((text or "").split())
    return "1 word" if count == 1 else f"{count} words"


def _wrap_two_lines(text: str, font: QFont, max_width: int) -> list[str]:
    """Word-wrap text into at most two lines with native right-ellipsis on line two."""
    normalized = " ".join((text or "").split())
    if not normalized:
        return ["Empty transcript"]
    width = max(40, int(max_width))
    fm = QFontMetrics(font)

    layout = QTextLayout(normalized, font)
    opt = QTextOption()
    opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(opt)
    layout.beginLayout()
    line1 = layout.createLine()
    if not line1.isValid():
        layout.endLayout()
        return [fm.elidedText(normalized, Qt.TextElideMode.ElideRight, width)]
    line1.setLineWidth(float(width))
    start1 = line1.textStart()
    len1 = line1.textLength()
    text1 = normalized[start1 : start1 + len1].strip()
    rest = normalized[start1 + len1 :].lstrip()

    line2 = layout.createLine()
    if line2.isValid() and rest:
        text2 = fm.elidedText(rest, Qt.TextElideMode.ElideRight, width)
        layout.endLayout()
        return [text1, text2]

    layout.endLayout()
    if not text1:
        text1 = fm.elidedText(normalized, Qt.TextElideMode.ElideRight, width)
    return [text1]


class _ElidedLabel(QLabel):
    """Single-line label that dynamically elides long text to fit available width."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)

    def setText(self, text: str) -> None:  # type: ignore[override]
        self._full_text = text or ""
        self.update()

    def text(self) -> str:  # type: ignore[override]
        return self._full_text

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(min(220, fm.horizontalAdvance(self._full_text)), fm.height())

    def minimumSizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(0, fm.height())

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setFont(self.font())
        color = self.palette().color(self.foregroundRole())
        p.setPen(color)
        fm = QFontMetrics(self.font())
        elided = fm.elidedText(self._full_text, Qt.TextElideMode.ElideRight, max(0, self.width()))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)


class _HairlineSplitterHandle(QSplitterHandle):
    """Subtle vertical hairline handle with generous grab area."""

    def __init__(self, orientation: Qt.Orientation, parent: QSplitter) -> None:
        super().__init__(orientation, parent)
        self._hovered = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SplitHCursor)

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        p = QPainter(self)
        color = QColor("#3D3D3D" if self._hovered else DIVIDER_COLOR)
        cx = self.width() // 2
        p.fillRect(cx, 0, 1, self.height(), color)


class _HairlineSplitter(QSplitter):
    """Horizontal splitter exposing a razor-thin monochrome divider."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setHandleWidth(5)
        self.setChildrenCollapsible(False)

    def createHandle(self) -> QSplitterHandle:
        return _HairlineSplitterHandle(self.orientation(), self)


class _HistoryListModel(QAbstractListModel):
    """Flat virtualized list model combining date headers and transcript rows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows: list[tuple[str, str | TranscriptEntry]] = []

    def set_entries(self, entries: list[TranscriptEntry], now: datetime | None = None) -> None:
        ref = _local_now(now)
        grouped: list[tuple[str, str | TranscriptEntry]] = []
        last_group: str | None = None
        for entry in entries:
            group = format_relative_date_group(parse_entry_datetime(entry.created_at), now=ref)
            if group != last_group:
                grouped.append(("header", group))
                last_group = group
            grouped.append(("entry", entry))
        self.beginResetModel()
        self._rows = grouped
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._rows)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return Qt.ItemFlag.NoItemFlags
        kind, _payload = self._rows[index.row()]
        if kind == "header":
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        kind, payload = self._rows[index.row()]
        if role == _ROW_KIND_ROLE:
            return kind
        if kind == "header":
            if role in (Qt.ItemDataRole.DisplayRole, _ROW_HEADER_ROLE):
                return str(payload)
            return None
        entry = payload
        assert isinstance(entry, TranscriptEntry)
        if role == _ROW_ENTRY_ROLE:
            return entry
        if role == Qt.ItemDataRole.DisplayRole:
            return entry.cleaned_text or entry.raw_text
        return None

    def entry_at(self, row: int) -> TranscriptEntry | None:
        if 0 <= row < len(self._rows):
            kind, payload = self._rows[row]
            if kind == "entry" and isinstance(payload, TranscriptEntry):
                return payload
        return None

    def row_for_entry_id(self, entry_id: int) -> int:
        for idx, (kind, payload) in enumerate(self._rows):
            if kind == "entry" and isinstance(payload, TranscriptEntry) and payload.id == entry_id:
                return idx
        return -1

    def first_entry_row(self) -> int:
        for idx, (kind, _payload) in enumerate(self._rows):
            if kind == "entry":
                return idx
        return -1

    def next_entry_row(self, from_row: int, step: int) -> int:
        if not self._rows:
            return -1
        direction = 1 if step >= 0 else -1
        idx = from_row + direction
        while 0 <= idx < len(self._rows):
            if self._rows[idx][0] == "entry":
                return idx
            idx += direction
        return -1

    def nearest_entry_row(self, from_row: int) -> int:
        if not self._rows:
            return -1
        idx = max(0, min(len(self._rows) - 1, from_row))
        for candidate in range(idx, len(self._rows)):
            if self._rows[candidate][0] == "entry":
                return candidate
        for candidate in range(idx - 1, -1, -1):
            if self._rows[candidate][0] == "entry":
                return candidate
        return -1

    def header_labels(self) -> list[str]:
        return [str(payload) for kind, payload in self._rows if kind == "header"]


class _HistoryRowDelegate(QStyledItemDelegate):
    """Custom-painted date headers and scannable 2-line preview transcript rows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._header_font = _clean_font(7.5, QFont.Weight.Bold)
        self._preview_font = _clean_font(9.2, QFont.Weight.Normal)
        self._preview_selected_font = _clean_font(9.2, QFont.Weight.Medium)
        self._meta_font = _clean_font(8.0, QFont.Weight.Normal)
        self._hovered_row = -1

    def set_hovered_row(self, row: int) -> None:
        self._hovered_row = int(row)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        kind = index.data(_ROW_KIND_ROLE)
        width = max(160, option.rect.width()) if option.rect.width() > 0 else 280
        if kind == "header":
            return QSize(width, _HEADER_ROW_HEIGHT)
        return QSize(width, _ENTRY_ROW_HEIGHT)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        kind = index.data(_ROW_KIND_ROLE)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(option.rect)
        if kind == "header":
            label = str(index.data(_ROW_HEADER_ROLE) or "").upper()
            text_rect = rect.adjusted(14.0, 6.0, -14.0, 0.0)
            painter.setFont(self._header_font)
            painter.setPen(QColor(_HEADER_TEXT))
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            painter.restore()
            return

        entry = index.data(_ROW_ENTRY_ROLE)
        if not isinstance(entry, TranscriptEntry):
            painter.restore()
            return

        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = (index.row() == self._hovered_row) or bool(option.state & QStyle.StateFlag.State_MouseOver)

        card_rect = rect.adjusted(6.0, 2.0, -9.0, -2.0)
        if is_selected:
            painter.setPen(QPen(QColor(_ROW_SELECTED_BORDER), 1.0))
            painter.setBrush(QColor(_ROW_SELECTED_BG))
            painter.drawRoundedRect(card_rect, 8.0, 8.0)
        elif is_hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(_ROW_HOVER_BG))
            painter.drawRoundedRect(card_rect, 8.0, 8.0)

        inner_left = card_rect.left() + 10.0
        inner_right = card_rect.right() - 10.0
        inner_width = max(40, int(inner_right - inner_left))

        preview_font = self._preview_selected_font if is_selected else self._preview_font
        preview_fm = QFontMetrics(preview_font)
        line_h = preview_fm.height()
        preview_text = entry.cleaned_text or entry.raw_text
        lines = _wrap_two_lines(preview_text, preview_font, inner_width)

        painter.setFont(preview_font)
        painter.setPen(QColor(_PREVIEW_TEXT))
        top_y = card_rect.top() + 9.0
        painter.drawText(
            QRectF(inner_left, top_y, float(inner_width), float(line_h)),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            lines[0],
        )
        if len(lines) > 1:
            painter.drawText(
                QRectF(inner_left, top_y + float(line_h) + 1.5, float(inner_width), float(line_h)),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                lines[1],
            )

        # Bottom metadata row: app · duration on left, short time on right
        dt = parse_entry_datetime(entry.created_at)
        time_str = format_short_time(dt)
        app_str = format_app_badge(entry.target_app, entry.target_label)
        dur_str = format_duration(entry.duration_s)
        left_meta = f"{app_str}  \u00b7  {dur_str}"

        meta_fm = QFontMetrics(self._meta_font)
        meta_h = meta_fm.height()
        meta_y = card_rect.bottom() - float(meta_h) - 8.0
        time_w = meta_fm.horizontalAdvance(time_str) + 4 if time_str else 0
        left_max_w = max(30, inner_width - time_w - 8)
        elided_left = meta_fm.elidedText(left_meta, Qt.TextElideMode.ElideRight, left_max_w)

        painter.setFont(self._meta_font)
        painter.setPen(QColor(_META_SELECTED_TEXT if is_selected else TEXT_MUTED))
        painter.drawText(
            QRectF(inner_left, meta_y, float(left_max_w), float(meta_h)),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided_left,
        )
        if time_str:
            painter.drawText(
                QRectF(inner_right - float(time_w), meta_y, float(time_w), float(meta_h)),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                time_str,
            )

        painter.restore()


class _HistoryListView(QListView):
    """Virtualized history list skipping non-selectable date headers smoothly."""

    copy_requested = Signal()
    delete_requested = Signal()

    def __init__(self, delegate: _HistoryRowDelegate, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._delegate = delegate
        self.setItemDelegate(delegate)
        self.setFrameShape(QListView.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self.setSelectionBehavior(QListView.SelectionBehavior.SelectRows)
        self.setUniformItemSizes(False)
        self.setEditTriggers(QListView.EditTrigger.NoEditTriggers)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setResizeMode(QListView.ResizeMode.Adjust)

    def mouseMoveEvent(self, event) -> None:
        idx = self.indexAt(event.position().toPoint())
        new_row = idx.row() if idx.isValid() else -1
        if new_row != self._delegate._hovered_row:
            self._delegate.set_hovered_row(new_row)
            self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._delegate._hovered_row != -1:
            self._delegate.set_hovered_row(-1)
            self.viewport().update()
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:
        model = self.model()
        key = event.key()
        if isinstance(model, _HistoryListModel) and key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = -1 if key == Qt.Key.Key_Up else 1
            cur = self.currentIndex().row()
            target = model.next_entry_row(cur, step)
            if target >= 0:
                idx = model.index(target, 0)
                self.setCurrentIndex(idx)
                self.scrollTo(idx)
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.copy_requested.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class HistoryDialog(QDialog):
    """Scannable master-detail dictation history viewer."""

    open_settings_requested = Signal()

    def __init__(
        self,
        store: HistoryStore,
        icon_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._entries: list[TranscriptEntry] = []
        self._total_count = 0
        self._view_mode = "cleaned"
        self._active_entry: TranscriptEntry | None = None

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(100)
        self._search_timer.timeout.connect(self._apply_filter)

        self.setWindowTitle("P-Tater History")
        if icon_path and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(940, 640)
        self.setMinimumSize(720, 480)
        self._build_ui()
        self._apply_styles()
        self._setup_shortcuts()
        self.reload()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {BG_SURFACE};
                color: {TEXT_PRIMARY};
            }}
            QWidget#HistoryMasterPane {{
                background-color: {_LIST_BG};
            }}
            QWidget#HistoryReaderPane {{
                background-color: {BG_SURFACE};
            }}
            QListView {{
                background: transparent;
                color: {TEXT_PRIMARY};
                border: none;
                outline: 0;
            }}
            QPlainTextEdit {{
                background: transparent;
                color: {_READER_TEXT};
                border: none;
                padding: 0px;
                selection-background-color: {TEXT_PRIMARY};
                selection-color: {BG_SURFACE};
            }}
            {SCROLLBAR_QSS}
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Unified top header
        header = QWidget(self)
        header.setStyleSheet(f"background-color: {BG_SURFACE};")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 14, 20, 14)
        hl.setSpacing(12)

        title = QLabel("Dictation History", header)
        title.setFont(_clean_font(13.5, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        hl.addWidget(title)

        self._count_label = QLabel("0 transcripts", header)
        self._count_label.setFont(_clean_font(9.0))
        self._count_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        hl.addWidget(self._count_label)

        hl.addStretch(1)

        self._search_input = _SearchInput("Search transcripts or apps...", height=30, parent=header)
        self._search_input.setFixedWidth(260)
        self._search_input.textChanged.connect(self._on_search_text_changed)
        hl.addWidget(self._search_input)

        self._settings_btn = _VectorPillButton(
            "Settings", primary=False, height=30, font_pt=8.8, parent=header
        )
        self._settings_btn.clicked.connect(self.open_settings_requested.emit)
        hl.addWidget(self._settings_btn)

        root.addWidget(header)
        root.addWidget(_HairlineDivider(self))

        # Full-bleed master-detail splitter
        self._splitter = _HairlineSplitter(self)
        root.addWidget(self._splitter, 1)

        # Left master pane
        master = QWidget(self._splitter)
        master.setObjectName("HistoryMasterPane")
        master.setMinimumWidth(240)
        ml = QVBoxLayout(master)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)

        self._list_stack = QStackedWidget(master)
        self._list_stack.setStyleSheet("background: transparent; border: none;")

        self._model = _HistoryListModel(self)
        self._delegate = _HistoryRowDelegate(self)
        self._list = _HistoryListView(self._delegate, self._list_stack)
        self._list.setModel(self._model)
        self._list.selectionModel().currentRowChanged.connect(self._on_current_row_changed)
        self._list.copy_requested.connect(self._copy_current)
        self._list.delete_requested.connect(self._delete_current)
        self._list_stack.addWidget(self._list)

        list_empty = QWidget(self._list_stack)
        le_layout = QVBoxLayout(list_empty)
        le_layout.setContentsMargins(20, 24, 20, 24)
        le_layout.addStretch(1)
        self._list_empty_label = QLabel("No recordings yet", list_empty)
        self._list_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._list_empty_label.setWordWrap(True)
        self._list_empty_label.setFont(_clean_font(9.0))
        self._list_empty_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        le_layout.addWidget(self._list_empty_label)
        le_layout.addStretch(1)
        self._list_stack.addWidget(list_empty)

        ml.addWidget(self._list_stack, 1)
        ml.addWidget(_HairlineDivider(master))

        master_footer = QWidget(master)
        master_footer.setStyleSheet("background: transparent; border: none;")
        mfl = QHBoxLayout(master_footer)
        mfl.setContentsMargins(14, 10, 14, 10)
        mfl.setSpacing(8)
        self._clear_all_btn = _VectorPillButton(
            "Clear All", subtle_danger=True, height=26, font_pt=8.2, parent=master_footer
        )
        self._clear_all_btn.clicked.connect(self._clear_all)
        mfl.addWidget(self._clear_all_btn)
        mfl.addStretch(1)
        ml.addWidget(master_footer)

        # Right reader pane
        reader_container = QWidget(self._splitter)
        reader_container.setObjectName("HistoryReaderPane")
        reader_container.setMinimumWidth(380)
        rc_layout = QVBoxLayout(reader_container)
        rc_layout.setContentsMargins(0, 0, 0, 0)
        rc_layout.setSpacing(0)

        self._reader_stack = QStackedWidget(reader_container)
        self._reader_stack.setStyleSheet("background: transparent; border: none;")

        # Page 0: active transcript reader
        reader_page = QWidget(self._reader_stack)
        rp_layout = QVBoxLayout(reader_page)
        rp_layout.setContentsMargins(0, 0, 0, 0)
        rp_layout.setSpacing(0)

        reader_head = QWidget(reader_page)
        rh_layout = QVBoxLayout(reader_head)
        rh_layout.setContentsMargins(24, 16, 24, 14)
        rh_layout.setSpacing(8)

        # Row 1: timestamp | Copy + Delete
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(8)

        self._detail_time_label = QLabel("", reader_head)
        self._detail_time_label.setFont(_clean_font(10.5, QFont.Weight.DemiBold))
        self._detail_time_label.setStyleSheet(f"color: {_PREVIEW_TEXT}; background: transparent; border: none;")
        row1.addWidget(self._detail_time_label)
        row1.addStretch(1)

        self._copy_btn = _VectorPillButton(
            "Copy", primary=True, height=28, font_pt=8.8, parent=reader_head
        )
        self._copy_btn.clicked.connect(self._copy_current)
        row1.addWidget(self._copy_btn)

        self._delete_btn = _VectorPillButton(
            "Delete", subtle_danger=True, height=28, font_pt=8.8, parent=reader_head
        )
        self._delete_btn.clicked.connect(self._delete_current)
        row1.addWidget(self._delete_btn)

        rh_layout.addLayout(row1)

        # Row 2: duration · word count · destination app/window | Cleaned / Raw switch
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(12)

        self._detail_meta_label = _ElidedLabel("", reader_head)
        self._detail_meta_label.setFont(_clean_font(8.5))
        self._detail_meta_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        row2.addWidget(self._detail_meta_label, 1)

        self._view_toggle = _SegmentedToggle(["Cleaned", "Raw"], height=26, font_pt=8.5, parent=reader_head)
        self._view_toggle.changed.connect(self._on_view_mode_changed)
        row2.addWidget(self._view_toggle, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        rh_layout.addLayout(row2)
        rp_layout.addWidget(reader_head)
        rp_layout.addWidget(_HairlineDivider(reader_page))

        self._reader_edit = QPlainTextEdit(reader_page)
        self._reader_edit.setFrameShape(QPlainTextEdit.Shape.NoFrame)
        self._reader_edit.setReadOnly(True)
        self._reader_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._reader_edit.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._reader_edit.setFont(_clean_font(10.2))
        self._reader_edit.document().setDocumentMargin(0.0)
        self._reader_edit.setViewportMargins(24, 18, 24, 18)
        rp_layout.addWidget(self._reader_edit, 1)

        self._reader_stack.addWidget(reader_page)

        # Page 1: empty / no-match state
        empty_page = QWidget(self._reader_stack)
        ep_layout = QVBoxLayout(empty_page)
        ep_layout.setContentsMargins(32, 32, 32, 32)
        ep_layout.setSpacing(8)
        ep_layout.addStretch(1)

        self._empty_title_label = QLabel("No dictations yet", empty_page)
        self._empty_title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_title_label.setFont(_clean_font(11.5, QFont.Weight.DemiBold))
        self._empty_title_label.setStyleSheet(f"color: {_PREVIEW_TEXT}; background: transparent; border: none;")
        ep_layout.addWidget(self._empty_title_label)

        self._empty_desc_label = QLabel(
            "Start dictating with your hotkey and transcripts will show up here.",
            empty_page,
        )
        self._empty_desc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_desc_label.setWordWrap(True)
        self._empty_desc_label.setFont(_clean_font(9.2))
        self._empty_desc_label.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
        ep_layout.addWidget(self._empty_desc_label)

        clear_row = QHBoxLayout()
        clear_row.setContentsMargins(0, 8, 0, 0)
        clear_row.addStretch(1)
        self._clear_search_btn = _VectorPillButton(
            "Clear Search", primary=False, height=28, font_pt=8.8, parent=empty_page
        )
        self._clear_search_btn.clicked.connect(self._clear_search)
        self._clear_search_btn.setVisible(False)
        clear_row.addWidget(self._clear_search_btn)
        clear_row.addStretch(1)
        ep_layout.addLayout(clear_row)

        ep_layout.addStretch(1)
        self._reader_stack.addWidget(empty_page)

        rc_layout.addWidget(self._reader_stack, 1)

        self._splitter.setSizes([320, 620])
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)

    def _setup_shortcuts(self) -> None:
        self._find_shortcut = QShortcut(QKeySequence("Ctrl+F"), self)
        self._find_shortcut.activated.connect(self._search_input.focus_and_select)

        self._copy_shortcut = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self._copy_shortcut.activated.connect(self._copy_current)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self._search_input.text():
            self._clear_search()
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_search_text_changed(self, _text: str) -> None:
        self._search_timer.start()

    def _clear_search(self) -> None:
        self._search_timer.stop()
        self._search_input.clear()
        self._apply_filter()

    def _update_count_label(self, query: str) -> None:
        shown = len(self._entries)
        total = self._total_count
        if query:
            self._count_label.setText(f"{shown} of {total} matching")
        elif total == 1:
            self._count_label.setText("1 transcript")
        else:
            self._count_label.setText(f"{total} transcripts")

    def reload(self) -> None:
        """Reload entries from storage while keeping any active search query."""
        self._search_timer.stop()
        self._apply_filter()

    def _apply_filter(self, *, preferred_entry_id: int | None = None, preferred_row: int | None = None) -> None:
        query = self._search_input.text().strip()
        self._total_count = self._store.count_entries()
        self._entries = self._store.search_entries(query, limit=_HISTORY_FETCH_LIMIT)
        self._update_count_label(query)
        self._clear_all_btn.setEnabled(self._total_count > 0)

        self._delegate.set_hovered_row(-1)
        self._model.set_entries(self._entries)

        if not self._entries:
            self._active_entry = None
            self._list_stack.setCurrentIndex(1)
            self._reader_stack.setCurrentIndex(1)
            self._copy_btn.setEnabled(False)
            self._delete_btn.setEnabled(False)
            if query:
                self._list_empty_label.setText("No matching transcripts")
                self._empty_title_label.setText("No matches found")
                self._empty_desc_label.setText(f'Nothing in your history matched "{query}".')
                self._clear_search_btn.setVisible(True)
            else:
                self._list_empty_label.setText("No recordings yet")
                self._empty_title_label.setText("No dictations yet")
                self._empty_desc_label.setText(
                    "Start dictating with your hotkey and transcripts will show up here."
                )
                self._clear_search_btn.setVisible(False)
            return

        self._list_stack.setCurrentIndex(0)
        self._reader_stack.setCurrentIndex(0)
        self._copy_btn.setEnabled(True)
        self._delete_btn.setEnabled(True)

        target_row = -1
        if preferred_entry_id is not None:
            target_row = self._model.row_for_entry_id(preferred_entry_id)
        if target_row < 0 and preferred_row is not None:
            target_row = self._model.nearest_entry_row(preferred_row)
        if target_row < 0:
            target_row = self._model.first_entry_row()

        if target_row >= 0:
            idx = self._model.index(target_row, 0)
            self._list.selectionModel().setCurrentIndex(
                idx,
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )
            self._render_entry(self._model.entry_at(target_row))

    def _on_current_row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if not current.isValid():
            return
        entry = self._model.entry_at(current.row())
        if entry is not None:
            self._render_entry(entry)

    def _on_view_mode_changed(self, index: int) -> None:
        self._view_mode = "raw" if index == 1 else "cleaned"
        if self._active_entry is not None:
            self._render_entry_text(self._active_entry)

    def _active_text(self, entry: TranscriptEntry) -> str:
        if self._view_mode == "raw":
            return entry.raw_text
        return entry.cleaned_text or entry.raw_text

    def _render_entry(self, entry: TranscriptEntry | None) -> None:
        self._active_entry = entry
        if entry is None:
            return
        dt = parse_entry_datetime(entry.created_at)
        self._detail_time_label.setText(format_detail_timestamp(dt))
        self._render_entry_text(entry)

    def _render_entry_text(self, entry: TranscriptEntry) -> None:
        text = self._active_text(entry)
        dest = format_destination_label(entry.target_app, entry.target_label)
        self._detail_meta_label.setText(
            f"{format_duration(entry.duration_s)}  \u00b7  {format_word_count(text)}  \u00b7  {dest}"
        )
        self._reader_edit.blockSignals(True)
        self._reader_edit.setPlainText(text)
        cursor = QTextCursor(self._reader_edit.document())
        cursor.select(QTextCursor.SelectionType.Document)
        fmt = QTextBlockFormat()
        fmt.setLineHeight(152.0, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        fmt.setBottomMargin(6.0)
        cursor.mergeBlockFormat(fmt)
        self._reader_edit.moveCursor(QTextCursor.MoveOperation.Start)
        self._reader_edit.verticalScrollBar().setValue(0)
        self._reader_edit.blockSignals(False)

    def _current_entry(self) -> TranscriptEntry | None:
        if self._active_entry is not None:
            return self._active_entry
        idx = self._list.currentIndex()
        if idx.isValid():
            return self._model.entry_at(idx.row())
        return None

    def _copy_current(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        write_clipboard_text(self._active_text(entry))
        self._copy_btn.flash_label("Copied \u2713", duration_ms=1100)

    def _delete_current(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        current_row = self._list.currentIndex().row()
        self._store.delete_entry(entry.id)
        self._apply_filter(preferred_row=current_row)

    def _clear_all(self) -> None:
        if self._total_count <= 0:
            return
        reply = QMessageBox.question(
            self,
            "Clear History",
            "Delete all saved transcripts from local history?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._store.clear_all()
            self._search_timer.stop()
            self._search_input.clear()
            self._apply_filter()
