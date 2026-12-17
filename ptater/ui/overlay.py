"""Non-focus-stealing floating dictation pill and delivery prompt overlay."""

from __future__ import annotations

import ctypes
from pathlib import Path

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class _MicMeterWidget(QWidget):
    """Compact 5-bar real-time microphone level visualizer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = 0.0
        self.setFixedSize(28, 16)

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bar_w = 3
        gap = 3
        weights = (0.45, 0.75, 1.0, 0.8, 0.5)
        for i, w in enumerate(weights):
            h = max(3, int(round(3 + (self.height() - 4) * self._level * w)))
            x = i * (bar_w + gap)
            y = (self.height() - h) // 2
            color = QColor("#FFFFFF") if self._level > 0.08 else QColor("#5A6070")
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(QRectF(x, y, bar_w, h), 1.5, 1.5)


class FloatingOverlay(QWidget):
    """Always-on-top floating pill that never steals OS keyboard focus."""

    stop_requested = Signal()
    cancel_requested = Signal()
    paste_original_requested = Signal()
    paste_current_requested = Signal()
    copy_requested = Signal()
    dismiss_requested = Signal()
    position_changed = Signal(int, int)

    def __init__(self, icon_path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._drag_offset: QPoint | None = None
        self._drawer_open = False
        self._state = "hidden"
        self._pulse_on = True

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(450)
        self._pulse_timer.timeout.connect(self._toggle_pulse)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self.hide)

        self._build_ui(icon_path)
        self.setFixedWidth(500)

    def _build_ui(self, icon_path: Path | None) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        self._card = QFrame(self)
        self._card.setObjectName("Card")
        self._card.setStyleSheet(
            """
            #Card {
                background-color: rgba(14, 15, 18, 242);
                border: 1px solid #2A2E38;
                border-radius: 14px;
            }
            QLabel {
                color: #F4F5F7;
                background: transparent;
            }
            QPushButton {
                background-color: #20242C;
                color: #FFFFFF;
                border: 1px solid #323744;
                border-radius: 7px;
                padding: 4px 9px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #2C313C;
                border-color: #4A5162;
            }
            QPushButton#PrimaryBtn {
                background-color: #FFFFFF;
                color: #000000;
                border: 1px solid #FFFFFF;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #E4E6EB;
            }
            QPushButton#DangerBtn {
                background-color: #2B171A;
                color: #FF8A93;
                border: 1px solid #59262D;
            }
            QPushButton#DangerBtn:hover {
                background-color: #3D1E23;
            }
            QPlainTextEdit {
                background-color: #090A0D;
                color: #E5E7EB;
                border: 1px solid #252932;
                border-radius: 8px;
                padding: 6px;
                font-size: 12px;
            }
            """
        )
        outer.addWidget(self._card)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(12, 9, 12, 9)
        card_layout.setSpacing(8)

        # Top pill row (always visible when open)
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        card_layout.addLayout(top_row)

        self._logo_label = QLabel(self._card)
        self._logo_label.setFixedSize(20, 20)
        if icon_path and icon_path.is_file():
            pix = QPixmap(str(icon_path)).scaled(
                20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self._logo_label.setPixmap(pix)
        top_row.addWidget(self._logo_label)

        self._dot_label = QLabel("●", self._card)
        self._dot_label.setFixedWidth(12)
        self._dot_label.setStyleSheet("color: #EF4444; font-size: 13px;")
        top_row.addWidget(self._dot_label)

        self._mic_meter = _MicMeterWidget(self._card)
        top_row.addWidget(self._mic_meter)

        self._timer_label = QLabel("00:00", self._card)
        self._timer_label.setStyleSheet("color: #9CA3AF; font-family: Consolas, monospace; font-size: 12px;")
        top_row.addWidget(self._timer_label)

        self._ticker_label = QLabel("Listening...", self._card)
        self._ticker_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._ticker_label.setStyleSheet("color: #FFFFFF; font-size: 13px;")
        self._ticker_label.setFont(QFont("Segoe UI", 10))
        top_row.addWidget(self._ticker_label, 1)

        self._drawer_btn = QPushButton("▾", self._card)
        self._drawer_btn.setFixedWidth(28)
        self._drawer_btn.setToolTip("Show full untouched raw transcript")
        self._drawer_btn.clicked.connect(self._toggle_drawer)
        top_row.addWidget(self._drawer_btn)

        self._stop_btn = QPushButton("Done", self._card)
        self._stop_btn.setObjectName("PrimaryBtn")
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        top_row.addWidget(self._stop_btn)

        self._cancel_btn = QPushButton("✕", self._card)
        self._cancel_btn.setObjectName("DangerBtn")
        self._cancel_btn.setFixedWidth(28)
        self._cancel_btn.setToolTip("Cancel recording")
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        top_row.addWidget(self._cancel_btn)

        # Expandable raw transcript drawer
        self._raw_drawer = QPlainTextEdit(self._card)
        self._raw_drawer.setReadOnly(True)
        self._raw_drawer.setMaximumHeight(140)
        self._raw_drawer.setMinimumHeight(88)
        self._raw_drawer.setPlaceholderText("Full raw speech will stream here untouched...")
        self._raw_drawer.setVisible(False)
        card_layout.addWidget(self._raw_drawer)

        # Smart delivery confirmation panel
        self._confirm_box = QWidget(self._card)
        confirm_layout = QVBoxLayout(self._confirm_box)
        confirm_layout.setContentsMargins(0, 2, 0, 0)
        confirm_layout.setSpacing(6)

        self._confirm_header = QLabel(self._confirm_box)
        self._confirm_header.setWordWrap(True)
        self._confirm_header.setStyleSheet("color: #FCD34D; font-size: 12px; font-weight: 600;")
        confirm_layout.addWidget(self._confirm_header)

        self._confirm_preview = QPlainTextEdit(self._confirm_box)
        self._confirm_preview.setReadOnly(True)
        self._confirm_preview.setMaximumHeight(130)
        self._confirm_preview.setMinimumHeight(74)
        confirm_layout.addWidget(self._confirm_preview)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        confirm_layout.addLayout(btn_row)

        self._paste_orig_btn = QPushButton("Paste to original", self._confirm_box)
        self._paste_orig_btn.setObjectName("PrimaryBtn")
        self._paste_orig_btn.clicked.connect(self.paste_original_requested.emit)
        btn_row.addWidget(self._paste_orig_btn)

        self._paste_curr_btn = QPushButton("Paste here", self._confirm_box)
        self._paste_curr_btn.clicked.connect(self.paste_current_requested.emit)
        btn_row.addWidget(self._paste_curr_btn)

        self._copy_btn = QPushButton("Copy", self._confirm_box)
        self._copy_btn.clicked.connect(self.copy_requested.emit)
        btn_row.addWidget(self._copy_btn)

        self._dismiss_btn = QPushButton("Dismiss", self._confirm_box)
        self._dismiss_btn.clicked.connect(self.dismiss_requested.emit)
        btn_row.addWidget(self._dismiss_btn)

        self._confirm_box.setVisible(False)
        card_layout.addWidget(self._confirm_box)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_no_activate_style()

    def _apply_no_activate_style(self) -> None:
        try:
            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOOLWINDOW = 0x00000080
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        except Exception:
            pass

    def _toggle_pulse(self) -> None:
        self._pulse_on = not self._pulse_on
        if self._state == "listening":
            color = "#EF4444" if self._pulse_on else "#6B1D1D"
            self._dot_label.setStyleSheet(f"color: {color}; font-size: 13px;")

    def _toggle_drawer(self) -> None:
        self._drawer_open = not self._drawer_open
        self._raw_drawer.setVisible(self._drawer_open)
        self._drawer_btn.setText("▴" if self._drawer_open else "▾")
        self.adjustSize()

    def position_default(self, saved_pos: list[int] | None) -> None:
        if saved_pos and len(saved_pos) == 2:
            self.move(int(saved_pos[0]), int(saved_pos[1]))
            return
        screen = self.screen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + geo.height() - 120
            self.move(x, y)

    def show_listening(self, saved_pos: list[int] | None = None) -> None:
        self._flash_timer.stop()
        self._state = "listening"
        self._dot_label.setStyleSheet("color: #EF4444; font-size: 13px;")
        self._mic_meter.setVisible(True)
        self._mic_meter.set_level(0.0)
        self._timer_label.setVisible(True)
        self._timer_label.setText("00:00")
        self._ticker_label.setText("Listening...")
        self._raw_drawer.clear()
        self._drawer_open = False
        self._raw_drawer.setVisible(False)
        self._drawer_btn.setVisible(True)
        self._drawer_btn.setText("▾")
        self._stop_btn.setVisible(True)
        self._cancel_btn.setVisible(True)
        self._confirm_box.setVisible(False)
        self.adjustSize()
        self.position_default(saved_pos)
        self.show()
        self._pulse_timer.start()

    def update_live_audio(self, level: float, elapsed_s: float) -> None:
        if self._state != "listening":
            return
        self._mic_meter.set_level(level)
        mins = int(elapsed_s) // 60
        secs = int(elapsed_s) % 60
        self._timer_label.setText(f"{mins:02d}:{secs:02d}")

    def update_live_transcript(self, full_raw: str, ticker_tail: str) -> None:
        if self._state != "listening":
            return
        if ticker_tail:
            self._ticker_label.setText(ticker_tail)
        self._raw_drawer.setPlainText(full_raw)
        sb = self._raw_drawer.verticalScrollBar()
        sb.setValue(sb.maximum())

    def show_processing(self, label: str = "Cleaning verbatim...") -> None:
        self._pulse_timer.stop()
        self._state = "processing"
        self._dot_label.setStyleSheet("color: #F59E0B; font-size: 13px;")
        self._mic_meter.setVisible(False)
        self._ticker_label.setText(label)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._confirm_box.setVisible(False)
        self.adjustSize()
        self.show()

    def show_confirm_delivery(
        self,
        *,
        final_text: str,
        original_label: str,
        original_alive: bool,
        current_label: str,
    ) -> None:
        self._pulse_timer.stop()
        self._state = "confirm"
        self._dot_label.setStyleSheet("color: #FFFFFF; font-size: 13px;")
        self._mic_meter.setVisible(False)
        self._drawer_btn.setVisible(False)
        self._raw_drawer.setVisible(False)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)

        if original_alive:
            self._ticker_label.setText("Focus moved. Choose paste target:")
            self._confirm_header.setText(f'Original input: "{original_label}"')
            self._paste_orig_btn.setText("Paste to original")
            self._paste_orig_btn.setVisible(True)
        else:
            self._ticker_label.setText("Original target was closed:")
            self._confirm_header.setText(f'"{original_label}" is no longer available.')
            self._paste_orig_btn.setVisible(False)

        short_curr = current_label if len(current_label) <= 24 else current_label[:21].rstrip() + "..."
        self._paste_curr_btn.setText(f"Paste here ({short_curr})")
        self._confirm_preview.setPlainText(final_text)
        self._confirm_box.setVisible(True)
        self.adjustSize()
        self.show()

    def show_status_flash(self, message: str, duration_ms: int = 950) -> None:
        self._pulse_timer.stop()
        self._state = "flash"
        self._dot_label.setStyleSheet("color: #22C55E; font-size: 13px;")
        self._mic_meter.setVisible(False)
        self._timer_label.setVisible(False)
        self._drawer_btn.setVisible(False)
        self._raw_drawer.setVisible(False)
        self._stop_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._confirm_box.setVisible(False)
        self._ticker_label.setText(message)
        self.adjustSize()
        self.show()
        self._flash_timer.start(duration_ms)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            pos = self.pos()
            self.position_changed.emit(pos.x(), pos.y())
            event.accept()
