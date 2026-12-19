"""SQLite transcript history storage for P-Tater."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from ptater.config import get_app_data_dir


@dataclass(frozen=True)
class TranscriptEntry:
    id: int
    created_at: str
    duration_s: float
    target_app: str
    target_label: str
    mode: str
    raw_text: str
    cleaned_text: str
    guardrail_notes: str


class HistoryStore:
    """Lightweight SQLite store for dictation history."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (get_app_data_dir() / "history.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transcripts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    duration_s REAL NOT NULL,
                    target_app TEXT NOT NULL,
                    target_label TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    guardrail_notes TEXT NOT NULL
                )
                """
            )

    def add_entry(
        self,
        *,
        duration_s: float,
        target_app: str,
        target_label: str,
        mode: str,
        raw_text: str,
        cleaned_text: str,
        guardrail_notes: str = "",
        created_at: str | None = None,
    ) -> int:
        ts = created_at or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO transcripts (
                    created_at, duration_s, target_app, target_label,
                    mode, raw_text, cleaned_text, guardrail_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    float(duration_s),
                    target_app,
                    target_label,
                    mode,
                    raw_text,
                    cleaned_text,
                    guardrail_notes,
                ),
            )
            return int(cur.lastrowid)

    def list_recent(self, limit: int = 100) -> list[TranscriptEntry]:
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                """
                SELECT id, created_at, duration_s, target_app, target_label,
                       mode, raw_text, cleaned_text, guardrail_notes
                FROM transcripts
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [TranscriptEntry(**dict(row)) for row in rows]

    def count_entries(self) -> int:
        with closing(self._connect()) as conn, conn:
            row = conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()
        return int(row[0]) if row else 0

    def search_entries(self, query: str = "", limit: int = 500) -> list[TranscriptEntry]:
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return self.list_recent(limit=limit)
        escaped = (
            cleaned_query
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                """
                SELECT id, created_at, duration_s, target_app, target_label,
                       mode, raw_text, cleaned_text, guardrail_notes
                FROM transcripts
                WHERE cleaned_text LIKE ? ESCAPE '\\'
                   OR raw_text LIKE ? ESCAPE '\\'
                   OR target_app LIKE ? ESCAPE '\\'
                   OR target_label LIKE ? ESCAPE '\\'
                ORDER BY id DESC
                LIMIT ?
                """,
                (pattern, pattern, pattern, pattern, int(limit)),
            ).fetchall()
        return [TranscriptEntry(**dict(row)) for row in rows]

    def delete_entry(self, entry_id: int) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM transcripts WHERE id = ?", (int(entry_id),))

    def clear_all(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM transcripts")
