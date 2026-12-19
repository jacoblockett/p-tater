"""Persistent local contextual glossary store for learned proper terms and hints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import threading

from ptater.config import get_app_data_dir

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "so", "if", "of", "to", "in", "on", "at",
        "for", "with", "by", "as", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "have", "has", "had", "it", "its", "that", "this",
        "not", "no", "we", "you", "they", "i", "he", "she", "there", "here", "than",
        "then", "just", "very", "too", "also", "us", "will", "would", "can", "could",
        "should", "what", "which", "who", "when", "where", "why", "how", "yes", "yeah",
        "okay", "ok", "sure", "button", "modal", "tooltip", "chat", "text", "box", "input",
        "page", "link", "list", "menu", "icon", "icons", "note", "notes", "reply", "send",
        "window", "panel", "drawer", "border", "handle", "width", "height", "cursor",
        "padding", "widget", "admin", "post", "thread", "message", "user", "users",
    }
)


@dataclass(frozen=True)
class GlossaryEntry:
    term: str
    hint: str
    hits: int = 1
    updated_at: str = ""


def get_default_glossary_path() -> Path:
    return get_app_data_dir() / "glossary.json"


def _norm_key(term: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (term or "").lower())


def _is_valid_entry(term: str, hint: str) -> bool:
    t = " ".join((term or "").split()).strip()
    h = " ".join((hint or "").split()).strip()
    if len(t) < 2 or len(t) > 48:
        return False
    if len(t.split()) > 4:
        return False
    letters = re.findall(r"[A-Za-z]", t)
    if len(letters) < 2:
        return False
    if t.lower() in _STOP_WORDS:
        return False
    if len(h) < 3 or len(h) > 80:
        return False
    return True


class ContextualGlossaryStore:
    """Thread-safe atomic JSON store for automatically learned contextual terms."""

    def __init__(self, path: Path | None = None, *, max_entries: int = 200) -> None:
        self.path = path or get_default_glossary_path()
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: dict[str, GlossaryEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        items = raw.get("entries") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        if not isinstance(items, list):
            return
        loaded: dict[str, GlossaryEntry] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            term = " ".join(str(item.get("term") or "").split()).strip()
            hint = " ".join(str(item.get("hint") or "").split()).strip()
            if not _is_valid_entry(term, hint):
                continue
            key = _norm_key(term)
            if not key:
                continue
            try:
                hits = max(1, int(item.get("hits") or 1))
            except (TypeError, ValueError):
                hits = 1
            updated_at = str(item.get("updated_at") or "").strip()
            loaded[key] = GlossaryEntry(term=term, hint=hint, hits=hits, updated_at=updated_at)
        self._entries = loaded

    def _save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ordered = self._sorted_unlocked()
        payload = json.dumps({"entries": [asdict(e) for e in ordered]}, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=".tmp_glossary_",
                suffix=".json",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(payload)
                fh.flush()
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def _sorted_unlocked(self) -> list[GlossaryEntry]:
        return sorted(
            self._entries.values(),
            key=lambda e: (e.hits, e.updated_at),
            reverse=True,
        )

    def list_entries(self) -> list[GlossaryEntry]:
        with self._lock:
            return self._sorted_unlocked()

    def upsert(self, term: str, hint: str) -> bool:
        t = " ".join(str(term or "").split()).strip()
        h = " ".join(str(hint or "").split()).strip()
        if not _is_valid_entry(t, h):
            return False
        key = _norm_key(t)
        if not key:
            return False
        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with self._lock:
            existing = self._entries.get(key)
            hits = (existing.hits + 1) if existing is not None else 1
            self._entries[key] = GlossaryEntry(term=t, hint=h, hits=hits, updated_at=now_iso)
            if len(self._entries) > self.max_entries:
                keep = self._sorted_unlocked()[: self.max_entries]
                self._entries = {_norm_key(e.term): e for e in keep if _norm_key(e.term)}
            self._save_unlocked()
            return True

    def remove(self, term: str) -> bool:
        key = _norm_key(term)
        if not key:
            return False
        with self._lock:
            if key not in self._entries:
                return False
            del self._entries[key]
            self._save_unlocked()
            return True

    def as_prompt_entries(self, limit: int = 40) -> list[str]:
        with self._lock:
            return [f"{e.term} ({e.hint})" for e in self._sorted_unlocked()[: max(0, int(limit))]]
