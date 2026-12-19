"""Persistent newline-delimited JSON metrics for dictation processing inspection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading

from ptater.config import get_app_data_dir

_LOG = logging.getLogger("ptater")
_DEFAULT_MAX_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class DictationMetrics:
    ts: str = ""
    duration_s: float = 0.0
    raw_words: int = 0
    clean_words: int = 0
    mode: str = ""
    asr_engine: str = ""
    asr_model: str = ""
    asr_device: str = ""
    live_preview: bool = False
    cleanup_tier: str = ""
    cleanup_model: str = ""
    llama_fast_flags: bool = False
    asr_join_ms: float = 0.0
    asr_tail_ms: float = 0.0
    asr_total_ms: float = 0.0
    asr_used_full_audio: bool = False
    rolling_blocks: int = 0
    rolling_join_ms: float = 0.0
    tail_words: int = 0
    cleanup_tail_ms: float = 0.0
    reconcile_ran: bool = False
    reconcile_reason: str = ""
    reconcile_ms: float = 0.0
    cleanup_retries: int = 0
    cleanup_total_ms: float = 0.0
    llama_calls: int = 0
    llama_prompt_tokens: int = 0
    llama_cached_tokens: int = 0
    llama_predicted_tokens: int = 0
    llama_prompt_ms: float = 0.0
    llama_predicted_ms: float = 0.0
    llama_tok_per_s: float = 0.0
    delivery_ms: float = 0.0
    total_stop_to_paste_ms: float = 0.0
    guardrail_notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def get_default_metrics_path() -> Path:
    """Return the default path for persistent dictation metrics."""
    return get_app_data_dir() / "metrics.jsonl"


def format_metrics_log_line(m: DictationMetrics) -> str:
    """Format a concise single-line summary for ptater.log."""
    rec_part = f"reconcile={m.reconcile_ms:.0f}ms({m.reconcile_reason})" if m.reconcile_ran else "reconcile=skip"
    return (
        f"Metrics: dur={m.duration_s:.1f}s words={m.raw_words}->{m.clean_words} "
        f"asr={m.asr_engine}/{m.asr_device}({m.asr_total_ms:.0f}ms,tail={m.asr_tail_ms:.0f}ms,full={int(m.asr_used_full_audio)}) "
        f"cleanup={m.cleanup_tier}/fast={int(m.llama_fast_flags)}({m.cleanup_total_ms:.0f}ms,blocks={m.rolling_blocks},"
        f"tail_w={m.tail_words},tail={m.cleanup_tail_ms:.0f}ms,{rec_part},retries={m.cleanup_retries},"
        f"tok/s={m.llama_tok_per_s:.1f},cache={m.llama_cached_tokens}/{m.llama_prompt_tokens + m.llama_cached_tokens}) "
        f"deliver={m.delivery_ms:.0f}ms total={m.total_stop_to_paste_ms:.0f}ms"
    )


class MetricsStore:
    """Thread-safe JSONL writer with simple size-based rotation."""

    def __init__(self, path: Path | None = None, *, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self.path = path or get_default_metrics_path()
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()

    def record(self, metrics: DictationMetrics) -> None:
        data = metrics.to_dict()
        if not data.get("ts"):
            data["ts"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
        line = json.dumps(data, separators=(",", ":")) + "\n"
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.is_file() and self.path.stat().st_size >= self.max_bytes:
                    backup = self.path.with_name(self.path.name + ".1")
                    os.replace(self.path, backup)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError as exc:
                _LOG.warning("Failed to record metrics: %s", exc)


_DEFAULT_STORE: MetricsStore | None = None
_DEFAULT_STORE_LOCK = threading.Lock()


def record_dictation_metrics(metrics: DictationMetrics, *, path: Path | None = None) -> None:
    """Append a DictationMetrics record and emit a concise info log line."""
    global _DEFAULT_STORE
    if path is not None:
        MetricsStore(path).record(metrics)
    else:
        with _DEFAULT_STORE_LOCK:
            if _DEFAULT_STORE is None or _DEFAULT_STORE.path != get_default_metrics_path():
                _DEFAULT_STORE = MetricsStore()
            store = _DEFAULT_STORE
        store.record(metrics)
    _LOG.info("%s", format_metrics_log_line(metrics))
