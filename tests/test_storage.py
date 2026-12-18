"""Unit tests for AppConfig persistence and SQLite HistoryStore."""

from ptater.config import AppConfig, load_config, save_config
from ptater.storage import HistoryStore


def test_config_roundtrip(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(hotkey_key="ralt", double_tap_ms=420, cleanup_enabled=False, idle_unload_minutes=5)
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.hotkey_key == "ralt"
    assert loaded.double_tap_ms == 420
    assert loaded.cleanup_enabled is False
    assert loaded.idle_unload_minutes == 5


def test_config_defaults_and_ignores_legacy_keys(tmp_path):
    defaults = AppConfig()
    assert defaults.preload_whisper is False
    assert defaults.idle_unload_minutes == 5
    assert defaults.hide_live_transcription is False
    assert defaults.gpu_context_cleanup is True

    legacy_path = tmp_path / "legacy_config.json"
    legacy_path.write_text(
        '{"hotkey_key": "rctrl", "cleanup_model": "Qwen/Qwen3-4B-Instruct-2507", "preload_cleaner": true}',
        encoding="utf-8",
    )
    loaded = load_config(legacy_path)
    assert loaded.hotkey_key == "rctrl"


def test_history_store_crud(tmp_path):
    db_path = tmp_path / "history.db"
    store = HistoryStore(db_path)
    row_id = store.add_entry(
        duration_s=12.4,
        target_app="Antigravity",
        target_label="Chat input in Antigravity",
        mode="cleaned",
        raw_text="um hello world",
        cleaned_text="Hello world.",
        guardrail_notes="",
    )
    items = store.list_recent()
    assert len(items) == 1
    assert items[0].id == row_id
    assert items[0].target_label == "Chat input in Antigravity"
    assert items[0].cleaned_text == "Hello world."

    store.delete_entry(row_id)
    assert store.list_recent() == []


def test_storage_closes_connections_uses_wal_and_config_atomic_validation(tmp_path):
    import sqlite3

    db_path = tmp_path / "wal_history.db"
    store = HistoryStore(db_path)
    store.add_entry(
        duration_s=2.0,
        target_app="Notepad",
        target_label="notes.txt",
        mode="cleaned",
        raw_text="hello",
        cleaned_text="Hello.",
    )
    assert len(store.list_recent()) == 1
    store.clear_all()
    assert store.list_recent() == []

    # Verify WAL mode was applied and DB is not locked by unclosed handles
    with sqlite3.connect(str(db_path)) as check_conn:
        mode = check_conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

    # Config atomic write leaves zero temp files and clamps corrupt/extreme numeric values
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(double_tap_ms=410), cfg_path)
    assert [p.name for p in tmp_path.glob(".tmp_config_*")] == []

    cfg_path.write_text(
        '{"double_tap_ms": "bogus", "pause_threshold_s": 2.5, "long_pause_threshold_s": 1.0, "idle_unload_minutes": true}',
        encoding="utf-8",
    )
    clamped = load_config(cfg_path)
    assert clamped.double_tap_ms == 380
    assert clamped.pause_threshold_s == 2.5
    assert clamped.long_pause_threshold_s >= 2.6
    assert clamped.idle_unload_minutes == 5
