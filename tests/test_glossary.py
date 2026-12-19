from __future__ import annotations

from pathlib import Path

from ptater.glossary import ContextualGlossaryStore


def test_glossary_atomic_save_load_and_upsert_hits(tmp_path: Path) -> None:
    path = tmp_path / "glossary.json"
    store = ContextualGlossaryStore(path)

    assert store.list_entries() == []
    assert store.upsert("Votlin", "user's software project") is True
    assert store.upsert("votlin", "user's main software project") is True
    assert store.upsert("Lucide", "icon library") is True

    entries = store.list_entries()
    assert len(entries) == 2
    assert entries[0].term == "votlin"
    assert entries[0].hits == 2
    assert entries[0].hint == "user's main software project"

    reloaded = ContextualGlossaryStore(path)
    prompt_entries = reloaded.as_prompt_entries()
    assert prompt_entries[0] == "votlin (user's main software project)"
    assert prompt_entries[1] == "Lucide (icon library)"
    assert reloaded.remove("VOTLIN") is True
    assert reloaded.remove("missing") is False
    assert [e.term for e in ContextualGlossaryStore(path).list_entries()] == ["Lucide"]


def test_glossary_validation_and_corrupt_fallback(tmp_path: Path) -> None:
    path = tmp_path / "glossary.json"
    path.write_text("{not valid json", encoding="utf-8")

    store = ContextualGlossaryStore(path, max_entries=2)
    assert store.list_entries() == []

    assert store.upsert("", "valid hint") is False
    assert store.upsert("a", "valid hint") is False
    assert store.upsert("button", "ui control") is False
    assert store.upsert("tooltip", "hover popup") is False
    assert store.upsert("icon", "ui symbol") is False
    assert store.upsert("12345", "order number") is False
    assert store.upsert("one two three four five", "too many words") is False
    assert store.upsert("Votlin", "hi") is False
    assert store.upsert("Votlin", "x" * 81) is False

    assert store.upsert("Alpha", "first product") is True
    assert store.upsert("Alpha", "first product") is True
    assert store.upsert("Beta", "second product") is True
    assert store.upsert("Gamma", "third product") is True

    entries = store.list_entries()
    assert len(entries) == 2
    assert entries[0].term == "Alpha"
