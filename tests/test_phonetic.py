from __future__ import annotations

from ptater.asr_worker import _decode_words, _encode_words
from ptater.phonetic import phonetic_similarity, retrieve_phonetic_candidates
from ptater.transcriber import WordSpan, merge_parakeet_tokens


def test_phonetic_similarity_accepts_soundalikes_and_rejects_unrelated_acronyms() -> None:
    assert phonetic_similarity("spell kit", "SvelteKit") >= 0.78
    assert phonetic_similarity("spell kits", "SvelteKit") >= 0.78
    assert phonetic_similarity("spell kit", "SDK") < 0.50
    assert phonetic_similarity("spell", "SQL") < 0.50
    assert phonetic_similarity("iGATIC", "igotit") >= 0.74
    assert phonetic_similarity("lucid", "Lucide") >= 0.90
    assert phonetic_similarity("violin", "Votlin") >= 0.76
    assert phonetic_similarity("cashy os", "CachyOS") >= 0.88
    assert phonetic_similarity("pie side six", "PySide6") >= 0.85


def test_retrieve_phonetic_candidates_strictly_user_derived_and_blocks_false_positives() -> None:
    rec72 = (
        "We're using spell kits for the frontend and looking at the iGATIC graph "
        "while building our database."
    )
    # Without user-derived glossary/context/session terms, nothing hardcoded fires.
    assert retrieve_phonetic_candidates(rec72) == []

    # Real regressions: ordinary prose must NEVER pull in PyTorch, OpenAI, or WebGPU.
    assert retrieve_phonetic_candidates(
        "if this actually fails or succeeds again with this patch"
    ) == []
    assert retrieve_phonetic_candidates(
        "I opened the web app and checked the message"
    ) == []

    # Even when a user adds PyTorch or OpenAI to their own glossary, single common
    # words like "patch" or "opened" must NOT match them.
    user_ai_vocab = ["PyTorch (ML framework)", "OpenAI (AI lab)"]
    assert retrieve_phonetic_candidates(
        "if this actually fails or succeeds again with this patch",
        vocabulary=user_ai_vocab,
    ) == []
    assert retrieve_phonetic_candidates(
        "I opened the window to check the status.",
        vocabulary=user_ai_vocab,
    ) == []

    # User-derived glossary terms match multi-word phonetic mishears and garbled tokens.
    cands72_gloss = retrieve_phonetic_candidates(
        rec72,
        vocabulary=["igotit (project graph tool)", "SvelteKit (web framework)"],
    )
    terms72_gloss = [c.term for c in cands72_gloss]
    assert "igotit" in terms72_gloss
    assert "SvelteKit" in terms72_gloss
    assert "SDK" not in terms72_gloss

    rec75 = "I'm not very familiar with the spell kit yet and why are we using the go backend?"
    cands75 = retrieve_phonetic_candidates(rec75, vocabulary=["SvelteKit (web framework)"])
    assert any(c.term == "SvelteKit" for c in cands75)
    assert not any(c.term == "SDK" for c in cands75)

    # Normal-looking single-word glossary look-alikes must NOT emit forced -> arrows.
    v_cands = retrieve_phonetic_candidates(
        "She checked the violin repo and deployed violation to staging.",
        vocabulary=["Votlin (user's software project)"],
    )
    assert not any(c.term == "Votlin" for c in v_cands)

    # Active window context still works for distinctive terms while ignoring ordinary words.
    from ptater.targeting import DictationContext

    assert retrieve_phonetic_candidates(
        "the message",
        context=DictationContext(window_title="Message input"),
    ) == []

    normal = "Let's meet tomorrow morning after breakfast to talk about the weekend trip."
    assert retrieve_phonetic_candidates(normal) == []


def test_low_confidence_bonus_and_word_confidence_propagation() -> None:
    # Low acoustic confidence allows matching user-provided glossary terms cleanly.
    low_words = [
        WordSpan("with", 0.0, 0.2, confidence=0.98),
        WordSpan("svelt", 0.2, 0.5, confidence=0.41),
        WordSpan("kids", 0.5, 0.8, confidence=0.48),
    ]
    cands = retrieve_phonetic_candidates(
        "with svelt kids",
        words=low_words,
        vocabulary=["SvelteKit (web framework)"],
    )
    assert any(c.term == "SvelteKit" for c in cands)

    # Parakeet token merging propagates minimum subword probability per word.
    merged = merge_parakeet_tokens(
        [" spell", " kit", "s"],
        [0.10, 0.35, 0.55],
        [0.34, 0.54, 0.70],
        logprobs=[-0.02, -0.10, -0.90],
        time_offset_s=1.0,
    )
    assert len(merged) == 2
    assert merged[0].text == "spell"
    assert merged[0].confidence is not None and merged[0].confidence > 0.95
    assert merged[1].text == "kits"
    assert merged[1].confidence is not None and 0.40 <= merged[1].confidence <= 0.41

    # ASR worker wire format round-trips confidence and stays compatible with 4-element payloads.
    encoded = _encode_words(merged)
    decoded = _decode_words(encoded)
    assert decoded == merged
    legacy = _decode_words([["hello", 0.0, 0.3, False]])
    assert legacy == [WordSpan("hello", 0.0, 0.3, False, None)]
