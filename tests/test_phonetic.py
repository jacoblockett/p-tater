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


def test_retrieve_phonetic_candidates_on_real_cases_and_normal_english() -> None:
    rec72 = (
        "We're using spell kits for the frontend and looking at the iGATIC graph "
        "while building our database."
    )
    cands72_base = retrieve_phonetic_candidates(rec72)
    terms72_base = [c.term for c in cands72_base]
    assert "SvelteKit" in terms72_base
    assert "SDK" not in terms72_base

    cands72_gloss = retrieve_phonetic_candidates(rec72, vocabulary=["igotit (project graph tool)"])
    terms72_gloss = [c.term for c in cands72_gloss]
    assert "igotit" in terms72_gloss
    assert "SvelteKit" in terms72_gloss

    rec75 = "I'm not very familiar with the spell kit yet and why are we using the go backend?"
    cands75 = retrieve_phonetic_candidates(rec75)
    assert any(c.term == "SvelteKit" for c in cands75)
    assert not any(c.term == "SDK" for c in cands75)

    rec68 = "I'm curious if they have on Lucid a better icon for that."
    cands68 = retrieve_phonetic_candidates(rec68)
    assert any(c.term == "Lucide" for c in cands68)

    alias_cands = retrieve_phonetic_candidates("Run cube control to inspect the pod logs.")
    assert any(c.term == "kubectl" for c in alias_cands)

    normal = "Let's meet tomorrow morning after breakfast to talk about the weekend trip."
    assert retrieve_phonetic_candidates(normal) == []

    # Strict negative assertions against noisy built-in lexicon false positives.
    for phrase in (
        "pretty good",
        "we are done doing that",
        "catch the next vote",
        "try to open the post page",
        "deployed violation to staging",
        "there's three words",
        "say message I",
        "iGATIC graph",
        "our project",
        "blank space",
        "send There's",
        "user might",
    ):
        assert retrieve_phonetic_candidates(phrase) == [], f"Unexpected hit for: {phrase}"

    from ptater.targeting import DictationContext

    assert retrieve_phonetic_candidates(
        "the message",
        context=DictationContext(window_title="Message input"),
    ) == []

    # Normal-looking glossary look-alikes must NOT emit forced -> arrows (leave to Learned glossary hint).
    v_cands = retrieve_phonetic_candidates(
        "She checked the violin repo and deployed violation to staging.",
        vocabulary=["Votlin (user's software project)"],
    )
    assert not any(c.term == "Votlin" for c in v_cands)

    # Garbled mixed-case ASR tokens (e.g. "iGATIC") DO emit glossary candidates.
    ig_cands = retrieve_phonetic_candidates(
        "Look at the iGATIC graph.",
        vocabulary=["igotit (project graph tool)"],
    )
    assert any(c.term == "igotit" for c in ig_cands)


def test_low_confidence_bonus_and_word_confidence_propagation() -> None:
    # Exact boundary test: low acoustic confidence lowers threshold slightly.
    low_words = [
        WordSpan("with", 0.0, 0.2, confidence=0.98),
        WordSpan("svelt", 0.2, 0.5, confidence=0.41),
        WordSpan("kids", 0.5, 0.8, confidence=0.48),
    ]
    cands = retrieve_phonetic_candidates("with svelt kids", words=low_words)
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
