"""Unit tests for the verbatim-preserving Stage 2 word-diff guardrail."""

from ptater.guardrail import deterministic_fallback_clean, enforce_verbatim_guardrail


def test_clean_pass_with_fillers_and_punctuation():
    raw = "um I think uh you know we need to fix this right now"
    cleaned = "I think we need to fix this right now."
    res = enforce_verbatim_guardrail(raw, cleaned)
    assert not res.intervened
    assert res.text == "I think we need to fix this right now."


def test_simile_like_preserved_while_filler_like_removed():
    raw = "it acts like a broken clock like uh it never syncs"
    cleaned = "It acts like a broken clock, it never syncs."
    res = enforce_verbatim_guardrail(raw, cleaned)
    assert not res.intervened
    assert "acts like a broken clock" in res.text


def test_stutter_deleted_but_deliberate_three_sentence_reiteration_kept():
    raw = (
        "I I am furious about this limit. "
        "It cuts me off every time. "
        "It completely ruins my train of thought."
    )
    # Simulated bad LLM that collapsed sentences 2 and 3.
    bad_llm = "I am furious about this limit."
    res = enforce_verbatim_guardrail(raw, bad_llm)
    assert res.intervened
    assert "cuts me off every time" in res.text
    assert "ruins my train of thought" in res.text


def test_blocks_synonym_swap_and_softening_profanity():
    raw = "This damn recorder is completely broken and pisses me off."
    bad_llm = "This frustrating recorder is malfunctioning and upsets me."
    res = enforce_verbatim_guardrail(raw, bad_llm)
    assert res.intervened
    assert "damn" in res.text
    assert "broken" in res.text
    assert "pisses" in res.text
    assert "malfunctioning" not in res.text


def test_blocks_invented_words():
    raw = "Open the config file."
    bad_llm = "Please kindly open the configuration file immediately."
    res = enforce_verbatim_guardrail(raw, bad_llm)
    assert res.intervened
    assert "kindly" not in res.text
    assert "immediately" not in res.text
    assert "Open" in res.text and "config" in res.text


def test_allows_ellipsis_and_em_dash_punctuation():
    raw = "I was going to check logs never mind open settings"
    cleaned = "I was going to check logs... — never mind, open settings."
    res = enforce_verbatim_guardrail(raw, cleaned)
    assert not res.intervened
    assert "..." in res.text
    assert "—" in res.text


def test_empty_or_runaway_output_uses_fallback():
    raw = "um I I really hate this bug uh seriously"
    res_empty = enforce_verbatim_guardrail(raw, "")
    assert res_empty.intervened
    assert "really hate this bug" in res_empty.text
    assert "um" not in res_empty.text.lower().split()

    runaway = " ".join(["extra"] * 40)
    res_run = enforce_verbatim_guardrail(raw, runaway)
    assert res_run.intervened
    assert "really hate this bug" in res_run.text


def test_deterministic_fallback_keeps_like_and_drops_stutters():
    raw = "uh it looks looks like a bug um seriously"
    out = deterministic_fallback_clean(raw)
    assert "looks like a bug" in out
    assert "uh" not in out.lower().split()
    assert "um" not in out.lower().split()
