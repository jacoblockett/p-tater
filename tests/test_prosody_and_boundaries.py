"""Tests for pitch-contour prosody filtering, fragment/run-on detection, and soft-boundary retry."""

from __future__ import annotations

import time

import numpy as np
import pytest

from ptater.cleaner import PurposeBuiltCleaner
from ptater.cleanup.pipeline import clean_and_verify_transcript
from ptater.cleanup.prompts import build_annotated_transcript
from ptater.cleanup.verifier import detect_boundary_issues, is_soft_boundary_only, verify_cleaned_transcript
from ptater.prosody import estimate_pause_pitch_contour, make_array_slice_fn
from ptater.transcriber import WordSpan


@pytest.fixture(scope="module")
def cleaner() -> PurposeBuiltCleaner:
    inst = PurposeBuiltCleaner()
    inst.load()
    return inst


def _synth_glide(f_start: float, f_end: float, dur_s: float = 0.45, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float64) / float(sr)
    freqs = np.linspace(f_start, f_end, t.size)
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    wave = 0.35 * np.sin(phase) + 0.12 * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase)
    return wave.astype(np.float32)


def test_estimate_pause_pitch_contour_classifies_and_is_fast() -> None:
    falling = _synth_glide(190.0, 130.0)
    rising = _synth_glide(130.0, 190.0)
    flat = _synth_glide(150.0, 152.0)
    silence = np.zeros(int(16000 * 0.45), dtype=np.float32)

    assert estimate_pause_pitch_contour(falling) == "falling"
    assert estimate_pause_pitch_contour(rising) == "rising"
    assert estimate_pause_pitch_contour(flat) == "flat"
    assert estimate_pause_pitch_contour(silence) == "neutral"

    t0 = time.perf_counter()
    for _ in range(20):
        estimate_pause_pitch_contour(falling)
    avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    assert avg_ms < 5.0, f"Expected <5ms per pause, got {avg_ms:.2f}ms"


def test_build_annotated_transcript_filters_pauses_with_prosody() -> None:
    sr = 16000
    audio = np.zeros(int(sr * 10.0), dtype=np.float32)
    # 0.0..0.45: flat pitch before 1.1s pause -> suppress
    audio[0 : int(sr * 0.45)] = _synth_glide(150.0, 151.0)
    # 1.55..2.00: rising pitch before 1.0s pause -> suppress
    audio[int(sr * 1.55) : int(sr * 2.00)] = _synth_glide(130.0, 195.0)
    # 3.00..3.45: falling pitch before 0.8s pause -> keep
    audio[int(sr * 3.00) : int(sr * 3.45)] = _synth_glide(195.0, 130.0)
    # 4.25..4.70: flat pitch before 2.3s long pause -> keep (>=2.0s always kept)
    audio[int(sr * 4.25) : int(sr * 4.70)] = _synth_glide(150.0, 151.0)

    words = [
        WordSpan("first", 0.0, 0.45),
        WordSpan("second", 1.55, 2.00),
        WordSpan("third", 3.00, 3.45),
        WordSpan("fourth", 4.25, 4.70),
        WordSpan("fifth", 7.00, 7.40),
    ]
    slice_fn = make_array_slice_fn(audio, sr)
    out = build_annotated_transcript(" ".join(w.text for w in words), words=words, audio_slice_fn=slice_fn)
    assert "first second" in out
    assert "second third" in out
    assert "third [pause 0.8s] fourth" in out
    assert "fourth [pause 2.3s] fifth" in out

    # Without audio_slice_fn, default threshold 0.85 applies
    no_audio = build_annotated_transcript(" ".join(w.text for w in words), words=words)
    assert "first [pause 1.1s] second" in no_audio
    assert "second [pause 1.0s] third" in no_audio
    assert "third fourth" in no_audio
    assert "fourth [pause 2.3s] fifth" in no_audio


def test_detect_boundary_issues_catches_regressions_without_false_positives(cleaner: PurposeBuiltCleaner) -> None:
    nlp = cleaner._nlp
    assert nlp is not None

    # ID 150: orphaned noun phrase fused before subject+verb
    id150 = (
        "It would appear that the project is randomly spawning in and out of existence. "
        "A shell I don't know for what reason. Investigate."
    )
    issues_150 = detect_boundary_issues(id150, nlp=nlp)
    assert any(k == "broken_fragment" for k, _ in issues_150), issues_150

    # ID 154: unpunctuated mid-sentence topic transition ("...update the thing also when...")
    id154 = (
        "Go ahead and replace the detached process with a true windowless whatever, "
        "and update the thing also when you hot reload the version that is currently running "
        "every single time its widget just pops up indiscriminately over my entire screen."
    )
    issues_154 = detect_boundary_issues(id154, nlp=nlp)
    assert any(k == "run_on_clause" for k, _ in issues_154), issues_154

    # ID 159: dangling "Because..." subordinate clause (with comma inside)
    id159 = (
        "Okay, well, what the fuck is causing it? "
        "Because you've already said that it shouldn't have done it the first time, and it shouldn't have done it after your update. "
        "So why is it happening?"
    )
    issues_159 = detect_boundary_issues(id159, nlp=nlp)
    assert any(k == "broken_fragment" for k, _ in issues_159), issues_159

    # ID 160: bare noun before "and tell"
    id160 = (
        "Spawn a completely detached, never seen anything about this in its entire fucking life. "
        "Session and tell it to figure it out."
    )
    issues_160 = detect_boundary_issues(id160, nlp=nlp)
    assert any(k == "broken_fragment" for k, _ in issues_160), issues_160

    # Hanging-word period
    hanging = "We need to check the. New files right away."
    assert any(k == "broken_fragment" for k, _ in detect_boundary_issues(hanging, nlp=nlp))

    # Clean natural dictations, stranded prepositions, clause-final copulas, and short commands must NOT trigger.
    clean_samples = [
        "Investigate.",
        "Take a peek. One just appeared in front of my face.",
        "Sure, do both. No spoilers.",
        "Because it rained heavily yesterday, we stayed home and worked on the project.",
        "Why? Because it broke during the update.",
        "Also, when you reload the app, the window jumps across the screen.",
        "Okay, that's different from expectation. Right?",
        "That's what we need to be looking at.",
        "I don't know why that would be.",
        "That's the background you've got going on.",
        "That's what you're trying to get at.",
    ]
    for sample in clean_samples:
        found = detect_boundary_issues(sample, nlp=nlp)
        assert not found, f"False positive on {sample!r}: {found}"


def test_soft_boundary_retry_and_no_spacy_fallback(cleaner: PurposeBuiltCleaner) -> None:
    nlp = cleaner._nlp
    raw = (
        "Spawn a completely detached, never seen anything about this in its entire fucking life "
        "session and tell it to figure it out."
    )
    bad_first = (
        "Spawn a completely detached, never seen anything about this in its entire fucking life. "
        "Session and tell it to figure it out."
    )
    good_second = (
        "Spawn a completely detached, never seen anything about this in its entire fucking life "
        "session, and tell it to figure it out."
    )

    # Case 1: soft boundary warning triggers retry and accepts fixed pass 2.
    calls: list[str] = []

    class _FixEngine:
        def clean(self, _text: str, *, extra_instruction: str = "", **_kw) -> str:
            calls.append(extra_instruction)
            return bad_first if len(calls) == 1 else good_second

    ver = clean_and_verify_transcript(_FixEngine(), raw, nlp=nlp)
    assert ver is not None
    assert ver.ok is True
    assert len(calls) == 2
    assert "Fix the sentence fragment" in calls[1]
    assert ver.text == good_second

    # Case 2: persistent soft warning keeps best LLM output instead of failing to spaCy.
    calls2: list[str] = []

    class _StubbornEngine:
        def clean(self, _text: str, *, extra_instruction: str = "", **_kw) -> str:
            calls2.append(extra_instruction)
            return bad_first

    ver2 = clean_and_verify_transcript(_StubbornEngine(), raw, nlp=nlp)
    assert ver2 is not None
    assert ver2.ok is True
    assert len(calls2) == 2
    assert ver2.text == bad_first

    # Case 3: hard failure on pass 1 followed by soft-only warning on pass 2 keeps pass-2 LLM output.
    calls3: list[str] = []
    raw_hard = "This shit is fucking broken. Spawn a completely detached session and tell it to figure it out."
    censored_pass1 = "This stuff is freaking broken. Spawn a completely detached session and tell it to figure it out."
    soft_pass2 = (
        "This shit is fucking broken. Spawn a completely detached. Session and tell it to figure it out."
    )

    class _HardThenSoftEngine:
        def clean(self, _text: str, *, extra_instruction: str = "", **_kw) -> str:
            calls3.append(extra_instruction)
            return censored_pass1 if len(calls3) == 1 else soft_pass2

    ver3 = clean_and_verify_transcript(_HardThenSoftEngine(), raw_hard, nlp=nlp)
    assert ver3 is not None
    assert ver3.ok is True
    assert len(calls3) == 2
    assert ver3.text == soft_pass2

    # Verify soft-only helper distinguishes soft vs hard notes.
    assert is_soft_boundary_only(["broken_fragment:Session and tell"]) is True
    assert is_soft_boundary_only(["run_on_clause:a b c", "broken_fragment:d e"]) is True
    assert is_soft_boundary_only(["dropped_clause"]) is False
    assert is_soft_boundary_only(["broken_fragment:x", "dropped_clause"]) is False

    # Hard verifier note still fails with raw text.
    soft_ver = verify_cleaned_transcript(raw, bad_first, nlp=nlp)
    assert soft_ver.ok is False
    assert is_soft_boundary_only(soft_ver.notes) is True
    assert soft_ver.text == bad_first


def test_cleaner_dep_arc_guard_blocks_id160_period(cleaner: PurposeBuiltCleaner) -> None:
    words = [
        WordSpan("Spawn", 0.0, 0.2),
        WordSpan("a", 0.2, 0.3),
        WordSpan("completely", 0.3, 0.7),
        WordSpan("detached,", 0.7, 1.1),
        WordSpan("never", 1.1, 1.3),
        WordSpan("seen", 1.3, 1.5),
        WordSpan("anything", 1.5, 1.8),
        WordSpan("about", 1.8, 2.0),
        WordSpan("this", 2.0, 2.2),
        WordSpan("in", 2.2, 2.3),
        WordSpan("its", 2.3, 2.4),
        WordSpan("entire", 2.4, 2.7),
        WordSpan("fucking", 2.7, 3.0),
        WordSpan("life", 3.0, 3.3),
        WordSpan("session", 5.8, 6.2),  # 2.5s pause before bare noun + "and tell"
        WordSpan("and", 6.2, 6.3),
        WordSpan("tell", 6.3, 6.5),
        WordSpan("it", 6.5, 6.6),
        WordSpan("to", 6.6, 6.7),
        WordSpan("figure", 6.7, 7.0),
        WordSpan("it", 7.0, 7.1),
        WordSpan("out", 7.1, 7.3),
    ]
    res = cleaner.clean(" ".join(w.text for w in words), words=words)
    assert "life. Session" not in res.text
    assert "life session and tell" in res.text.lower()


def test_build_annotated_transcript_suppresses_filler_adjacent_pauses() -> None:
    sr = 16000
    audio = np.zeros(int(sr * 10.0), dtype=np.float32)
    # 1.2s..1.65s: falling pitch right before "um" -> still suppressed because next word is filler
    audio[int(sr * 1.20) : int(sr * 1.65)] = _synth_glide(195.0, 130.0)
    # 2.85s..3.30s: falling pitch on "um" before 1.2s pause -> suppressed because prev word is filler
    audio[int(sr * 2.85) : int(sr * 3.30)] = _synth_glide(195.0, 125.0)
    # 4.50s..4.95s: falling pitch on "um," before 2.5s pause -> suppressed even when gap >= 2.0s
    audio[int(sr * 4.50) : int(sr * 4.95)] = _synth_glide(195.0, 125.0)
    # 7.45s..7.90s: falling pitch on normal word before 1.0s pause -> kept
    audio[int(sr * 7.45) : int(sr * 7.90)] = _synth_glide(195.0, 125.0)

    words = [
        WordSpan("so", 1.20, 1.65),
        WordSpan("um", 2.85, 3.30),
        WordSpan("um,", 4.50, 4.95),
        WordSpan("noticed", 7.45, 7.90),
        WordSpan("later", 8.90, 9.30),
    ]
    slice_fn = make_array_slice_fn(audio, sr)
    out = build_annotated_transcript(" ".join(w.text for w in words), words=words, audio_slice_fn=slice_fn)
    assert "[pause" not in out.split("noticed")[0]
    assert "noticed [pause 1.0s] later" in out

    # Also suppressed without audio_slice_fn
    no_audio = build_annotated_transcript(" ".join(w.text for w in words), words=words)
    assert "[pause" not in no_audio.split("noticed")[0]
    assert "noticed [pause 1.0s] later" in no_audio


def test_cleaner_does_not_break_sentence_across_hesitation_pause(cleaner: PurposeBuiltCleaner) -> None:
    words = [
        WordSpan("take", 0.0, 0.2),
        WordSpan("a", 0.2, 0.3),
        WordSpan("look", 0.3, 0.5),
        WordSpan("at", 0.5, 0.6),
        WordSpan("the", 0.6, 0.7),
        WordSpan("last", 0.7, 0.9),
        WordSpan("five", 0.9, 1.2),
        WordSpan("or", 1.2, 1.3),
        WordSpan("so", 1.3, 1.5),
        WordSpan("um", 2.8, 3.2),  # 1.3s pause before filler
        WordSpan("I", 5.2, 5.3),   # 2.0s pause after filler
        WordSpan("noticed", 5.3, 5.7),
        WordSpan("that", 5.7, 5.9),
        WordSpan("still", 5.9, 6.2),
        WordSpan("happens", 6.2, 6.6),
    ]
    res = cleaner.clean(" ".join(w.text for w in words), words=words)
    assert "so. I" not in res.text
    assert "um" not in res.text.lower().split()
    assert "so I noticed" in res.text or "so, I noticed" in res.text


def test_detect_boundary_issues_new_fragments_and_run_ons(cleaner: PurposeBuiltCleaner) -> None:
    nlp = cleaner._nlp
    assert nlp is not None

    # ID 177: dangling infinitive fragment with trailing epistemic hedge
    id177 = "Yes, please add that as well because that's incredibly important. To automate, I think."
    issues_177 = detect_boundary_issues(id177, nlp=nlp)
    assert any(k == "broken_fragment" for k, _ in issues_177), issues_177

    # ID 172: negated participle fragment with quoted question inside
    id172 = (
        'And ideally, whatever I just prompted would be halted if things got caught. '
        'Not thrown away, but paused, like a teacher looking over your shoulder and saying, '
        '"Are you sure?" before I start wasting time.'
    )
    issues_172 = detect_boundary_issues(id172, nlp=nlp)
    assert any(k == "broken_fragment" for k, _ in issues_172), issues_172

    # ID 166: "Because" parsed as prep before adverb/clause
    id166_because = (
        "Okay, can you make sure the math is matching here? "
        "Because yesterday I was told my total budget was 8.1% per day, but now I'm being told it's 7.6% per day, "
        "which tells me that it's suffering from the same flaw."
    )
    issues_166_b = detect_boundary_issues(id166_because, nlp=nlp)
    assert any(k == "broken_fragment" for k, _ in issues_166_b), issues_166_b

    # ID 162: comma-spliced run-on
    id162 = (
        "It needs to be licensed under the new MIT no-claud license, brand new, "
        "you have no idea what that is, so tell the new session to look it up, grab it, "
        "and use it as the license for this project."
    )
    issues_162 = detect_boundary_issues(id162, nlp=nlp)
    assert any(k == "run_on_clause" for k, _ in issues_162), issues_162

    # ID 166: 50-word chained run-on with >=2 comma-coordinated independent clauses
    id166_runon = (
        "It's just doing some kind of hard-line constant usage averaged math against the current point "
        "in time and the end point in time, and that doesn't make any sense because then that number "
        "is going to change every second of every day, and that's not accurate."
    )
    issues_166_r = detect_boundary_issues(id166_runon, nlp=nlp)
    assert any(k == "run_on_clause" for k, _ in issues_166_r), issues_166_r

    # False-positive guards
    clean_samples = [
        "We delayed the launch. Because of the rain yesterday, we stayed home and finished the build.",
        "The pipeline needs cleanup. To automate this cleanly, we need a small script.",
        (
            "For instance, if I specifically state that I want a feature to be done this way rather than "
            "that way, then anytime a discussion surrounding the idea of that feature comes up, "
            "that information should hit short-term memory."
        ),
        "Looking pretty good so far.",
        "Okay, testing the new updated version of the application.",
    ]
    for sample in clean_samples:
        found = detect_boundary_issues(sample, nlp=nlp)
        assert not found, f"False positive on {sample!r}: {found}"
