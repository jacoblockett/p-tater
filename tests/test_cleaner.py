"""Unit and latency tests for PurposeBuiltCleaner."""

import pytest

from ptater.cleaner import PurposeBuiltCleaner, apply_caret_spacing
from ptater.transcriber import WordSpan


@pytest.fixture(scope="module")
def cleaner() -> PurposeBuiltCleaner:
    inst = PurposeBuiltCleaner()
    inst.load()
    return inst


def test_short_phrase_speed_and_exactness(cleaner: PurposeBuiltCleaner):
    res = cleaner.clean("Oh interesting, I'm glad it actually works")
    assert res.text == "Oh interesting, I'm glad it actually works."
    assert res.elapsed_s < 0.05


def test_simile_and_verb_like_kept_while_filler_like_removed(cleaner: PurposeBuiltCleaner):
    raw = "um this thing acts like a broken clock, like, uh it never syncs and I like fluid UI"
    res = cleaner.clean(raw)
    assert "acts like a broken clock" in res.text
    assert "I like fluid UI" in res.text
    assert "um" not in res.text.lower().split()
    assert "uh" not in res.text.lower().split()
    assert ", like," not in res.text.lower()


def test_repairs_whisper_split_hyphens(cleaner: PurposeBuiltCleaner):
    res = cleaner.clean("there's a cutoff on the right -hand side and fluid -like UI")
    assert "right-hand" in res.text
    assert "fluid-like" in res.text


def test_discourse_you_know_and_i_mean_vs_real_clauses(cleaner: PurposeBuiltCleaner):
    filler_res = cleaner.clean("I think, you know, we need to fix this, I mean, right now")
    assert "you know" not in filler_res.text.lower()
    assert "i mean" not in filler_res.text.lower()

    real_res = cleaner.clean("If you know how to fix it, I mean what I said.")
    assert "you know how" in real_res.text.lower()
    assert "i mean what i said" in real_res.text.lower()

    split_res = cleaner.clean("Okay let's take a look I. Mean it's better.")
    assert "I. Mean" not in split_res.text
    assert "look. It's better." in split_res.text


def test_collapses_stutters_while_keeping_three_sentence_reiteration(cleaner: PurposeBuiltCleaner):
    stutter_res = cleaner.clean("I, I think I'm not, I'm not able to open the the config")
    assert stutter_res.text == "I think I'm not able to open the config."

    reit_words = [
        WordSpan("I", 0.0, 0.1), WordSpan("am", 0.1, 0.2), WordSpan("furious", 0.2, 0.6),
        WordSpan("about", 0.6, 0.8), WordSpan("this", 0.8, 1.0), WordSpan("limit", 1.0, 1.3),
        WordSpan("it", 2.3, 2.4), WordSpan("cuts", 2.4, 2.6), WordSpan("me", 2.6, 2.7),
        WordSpan("off", 2.7, 2.9), WordSpan("every", 2.9, 3.1), WordSpan("time", 3.1, 3.4),
        WordSpan("it", 5.4, 5.5), WordSpan("completely", 5.5, 5.9), WordSpan("ruins", 5.9, 6.2),
        WordSpan("my", 6.2, 6.3), WordSpan("train", 6.3, 6.5), WordSpan("of", 6.5, 6.6),
        WordSpan("thought", 6.6, 6.9),
    ]
    reit_res = cleaner.clean(" ".join(w.text for w in reit_words), words=reit_words)
    assert "I am furious about this limit." in reit_res.text
    assert "It cuts me off every time." in reit_res.text
    assert "It completely ruins my train of thought." in reit_res.text


def test_pause_timestamps_pivot_and_single_stream_no_paragraph_breaks(cleaner: PurposeBuiltCleaner):
    words = [
        WordSpan("I", 0.0, 0.1), WordSpan("was", 0.1, 0.3), WordSpan("going", 0.3, 0.5),
        WordSpan("to", 0.5, 0.6), WordSpan("check", 0.6, 0.8), WordSpan("the", 0.8, 0.9),
        WordSpan("actually", 1.9, 2.2), WordSpan("never", 2.2, 2.4), WordSpan("mind", 2.4, 2.7),
        WordSpan("let's", 5.5, 5.7), WordSpan("open", 5.7, 5.9), WordSpan("settings", 5.9, 6.2),
    ]
    res = cleaner.clean(" ".join(w.text for w in words), words=words)
    assert "—" not in res.text
    assert "the," in res.text
    assert "\n" not in res.text
    assert "Let's open settings." in res.text


def test_strips_whisper_pause_ellipses_and_joins_gonna_wanna_gotta(cleaner: PurposeBuiltCleaner):
    raw = "Moving to a different... Process, and that is... Not even gonna wanna gotta work."
    res = cleaner.clean(raw)
    assert "..." not in res.text
    assert "Moving to a different process, and that is not even gonna wanna gotta work." == res.text


def test_apply_caret_spacing_rules(cleaner: PurposeBuiltCleaner):
    assert cleaner.format_for_caret("  Hello world.  ", "") == "Hello world."
    assert cleaner.format_for_caret("Hello world.", " ") == "Hello world."
    assert cleaner.format_for_caret("Hello world.", "\n") == "Hello world."
    assert cleaner.format_for_caret("Hello world.", "\u200b") == "Hello world."
    assert cleaner.format_for_caret("Hello world.", "\ufeff") == "Hello world."
    assert cleaner.format_for_caret("Hello world.", "\x00") == "Hello world."
    assert cleaner.format_for_caret("Hello world.", ".") == " Hello world."
    assert cleaner.format_for_caret("Hello world.", ",") == " Hello world."
    assert cleaner.format_for_caret("Hello world.", "?") == " Hello world."
    assert cleaner.format_for_caret("Hello world.", "d") == " hello world."
    assert cleaner.format_for_caret("I think so.", "d") == " I think so."
    assert cleaner.format_for_caret("I'm ready.", "d") == " I'm ready."
    assert cleaner.format_for_caret("Windows works.", "d") == " Windows works."
    assert apply_caret_spacing("API works.", "d") == " API works."


def test_entry2_realistic_205_words_and_500_word_latency(cleaner: PurposeBuiltCleaner):
    entry2 = (
        "Okay, just testing to make sure that this is working. I just noticed that... "
        "You know, it's not exactly following... My words, there's a little cutoff on the "
        "right -hand side. The UI is incredibly ugly, like, just so ugly. If there's any way "
        "that we can adjust that, that would be cool. Um, I like... like, kind of more, like, "
        "fluid -like UI for this kind of thing. Um, and I would also probably prefer... I'd "
        "prefer the UI to pop up on whatever monitor the input was detected on. That might be "
        "a little bit more intuitive for me. Um, so, also the text that's, like, showing raw "
        "and live, uh, going to the, like, like, flowing as I talk, it's not... either it's "
        "not keeping pace with me or it's not actually... showing me the rightmost side of "
        "the text, and I think it's the latter, um, because I'm not, I'm not able to see my "
        "most recent words, and I see them kind of cut off on the side there, so I, I think "
        "some of the UI is being obscured, um, or occluded in some way, uh, but yeah, if you "
        "could... Work on those changes. That'd probably be cool."
    )
    res = cleaner.clean(entry2)
    assert res.elapsed_s < 0.10
    assert "..." not in res.text
    assert "\n" not in res.text
    assert "right-hand" in res.text
    assert "fluid-like" in res.text
    assert "I'm not able to see my most recent words" in res.text
    assert "adjust that, that would be cool" in res.text
    assert "um" not in res.text.lower().split()
    assert "uh" not in res.text.lower().split()

    big = " ".join(["um we need to keep all of my words verbatim without summarizing them"] * 42)
    big_res = cleaner.clean(big)
    assert big_res.elapsed_s < 0.15
    assert "um" not in big_res.text.lower().split()


def test_pause_offsets_survive_hyphen_decimal_repairs_and_caret_nlp_bounded(cleaner: PurposeBuiltCleaner):
    words = [
        WordSpan("Check", 0.0, 0.2),
        WordSpan("right", 0.2, 0.4),
        WordSpan("-hand", 0.4, 0.6),
        WordSpan("side", 0.6, 0.8),
        WordSpan("at", 0.8, 0.9),
        WordSpan("2", 0.9, 1.0),
        WordSpan(".2", 1.0, 1.1),
        WordSpan("%", 1.1, 1.2),
        WordSpan("It", 3.5, 3.7),  # > 1.8s long pause AFTER repaired hyphen & decimal/percent
        WordSpan("works", 3.7, 4.0),
    ]
    res = cleaner.clean("Check right -hand side at 2 .2 % It works", words=words)
    assert "right-hand side at 2.2%." in res.text
    assert "It works." in res.text

    seen_inputs: list[str] = []

    class _SpyNlp:
        def __call__(self, text: str):
            seen_inputs.append(text)
            return []

    long_text = " ".join(["Hello"] + ["world"] * 400)
    out = apply_caret_spacing(long_text, "a", nlp=_SpyNlp())
    assert out.startswith(" hello ")
    assert len(seen_inputs) == 1
    assert len(seen_inputs[0]) <= 120

    local_cleaner = PurposeBuiltCleaner()
    local_cleaner.load()
    assert local_cleaner.is_loaded is True
    local_cleaner.unload()
    assert local_cleaner.is_loaded is False


def test_cleaner_preserves_mm_hmm_and_mends_stray_periods_and_stutters() -> None:
    cleaner = PurposeBuiltCleaner()
    cleaner.load()

    assert cleaner.clean("Mm-hmm.").text == "Mm-hmm."
    assert cleaner.clean("That's what I mean.").text == "That's what I mean."
    assert "presets of whatever" in cleaner.clean("Create useful presets. of whatever permission set.").text.lower()
    stutter_res = cleaner.clean("The next. The next page needs work.")
    assert stutter_res.text == "The next page needs work."

    words = [
        WordSpan("known", 0.0, 0.3),
        WordSpan("number.", 0.3, 0.6),
        WordSpan("Known", 0.7, 1.0),
        WordSpan("number.", 1.0, 1.3),
    ]
    assert cleaner.clean("known number. Known number.", words=words).text == "Known number."

    # Long pause before continuation word ("of") must not force a period.
    pause_words = [
        WordSpan("Think", 0.0, 0.3),
        WordSpan("about", 0.3, 0.6),
        WordSpan("presets", 0.6, 1.0),
        WordSpan("of", 3.5, 3.7),
        WordSpan("permissions", 3.7, 4.2),
    ]
    pause_res = cleaner.clean("Think about presets of permissions", words=pause_words)
    assert "presets." not in pause_res.text
