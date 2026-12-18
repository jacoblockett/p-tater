"""Purpose-built sub-50ms spaCy + Whisper-timestamp single-stream disfluency cleaner."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import importlib
import re
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ptater.transcriber import WordSpan

_HESITATION_FILLERS: frozenset[str] = frozenset(
    {"um", "uh", "uhh", "uhm", "umm", "erm", "er", "hmm", "hm", "mhm", "ah", "ahh", "ooh"}
)
_PIVOT_CUES: frozenset[str] = frozenset(
    {"actually", "wait", "never", "no", "scratch", "hold", "sorry"}
)
_INCOMPLETE_END_POS: frozenset[str] = frozenset({"DET", "ADP", "SCONJ", "CCONJ", "AUX", "PART"})
_INCOMPLETE_END_WORDS: frozenset[str] = frozenset(
    {
        "to", "that", "which", "who", "where", "when", "if", "because", "and", "but",
        "or", "so", "for", "with", "of", "the", "a", "an", "my", "your", "our", "its",
        "their", "his", "her", "this", "just", "kind", "sort", "more", "about", "into",
        "from", "at", "on", "in",
    }
)
_SENTENCE_START_SUBJECTS: frozenset[str] = frozenset(
    {"i", "it", "we", "they", "you", "he", "she", "there", "this", "that"}
)
_YOU_KNOW_KEEP_PREV: frozenset[str] = frozenset(
    {
        "do", "did", "does", "don't", "didn't", "doesn't", "if", "when", "whether",
        "what", "how", "as", "since", "that", "let", "make", "want", "need",
        "all", "everything", "nothing", "would", "could", "should", "will", "can",
    }
)
_YOU_KNOW_KEEP_NEXT: frozenset[str] = frozenset(
    {
        "how", "what", "why", "when", "where", "whether", "who", "that", "about",
        "of", "the", "my", "your", "this", "it", "him", "her", "them", "me", "us",
        "a", "an", "if",
    }
)
_LIKE_SIMILE_PREV: frozenset[str] = frozenset(
    {
        "acts", "acted", "acting", "looks", "looked", "looking", "feels", "felt",
        "feeling", "sounds", "sounded", "sounding", "seems", "seemed", "seeming",
        "works", "worked", "working", "behaves", "behaved", "something", "anything",
        "nothing", "everything", "things", "stuff", "just", "more", "much", "quite",
    }
)
_COMMA_STUTTER_SAFE_SKIP: frozenset[str] = frozenset({"that", "had", "do", "did", "is", "was", "are", "were"})
_JOIN_CONTRACTED_SUFFIXES: frozenset[str] = frozenset({"na", "ta"})
_JOIN_CONTRACTED_PREFIXES: frozenset[str] = frozenset({"gon", "wan", "got"})

_SPLIT_HYPHEN_RE = re.compile(r"([A-Za-z0-9])\s+-(?=[A-Za-z0-9])")
_SPLIT_DECIMAL_RE = re.compile(r"(?<=\d)\s+\.(?=\d)")
_SPLIT_PERCENT_RE = re.compile(r"(?<=\d)\s+%")
_SPOKEN_QUOTE_RE = re.compile(
    r'\bquote\b[,\s]+([^.?!"]{1,80}?)[,\s]+(?:unquote|end quote)\b',
    flags=re.IGNORECASE,
)
_DIGIT_WORD_MAP: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_VOCAB_STOPWORDS: frozenset[str] = frozenset(
    {"a", "an", "the", "is", "it", "in", "on", "at", "to", "of", "for", "by", "or", "and", "as", "my", "we"}
)


@dataclass(frozen=True)
class CleanResult:
    text: str
    guardrail_intervened: bool
    guardrail_notes: str
    elapsed_s: float


def _repair_split_hyphens(text: str) -> str:
    repaired = _SPLIT_HYPHEN_RE.sub(r"\1-", text)
    repaired = _SPLIT_DECIMAL_RE.sub(".", repaired)
    repaired = _SPLIT_PERCENT_RE.sub("%", repaired)
    return repaired


def _apply_spoken_quotes(text: str) -> str:
    return _SPOKEN_QUOTE_RE.sub(lambda m: f'"{m.group(1).strip(" ,")}"', text)


def _phonetic_skeleton(compact: str) -> str:
    s = compact.lower()
    s = re.sub(r"^k", "c", s)
    for src, dst in (
        ("ph", "f"),
        ("qu", "kw"),
        ("sh", "s"),
        ("ch", "c"),
        ("zh", "s"),
        ("th", "t"),
        ("wh", "w"),
        ("ck", "k"),
        ("ee", "i"),
        ("ea", "i"),
        ("oo", "u"),
        ("ai", "a"),
        ("ay", "a"),
        ("pie", "pi"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "sy"),
    ):
        s = s.replace(src, dst)
    s = s.replace("k", "c").replace("q", "c").replace("z", "s").replace("y", "i")
    if not s:
        return ""
    head = s[0]
    tail = re.sub(r"[aeiouh]+", "", s[1:])
    collapsed = re.sub(r"(.)\1+", r"\1", head + tail)
    return collapsed


def apply_custom_vocabulary(text: str, vocabulary: list[str] | tuple[str, ...] | None) -> str:
    """Replace phonetic or split-word ASR spellings matching configured custom terms."""
    if not text or not vocabulary:
        return text

    terms: list[tuple[str, str, str, bool]] = []
    for raw_term in vocabulary:
        term = str(raw_term).strip()
        if len(term) < 2:
            continue
        compact = re.sub(r"[^a-z0-9]", "", term.lower())
        if len(compact) < 2:
            continue
        terms.append((term, compact, _phonetic_skeleton(compact), any(ch.isdigit() for ch in compact)))
    if not terms:
        return text

    matches = list(re.finditer(r"[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*", text))
    if not matches:
        return text

    out_parts: list[str] = []
    text_pos = 0
    idx = 0
    while idx < len(matches):
        best_replacement: str | None = None
        best_end_idx = idx
        best_score = 0.0

        for span_words in (3, 2, 1):
            end_idx = idx + span_words - 1
            if end_idx >= len(matches):
                continue
            gap_ok = True
            for k in range(idx, end_idx):
                between = text[matches[k].end() : matches[k + 1].start()]
                if any(ch in ".?!,;:\n\"" for ch in between):
                    gap_ok = False
                    break
            if not gap_ok:
                continue

            span_start = matches[idx].start()
            span_end = matches[end_idx].end()
            raw_tokens = [matches[k].group(0) for k in range(idx, end_idx + 1)]
            if span_words == 1 and raw_tokens[0].lower() in _VOCAB_STOPWORDS:
                continue

            cand_compact = re.sub(r"[^a-z0-9]", "", "".join(raw_tokens).lower())
            cand_digits = re.sub(
                r"[^a-z0-9]",
                "",
                "".join(_DIGIT_WORD_MAP.get(t.lower(), t.lower()) for t in raw_tokens),
            )
            cand_phon = _phonetic_skeleton(cand_compact)
            cand_digits_phon = _phonetic_skeleton(cand_digits)

            for orig_term, v_compact, v_phon, has_digits in terms:
                c_comp = cand_digits if has_digits else cand_compact
                c_ph = cand_digits_phon if has_digits else cand_phon
                if not c_comp:
                    continue
                if c_comp == v_compact:
                    score = 2.0 + span_words * 0.1
                elif (
                    c_ph == v_phon
                    and len(v_compact) >= 4
                    and abs(len(c_comp) - len(v_compact)) <= 3
                ):
                    ratio = difflib.SequenceMatcher(None, c_comp, v_compact).ratio()
                    if ratio < 0.68:
                        continue
                    score = ratio + span_words * 0.05
                else:
                    continue

                raw_span = text[span_start:span_end]
                if raw_span == orig_term:
                    continue
                if score > best_score:
                    best_score = score
                    best_replacement = orig_term
                    best_end_idx = end_idx

        if best_replacement is not None:
            span_start = matches[idx].start()
            span_end = matches[best_end_idx].end()
            out_parts.append(text[text_pos:span_start])
            out_parts.append(best_replacement)
            text_pos = span_end
            idx = best_end_idx + 1
        else:
            out_parts.append(text[text_pos : matches[idx].end()])
            text_pos = matches[idx].end()
            idx += 1

    out_parts.append(text[text_pos:])
    return "".join(out_parts)


def apply_caret_spacing(text: str, char_before_caret: str, nlp=None) -> str:
    """Adjust leading spacing and casing so pasted text joins cleanly with text before the caret."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if (
        not char_before_caret
        or char_before_caret in "\u200b\u200c\u200d\ufeff"
        or ord(char_before_caret[0]) < 32
        or char_before_caret.isspace()
    ):
        return cleaned
    if char_before_caret in ".,?!;:)]}\"'—…-":
        return " " + cleaned

    if char_before_caret.isalnum():
        first_word = cleaned.split()[0].strip(".,?!;:()[]{}\"'")
        keep_cap = (
            first_word == "I"
            or first_word.startswith("I'")
            or (len(first_word) > 1 and first_word.isupper())
        )
        if not keep_cap and nlp is not None:
            try:
                doc = nlp(cleaned)
                if len(doc) > 0 and doc[0].pos_ == "PROPN":
                    keep_cap = True
            except Exception:
                pass
        if not keep_cap and cleaned[0].isupper():
            cleaned = cleaned[0].lower() + cleaned[1:]
        return " " + cleaned

    return " " + cleaned


def load_spacy_model(model_name: str = "en_core_web_sm"):
    """Load a spaCy model cleanly in both standard and frozen PyInstaller environments."""
    import spacy

    try:
        return spacy.load(model_name, disable=["ner"])
    except OSError:
        mod = importlib.import_module(model_name)
        return mod.load(disable=["ner"])


class PurposeBuiltCleaner:
    """Fast CPU-only disfluency, stutter, and single-stream punctuation cleaner using spaCy."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self.model_name = model_name
        self._nlp = None
        self._lock = threading.Lock()
        self.last_used_ts = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._nlp is not None

    def load(self) -> None:
        with self._lock:
            if self._nlp is not None:
                return
            self._nlp = load_spacy_model(self.model_name)
            self._nlp("warmup test")
            self.last_used_ts = time.monotonic()

    def unload(self) -> None:
        return

    def format_for_caret(self, text: str, char_before_caret: str) -> str:
        return apply_caret_spacing(text, char_before_caret, nlp=self._nlp)

    @staticmethod
    def _build_text_and_pauses(
        raw_text: str,
        words: list[WordSpan] | None,
        pause_s: float,
        long_pause_s: float,
    ) -> tuple[str, dict[int, tuple[str, float]]]:
        if not words:
            return _repair_split_hyphens(raw_text.strip()), {}

        parts: list[str] = []
        pause_before_char: dict[int, tuple[str, float]] = {}
        cursor = 0
        prev_end: float | None = None

        for w in words:
            tok = w.text.strip()
            if not tok:
                continue

            if getattr(w, "attach_prev", False) and parts:
                parts[-1] = parts[-1] + tok
                cursor += len(tok)
                prev_end = max(prev_end or 0.0, w.end_s)
                continue

            if tok.startswith("-") and len(tok) > 1 and parts and parts[-1] and parts[-1][-1].isalnum():
                parts[-1] = parts[-1] + tok
                cursor += len(tok)
                prev_end = max(prev_end or 0.0, w.end_s)
                continue

            if parts:
                parts.append(" ")
                cursor += 1

            if prev_end is not None:
                gap = w.start_s - prev_end
                if gap >= long_pause_s:
                    pause_before_char[cursor] = ("LONG", gap)
                elif gap >= pause_s:
                    pause_before_char[cursor] = ("MEDIUM", gap)

            parts.append(tok)
            cursor += len(tok)
            prev_end = max(prev_end or 0.0, w.end_s)

        return _repair_split_hyphens("".join(parts)), pause_before_char

    @staticmethod
    def _is_punct_tok(tok) -> bool:
        return bool(tok.is_punct or tok.text in ("...", "…", "—", "--"))

    @staticmethod
    def _adjacent_word_idx(tokens: list, start: int, step: int) -> int | None:
        i = start + step
        while 0 <= i < len(tokens):
            if not PurposeBuiltCleaner._is_punct_tok(tokens[i]) and not tokens[i].is_space:
                return i
            i += step
        return None

    @staticmethod
    def _has_direct_punct_neighbor(tokens: list, idx: int, step: int, punct_chars: set[str]) -> bool:
        j = idx + step
        if 0 <= j < len(tokens):
            return tokens[j].text in punct_chars
        return False

    def clean(
        self,
        raw_text: str,
        words: list[WordSpan] | None = None,
        pause_s: float = 0.85,
        long_pause_s: float = 1.8,
    ) -> CleanResult:
        t0 = time.monotonic()
        if not raw_text.strip():
            return CleanResult(text="", guardrail_intervened=False, guardrail_notes="", elapsed_s=0.0)

        if self._nlp is None:
            self.load()

        prepared_text, pause_before_char = self._build_text_and_pauses(
            raw_text, words, pause_s=pause_s, long_pause_s=long_pause_s
        )
        if not prepared_text:
            return CleanResult(text="", guardrail_intervened=False, guardrail_notes="", elapsed_s=0.0)

        with self._lock:
            self.last_used_ts = time.monotonic()
            doc = self._nlp(prepared_text)

        tokens = [t for t in doc if not t.is_space]
        if not tokens:
            return CleanResult(text="", guardrail_intervened=False, guardrail_notes="", elapsed_s=time.monotonic() - t0)

        drop: list[bool] = [False] * len(tokens)
        stripped_ellipsis_indices: set[int] = set()
        replace_with_period_indices: set[int] = set()
        n = len(tokens)

        # Pass 1: Pure hesitation fillers ("um", "uh", "erm", "ooh", etc.), Whisper pause ellipses,
        # and fake mid-sentence periods before dangling prepositional/conjunction fragments.
        for i, tok in enumerate(tokens):
            if tok.lower_ in _HESITATION_FILLERS:
                drop[i] = True
            elif tok.text in ("...", "…"):
                drop[i] = True
                stripped_ellipsis_indices.add(i)
            elif tok.text == "." and 0 < i < n - 1:
                nxt = tokens[i + 1]
                if (
                    nxt.idx not in pause_before_char
                    and nxt.pos_ in {"ADP", "SCONJ", "CCONJ"}
                    and nxt.sent.root.pos_ in {"ADP", "SCONJ", "CCONJ"}
                ):
                    drop[i] = True
                    stripped_ellipsis_indices.add(i)

        # Pass 2: Discourse-filler "you know" and "I mean".
        for i in range(n - 1):
            if drop[i] or drop[i + 1]:
                continue
            w1, w2 = tokens[i].lower_, tokens[i + 1].lower_
            if w1 == "you" and w2 == "know":
                prev_w_idx = self._adjacent_word_idx(tokens, i, -1)
                next_w_idx = self._adjacent_word_idx(tokens, i + 1, 1)
                prev_w = tokens[prev_w_idx].lower_ if prev_w_idx is not None else ""
                next_w = tokens[next_w_idx].lower_ if next_w_idx is not None else ""

                sentence_break_before = i == 0 or self._has_direct_punct_neighbor(
                    tokens, i, -1, {".", "...", "…", "?", "!", "—"}
                )
                comma_before = i == 0 or self._has_direct_punct_neighbor(
                    tokens, i, -1, {",", ".", "...", "…", "—"}
                )
                comma_after = (
                    (i + 1 == n - 1)
                    or self._has_direct_punct_neighbor(tokens, i + 1, 1, {",", ".", "...", "…", "—"})
                    or (i + 2 < n and tokens[i + 2].idx in pause_before_char)
                )

                keep = False
                if not sentence_break_before and prev_w in _YOU_KNOW_KEEP_PREV:
                    keep = True
                elif not comma_after and next_w in _YOU_KNOW_KEEP_NEXT:
                    keep = True
                elif not comma_before and not comma_after and prev_w not in {"think", "guess", "mean", "well", "so", ""}:
                    keep = any(ch.dep_ in {"obj", "dobj", "prep"} for ch in tokens[i + 1].children)

                if not keep and (comma_before or comma_after or prev_w in {"think", "guess", "well", "so"}):
                    drop[i] = True
                    drop[i + 1] = True

            elif w1 == "i." and w2 == "mean":
                replace_with_period_indices.add(i)
                drop[i + 1] = True

            elif (
                i + 2 < n
                and w1 == "i"
                and tokens[i + 1].text == "."
                and not drop[i + 2]
                and tokens[i + 2].lower_ == "mean"
            ):
                # Collapse Whisper-split "I. Mean" discourse filler while keeping the sentence break.
                drop[i] = True
                drop[i + 2] = True

            elif w1 == "i" and w2 == "mean":
                next_w_idx = self._adjacent_word_idx(tokens, i + 1, 1)
                next_w = tokens[next_w_idx].lower_ if next_w_idx is not None else ""
                comma_before = i == 0 or self._has_direct_punct_neighbor(
                    tokens, i, -1, {",", ".", "...", "…", "—"}
                )
                comma_after = (i + 1 == n - 1) or self._has_direct_punct_neighbor(
                    tokens, i + 1, 1, {",", ".", "...", "…", "—"}
                )
                has_obj = any(ch.dep_ in {"obj", "dobj", "ccomp"} for ch in tokens[i + 1].children)
                if (comma_before or comma_after) and not (
                    not comma_after and (has_obj or next_w in {"it", "that", "this", "what"})
                ):
                    drop[i] = True
                    drop[i + 1] = True

        # Pass 3: Context-aware filler "like" (preserving similes, verbs, and hyphenated compounds).
        for i, tok in enumerate(tokens):
            if drop[i] or tok.lower_ != "like":
                continue
            if tok.i > 0 and doc[tok.i - 1].text == "-":
                continue
            if tok.i + 1 < len(doc) and doc[tok.i + 1].text == "-":
                continue

            prev_w_idx = self._adjacent_word_idx(tokens, i, -1)
            next_w_idx = self._adjacent_word_idx(tokens, i, 1)
            prev_w = tokens[prev_w_idx].lower_ if prev_w_idx is not None else ""
            next_w = tokens[next_w_idx].lower_ if next_w_idx is not None else ""

            comma_before = self._has_direct_punct_neighbor(tokens, i, -1, {",", "...", "…"})
            comma_after = self._has_direct_punct_neighbor(tokens, i, 1, {",", "...", "…"})
            prev_was_filler = prev_w_idx is not None and drop[prev_w_idx]

            is_filler = False
            if comma_before and comma_after:
                is_filler = True
            elif tok.pos_ == "INTJ" and prev_w not in _LIKE_SIMILE_PREV:
                is_filler = True
            elif comma_before and prev_w in {"the", "a", "an", "to", "that's", "it's", "is", "was", "are", "were"}:
                is_filler = True
            elif prev_was_filler and comma_after:
                is_filler = True
            elif prev_w == "like" and (comma_before or comma_after):
                is_filler = True
            elif comma_after and next_w == "like":
                if prev_w != "i" and prev_w not in _LIKE_SIMILE_PREV:
                    is_filler = True
            elif comma_after and tok.pos_ not in {"VERB", "ADP"}:
                is_filler = True

            if is_filler:
                drop[i] = True

        # Pass 4: Immediate 3-token, 2-token, and 1-token stutter / false-start collapse.
        def has_sentence_break_between(idx_a: int, idx_b: int) -> bool:
            for k in range(idx_a + 1, idx_b):
                if tokens[k].text in {".", "?", "!"}:
                    return True
            return False

        def collapse_ngrams(span_len: int) -> None:
            kept_word_indices = [
                i for i, t in enumerate(tokens) if not drop[i] and not self._is_punct_tok(t)
            ]
            ptr = 0
            while ptr + (2 * span_len) - 1 < len(kept_word_indices):
                first = kept_word_indices[ptr : ptr + span_len]
                second = kept_word_indices[ptr + span_len : ptr + 2 * span_len]
                if (
                    not has_sentence_break_between(first[0], second[-1])
                    and [tokens[x].lower_ for x in first] == [tokens[x].lower_ for x in second]
                ):
                    if span_len == 1:
                        has_comma = any(tokens[k].text == "," for k in range(first[0] + 1, second[0]))
                        if has_comma and tokens[first[0]].lower_ in _COMMA_STUTTER_SAFE_SKIP:
                            ptr += 1
                            continue
                    for x in first:
                        drop[x] = True
                    for k in range(first[0] + 1, second[0]):
                        if self._is_punct_tok(tokens[k]):
                            drop[k] = True
                    ptr += span_len
                else:
                    ptr += 1

        collapse_ngrams(3)
        collapse_ngrams(2)
        collapse_ngrams(1)

        # Clean up commas paired with dropped fillers (excluding stripped pause ellipses).
        for i in range(n):
            if not drop[i] or self._is_punct_tok(tokens[i]):
                continue
            prev_i = i - 1
            while prev_i >= 0 and drop[prev_i]:
                prev_i -= 1
            next_i = i + 1
            while next_i < n and drop[next_i]:
                next_i += 1
            if prev_i >= 0 and tokens[prev_i].text == "," and next_i < n and tokens[next_i].text == ",":
                before_comma = prev_i - 1
                while before_comma >= 0 and drop[before_comma]:
                    before_comma -= 1
                if before_comma >= 0 and tokens[before_comma].pos_ in {"DET", "ADP", "AUX", "PART", "PRON", "SCONJ"}:
                    drop[prev_i] = True
                drop[next_i] = True
            elif next_i < n and tokens[next_i].text == "," and prev_i >= 0 and tokens[prev_i].pos_ in {"DET", "ADP"}:
                drop[next_i] = True

        for i in range(n):
            if drop[i] or tokens[i].text != ",":
                continue
            prev_kept = i - 1
            while prev_kept >= 0 and drop[prev_kept]:
                prev_kept -= 1
            if prev_kept < 0 or self._is_punct_tok(tokens[prev_kept]):
                drop[i] = True
                continue
            if i > 0 and drop[i - 1] and (i - 1) not in stripped_ellipsis_indices:
                nxt = i + 1
                while nxt < n and drop[nxt]:
                    nxt += 1
                if nxt >= n or tokens[nxt].text in {".", "?", "!", ","}:
                    drop[i] = True

        # Pass 5: Emit single-stream tokens with zero paragraph breaks and zero pause ellipses.
        out_pieces: list[str] = []
        last_kept_tok = None
        last_was_sentence_end = True
        pending_pause: tuple[str, float] | None = None
        saw_stripped_ellipsis = False
        attach_next_no_space = False

        for i, tok in enumerate(tokens):
            pause_here = pause_before_char.get(tok.idx)
            if pause_here is not None:
                if pending_pause is None or pause_here[1] > pending_pause[1]:
                    pending_pause = pause_here

            if drop[i]:
                if i in stripped_ellipsis_indices:
                    saw_stripped_ellipsis = True
                continue

            if i in replace_with_period_indices:
                if out_pieces and not out_pieces[-1].endswith((".", "?", "!", "—")):
                    out_pieces[-1] = out_pieces[-1].rstrip(",;:") + "."
                last_was_sentence_end = True
                continue

            is_punct = self._is_punct_tok(tok)

            if not is_punct and pending_pause is not None and out_pieces and last_kept_tok is not None:
                kind, _gap = pending_pause
                prev_piece = out_pieces[-1]
                already_ended = prev_piece.endswith((".", "?", "!", "—"))
                if kind == "LONG":
                    incomplete = (
                        last_kept_tok.pos_ in _INCOMPLETE_END_POS
                        or last_kept_tok.lower_ in _INCOMPLETE_END_WORDS
                    )
                    if not already_ended and not incomplete:
                        out_pieces[-1] = prev_piece.rstrip(",;:") + "."
                        last_was_sentence_end = True
                    elif already_ended:
                        last_was_sentence_end = True
                elif kind == "MEDIUM" and not already_ended:
                    incomplete = (
                        last_kept_tok.pos_ in _INCOMPLETE_END_POS
                        or last_kept_tok.lower_ in _INCOMPLETE_END_WORDS
                    )
                    if incomplete and tok.lower_ in _PIVOT_CUES:
                        out_pieces[-1] = prev_piece.rstrip(",;:") + "—"
                    elif not incomplete and tok.lower_ in _SENTENCE_START_SUBJECTS and tok.dep_ in {"nsubj", "nsubjpass", "expl"}:
                        out_pieces[-1] = prev_piece.rstrip(",;:") + "."
                        last_was_sentence_end = True
                pending_pause = None
            elif not is_punct:
                pending_pause = None

            text_val = tok.text

            # Reattach intra-word hyphens like "right" + "-" + "hand" -> "right-hand".
            if text_val == "-" and tok.idx > 0 and not prepared_text[tok.idx - 1].isspace() and out_pieces:
                out_pieces[-1] = out_pieces[-1] + "-"
                attach_next_no_space = True
                saw_stripped_ellipsis = False
                continue

            if is_punct:
                attach_next_no_space = False
                saw_stripped_ellipsis = False
                if text_val == "--":
                    text_val = "—"

                if not out_pieces:
                    continue
                prev_piece = out_pieces[-1]
                if text_val in {".", "?", "!", ",", ";", ":", "—"}:
                    if text_val == "," and prev_piece.endswith((".", "?", "!", ",", "—")):
                        continue
                    if text_val in {".", "?", "!"} and prev_piece.endswith("—"):
                        continue
                    if text_val in {".", "?", "!"} and prev_piece.endswith(","):
                        out_pieces[-1] = prev_piece[:-1] + text_val
                    elif prev_piece.endswith(text_val):
                        continue
                    else:
                        out_pieces[-1] = prev_piece + text_val
                    if text_val in {".", "?", "!"}:
                        last_was_sentence_end = True
                    continue

            # Lowercase false capitals immediately following a stripped Whisper pause ellipsis.
            if saw_stripped_ellipsis and not last_was_sentence_end:
                if (
                    text_val[:1].isupper()
                    and tok.lower_ != "i"
                    and not text_val.startswith("I'")
                    and not (len(text_val) > 1 and text_val.isupper())
                    and tok.pos_ != "PROPN"
                ):
                    text_val = text_val[:1].lower() + text_val[1:]
            saw_stripped_ellipsis = False

            # Rejoin tokens that had zero whitespace between them in source text (e.g. "gon" + "na", "I" + "'m").
            contiguous_with_prev = (
                last_kept_tok is not None
                and tok.idx == (last_kept_tok.idx + len(last_kept_tok.text))
            )
            contracted_split = (
                last_kept_tok is not None
                and last_kept_tok.lower_ in _JOIN_CONTRACTED_PREFIXES
                and tok.lower_ in _JOIN_CONTRACTED_SUFFIXES
            )
            if (
                attach_next_no_space
                or contiguous_with_prev
                or contracted_split
                or text_val.startswith("'")
                or text_val.lower() in {"'s", "'m", "'re", "'ve", "'ll", "'d", "n't"}
            ) and out_pieces:
                out_pieces[-1] = out_pieces[-1] + text_val
                attach_next_no_space = False
                last_kept_tok = tok
                continue

            if last_was_sentence_end and text_val[:1].islower():
                text_val = text_val[:1].upper() + text_val[1:]
            elif text_val == "i":
                text_val = "I"

            out_pieces.append(text_val)
            last_kept_tok = tok
            last_was_sentence_end = False

        final_text = " ".join(out_pieces).strip()
        final_text = re.sub(r"\s+", " ", final_text)
        final_text = _repair_split_hyphens(final_text)
        final_text = _apply_spoken_quotes(final_text)
        if final_text and not final_text.endswith((".", "?", "!", "—", "\"")):
            final_text += "."

        return CleanResult(
            text=final_text,
            guardrail_intervened=False,
            guardrail_notes="",
            elapsed_s=time.monotonic() - t0,
        )


Stage2Cleaner = PurposeBuiltCleaner
