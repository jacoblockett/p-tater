"""Programmatic word-diff guardrail enforcing deletion-and-punctuation-only Stage 2 edits."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import re

FILLER_WORDS: frozenset[str] = frozenset(
    {
        "um",
        "uh",
        "uhh",
        "uhm",
        "umm",
        "erm",
        "er",
        "ah",
        "ahh",
        "hmm",
        "hm",
        "mm",
        "mhm",
        "like",
        "you",
        "know",
        "i",
        "mean",
        "basically",
        "literally",
        "actually",
        "well",
        "so",
        "right",
        "okay",
        "ok",
        "kind",
        "sort",
        "of",
        "or",
        "whatever",
    }
)

HESITATION_FILLERS: frozenset[str] = frozenset(
    {"um", "uh", "uhh", "uhm", "umm", "erm", "er", "ah", "ahh", "hmm", "hm", "mhm"}
)

ALLOWED_CONTRACTIONS: dict[str, tuple[str, ...]] = {
    "dont": ("don't", "do not"),
    "do not": ("don't",),
    "doesnt": ("doesn't", "does not"),
    "didnt": ("didn't", "did not"),
    "cant": ("can't", "cannot"),
    "cannot": ("can't",),
    "wont": ("won't", "will not"),
    "isnt": ("isn't", "is not"),
    "arent": ("aren't", "are not"),
    "wasnt": ("wasn't", "was not"),
    "werent": ("weren't", "were not"),
    "havent": ("haven't", "have not"),
    "hasnt": ("hasn't", "has not"),
    "hadnt": ("hadn't", "had not"),
    "wouldnt": ("wouldn't", "would not"),
    "couldnt": ("couldn't", "could not"),
    "shouldnt": ("shouldn't", "should not"),
    "im": ("i'm", "i am"),
    "i am": ("i'm",),
    "ive": ("i've", "i have"),
    "ill": ("i'll", "i will"),
    "id": ("i'd", "i would"),
    "youre": ("you're", "you are"),
    "youve": ("you've", "you have"),
    "youll": ("you'll", "you will"),
    "theyre": ("they're", "they are"),
    "theyve": ("they've", "they have"),
    "weve": ("we've", "we have"),
    "were": ("we're", "we are"),
    "its": ("it's", "it is"),
    "thats": ("that's", "that is"),
    "whats": ("what's", "what is"),
    "theres": ("there's", "there is"),
    "heres": ("here's", "here is"),
    "lets": ("let's", "let us"),
    "gonna": ("going to", "gonna"),
    "wanna": ("want to", "wanna"),
    "gotta": ("got to", "gotta"),
    "kinda": ("kind of", "kinda"),
    "sorta": ("sort of", "sorta"),
    "cause": ("because", "cause", "'cause"),
}


@dataclass(frozen=True)
class GuardrailResult:
    text: str
    intervened: bool
    notes: str


@dataclass
class _Token:
    raw_text: str
    norm: str
    is_word: bool
    trailing_punct: str = ""
    leading_ws: str = ""


_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_WORD_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)
_TRAILING_PUNCT_RE = re.compile(r"([.,!?;:…]+|—|--|\.{3})$")


def _normalize_word(token: str) -> str:
    cleaned = _WORD_NORM_RE.sub("", token.lower())
    return cleaned.strip("'")


def _split_em_dash_tokens(text: str) -> list[str]:
    """Split text into whitespace/paragraph tokens while keeping standalone em dashes."""
    chunks: list[str] = []
    # Preserve paragraph breaks as explicit markers.
    paras = re.split(r"(\n\s*\n)", text)
    for part in paras:
        if not part:
            continue
        if "\n" in part:
            chunks.append("\n\n")
            continue
        for tok in part.split():
            if "—" in tok and tok != "—":
                sub = tok.split("—")
                for idx, piece in enumerate(sub):
                    if piece:
                        chunks.append(piece)
                    if idx < len(sub) - 1:
                        chunks.append("—")
            else:
                chunks.append(tok)
    return chunks


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for raw_tok in _split_em_dash_tokens(text):
        if raw_tok == "\n\n":
            tokens.append(_Token(raw_text="\n\n", norm="", is_word=False))
            continue
        norm = _normalize_word(raw_tok)
        if not norm or _PUNCT_ONLY_RE.match(raw_tok):
            tokens.append(_Token(raw_text=raw_tok, norm="", is_word=False))
            continue
        m = _TRAILING_PUNCT_RE.search(raw_tok)
        trailing = m.group(1) if m else ""
        tokens.append(_Token(raw_text=raw_tok, norm=norm, is_word=True, trailing_punct=trailing))
    return tokens


def _levenshtein_1(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if a == b:
        return True
    if len(a) == len(b):
        diffs = sum(1 for ca, cb in zip(a, b) if ca != cb)
        return diffs <= 1
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] != longer[j]:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
        else:
            i += 1
            j += 1
    return True


def _is_allowed_replacement(raw_slice: list[_Token], clean_slice: list[_Token]) -> bool:
    raw_joined = " ".join(t.norm for t in raw_slice)
    clean_joined = " ".join(t.norm for t in clean_slice)
    if raw_joined == clean_joined:
        return True
    if raw_joined.replace(" ", "") == clean_joined.replace(" ", ""):
        return True
    if clean_joined in ALLOWED_CONTRACTIONS.get(raw_joined, ()):
        return True
    # Check normalized apostrophe stripped forms.
    raw_flat = raw_joined.replace("'", "")
    clean_flat = clean_joined.replace("'", "")
    if raw_flat == clean_flat:
        return True
    if len(raw_slice) == 1 and len(clean_slice) == 1:
        a, b = raw_slice[0].norm, clean_slice[0].norm
        if len(a) >= 5 and len(b) >= 5 and a[0] == b[0] and _levenshtein_1(a, b):
            return True
    return False


def _is_stutter_at(raw_words: list[_Token], idx: int) -> bool:
    norm = raw_words[idx].norm
    if idx > 0 and raw_words[idx - 1].norm == norm:
        return True
    if idx + 1 < len(raw_words) and raw_words[idx + 1].norm == norm:
        return True
    # Two-word immediate restart, e.g. "i was i was"
    if idx >= 2 and (raw_words[idx - 2].norm, raw_words[idx - 1].norm) == (
        raw_words[idx].norm,
        raw_words[idx + 1].norm if idx + 1 < len(raw_words) else "",
    ):
        return True
    if idx + 2 < len(raw_words) and (raw_words[idx].norm, raw_words[idx + 1].norm) == (
        raw_words[idx + 2].norm,
        raw_words[idx + 3].norm if idx + 3 < len(raw_words) else "",
    ):
        return True
    return False


def _render_tokens(tokens: list[_Token]) -> str:
    out: list[str] = []
    for tok in tokens:
        if tok.raw_text == "\n\n":
            out.append("\n\n")
        elif tok.raw_text in ("—", "...") and out and out[-1] != "\n\n":
            if tok.raw_text == "...":
                out[-1] = out[-1].rstrip(".") + "..."
            else:
                out.append("—")
        else:
            out.append(tok.raw_text)

    joined_parts: list[str] = []
    for idx, piece in enumerate(out):
        if piece == "\n\n":
            joined_parts.append("\n\n")
            continue
        if idx > 0 and out[idx - 1] != "\n\n":
            joined_parts.append(" ")
        joined_parts.append(piece)
    text = "".join(joined_parts)
    text = re.sub(r"[ \t]+\n\n[ \t]*", "\n\n", text)
    return text.strip()


def deterministic_fallback_clean(raw_text: str) -> str:
    """Safe rule-based cleanup that only drops unmistakable hesitation fillers and stutters."""
    stripped = raw_text.strip()
    if not stripped:
        return ""
    tokens = _tokenize(stripped)
    kept: list[_Token] = []
    prev_word_norm: str | None = None
    for tok in tokens:
        if not tok.is_word:
            kept.append(tok)
            continue
        if tok.norm in HESITATION_FILLERS:
            continue
        if prev_word_norm is not None and tok.norm == prev_word_norm:
            continue
        kept.append(tok)
        prev_word_norm = tok.norm

    result = _render_tokens(kept)
    return result or stripped


def enforce_verbatim_guardrail(raw_text: str, cleaned_text: str) -> GuardrailResult:
    """Ensure Stage 2 output only cuts fillers/stutters and fixes punctuation without rewriting."""
    raw_stripped = raw_text.strip()
    clean_stripped = cleaned_text.strip()
    if not raw_stripped:
        return GuardrailResult(text="", intervened=False, notes="")
    if not clean_stripped:
        return GuardrailResult(
            text=deterministic_fallback_clean(raw_stripped),
            intervened=True,
            notes="Empty Stage 2 output; fell back to deterministic cleanup",
        )

    raw_tokens = _tokenize(raw_stripped)
    clean_tokens = _tokenize(clean_stripped)

    raw_word_indices = [i for i, t in enumerate(raw_tokens) if t.is_word]
    clean_word_indices = [i for i, t in enumerate(clean_tokens) if t.is_word]

    raw_words = [raw_tokens[i] for i in raw_word_indices]
    clean_words = [clean_tokens[i] for i in clean_word_indices]

    if len(clean_words) > max(8, int(len(raw_words) * 1.25)):
        return GuardrailResult(
            text=deterministic_fallback_clean(raw_stripped),
            intervened=True,
            notes="Runaway Stage 2 expansion blocked; fell back to deterministic cleanup",
        )

    # Map clean word index -> trailing non-word punctuation/paragraph tokens immediately after it.
    clean_after_word: dict[int, list[_Token]] = {}
    leading_non_words: list[_Token] = []
    current_word_pos = -1
    for tok in clean_tokens:
        if tok.is_word:
            current_word_pos += 1
        else:
            if current_word_pos < 0:
                leading_non_words.append(tok)
            else:
                clean_after_word.setdefault(current_word_pos, []).append(tok)

    raw_norms = [t.norm for t in raw_words]
    clean_norms = [t.norm for t in clean_words]

    total_raw_content = sum(1 for t in raw_words if t.norm not in FILLER_WORDS)
    max_content_deletes = max(2, int(total_raw_content * 0.15))
    content_deletes_used = 0

    matcher = difflib.SequenceMatcher(None, raw_norms, clean_norms, autojunk=False)
    output_tokens: list[_Token] = list(leading_non_words)
    notes: list[str] = []
    intervened = False

    def append_raw_with_clean_tail(r_slice: list[_Token], c_end_idx: int) -> None:
        if not r_slice:
            return
        for idx, rtok in enumerate(r_slice):
            if idx == len(r_slice) - 1 and c_end_idx > 0:
                tail_p = clean_words[c_end_idx - 1].trailing_punct
                if tail_p and not rtok.trailing_punct:
                    output_tokens.append(
                        _Token(
                            raw_text=rtok.raw_text.rstrip(".,!?;:") + tail_p,
                            norm=rtok.norm,
                            is_word=True,
                            trailing_punct=tail_p,
                        )
                    )
                else:
                    output_tokens.append(rtok)
                output_tokens.extend(clean_after_word.get(c_end_idx - 1, []))
            else:
                output_tokens.append(rtok)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for j in range(j1, j2):
                output_tokens.append(clean_words[j])
                output_tokens.extend(clean_after_word.get(j, []))

        elif tag == "replace":
            r_slice = raw_words[i1:i2]
            c_slice = clean_words[j1:j2]
            if _is_allowed_replacement(r_slice, c_slice):
                for j in range(j1, j2):
                    output_tokens.append(clean_words[j])
                    output_tokens.extend(clean_after_word.get(j, []))
            else:
                intervened = True
                notes.append(f"Blocked rewording: '{' '.join(t.raw_text for t in r_slice)}' -> '{' '.join(t.raw_text for t in c_slice)}'")
                append_raw_with_clean_tail(r_slice, j2)

        elif tag == "insert":
            inserted = " ".join(clean_words[j].raw_text for j in range(j1, j2))
            intervened = True
            notes.append(f"Blocked invented words: '{inserted}'")
            if j2 > j1:
                last_ins_punct = clean_words[j2 - 1].trailing_punct
                if last_ins_punct and output_tokens and output_tokens[-1].is_word and not output_tokens[-1].trailing_punct:
                    prev_tok = output_tokens[-1]
                    output_tokens[-1] = _Token(
                        raw_text=prev_tok.raw_text + last_ins_punct,
                        norm=prev_tok.norm,
                        is_word=True,
                        trailing_punct=last_ins_punct,
                    )
            for j in range(j1, j2):
                output_tokens.extend(clean_after_word.get(j, []))

        elif tag == "delete":
            non_filler_count = 0
            for idx in range(i1, i2):
                norm = raw_words[idx].norm
                if norm not in FILLER_WORDS and not _is_stutter_at(raw_words, idx):
                    non_filler_count += 1

            if non_filler_count >= 3 or (content_deletes_used + non_filler_count) > max_content_deletes:
                intervened = True
                restored = " ".join(raw_words[idx].raw_text for idx in range(i1, i2))
                notes.append(f"Restored deleted content: '{restored}'")
                output_tokens.extend(raw_words[i1:i2])
            else:
                content_deletes_used += non_filler_count

    # Restore initial capitalization if raw text started capitalized and leading words were dropped.
    if raw_words and raw_words[0].raw_text[:1].isupper():
        for idx, tok in enumerate(output_tokens):
            if tok.is_word:
                if tok.raw_text[:1].islower():
                    output_tokens[idx] = _Token(
                        raw_text=tok.raw_text[:1].upper() + tok.raw_text[1:],
                        norm=tok.norm,
                        is_word=True,
                        trailing_punct=tok.trailing_punct,
                    )
                break

    final_text = _render_tokens(output_tokens)
    if not final_text:
        final_text = deterministic_fallback_clean(raw_stripped)
        intervened = True
        notes.append("Empty rendered output; fell back to deterministic cleanup")

    return GuardrailResult(
        text=final_text,
        intervened=intervened,
        notes="; ".join(notes),
    )
