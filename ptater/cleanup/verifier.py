"""Verification guards and JSON patch application for LLM transcript cleanup."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import re
from typing import Any

from ptater.cleanup.prompts import _RETRACTION_CUE_RE
from ptater.phonetic import _DIGIT_WORDS, phonetic_similarity, phonetic_skeleton

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
_NON_ALNUM_PCT_RE = re.compile(r"[^a-z0-9%]")
_NON_ALNUM_DOT_PCT_RE = re.compile(r"[^a-z0-9.%]")
_NON_ALPHA_RE = re.compile(r"[^a-z]")
_NON_ALPHA_CASE_RE = re.compile(r"[^A-Za-z]")
_ALNUM_SEQ_RE = re.compile(r"[A-Za-z0-9]+")
_WORD_TOK_RE = re.compile(r"[A-Za-z0-9%']+")
_ALIGN_TOK_RE = re.compile(r"[$@]?\w+(?:['.-]\w+)*%?")
_NUM_ONLY_RE = re.compile(r"\d+(?:\.\d+)?")
_NUM_ZERO_DEC_RE = re.compile(r"\d+(?:\.0+)?")
_ALPHA_STAR_RE = re.compile(r"[a-z*]+")
_SENT_PUNCT_RE = re.compile(r"[.?!]")
_WS_SPLIT_RE = re.compile(r"\s+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")
_HSPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:?!])")
_NL_SPACE_RE = re.compile(r"\n[ \t]+")
_SPACE_NL_RE = re.compile(r"[ \t]+\n")
_EM_DASH_RE = re.compile(r"\s*—\s*")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_LEAKED_PAUSE_RE = re.compile(r"\s*\[pause(?:\s+[\d.]+s)?\]\s*", re.IGNORECASE)
_META_PREAMBLE_RE = re.compile(
    r"^(?:(?:sure|okay|certainly)[,!]?\s+)?(?:here(?:'s| is)\s+(?:the\s+)?cleaned\b|cleaned\s+transcript\s*:|transcript\s*:|as an ai\b|i cannot\b|i can't fulfill\b)",
    re.IGNORECASE,
)
_INLINE_RETRACT_RE = re.compile(
    r"\b(?:sorry\s+not|actually\s+wait|wait\s+no|rather|i\s+mean(?:\s+not)?|no\s+wait|better\s+way\s+to\s+say|or\s+rather|actually|well|forget\s+what|scratch\s+that|never\s*mind|disregard)\b",
    re.IGNORECASE,
)
_PROFANITY_RETRACT_RE = re.compile(
    r"\b(?:never\s*mind|forget\s+(?:i\s+said|that|about|it)|scratch\s+that|disregard\s+that|ignore\s+that|fuck\s+it|whatever)\b",
    re.IGNORECASE,
)

_FILLER_TOKENS: frozenset[str] = frozenset({"um", "uh", "er", "erm", "hmm"})
_DISCOURSE_FILLER_SEQUENCES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("um",),
        ("uh",),
        ("er",),
        ("erm",),
        ("hmm",),
        ("like",),
        ("you", "know"),
        ("i", "mean"),
    }
)
_PROFANITY_ROOTS: frozenset[str] = frozenset(
    {
        "fuck", "fucking", "fucked", "fucker",
        "shit", "shitty", "bullshit",
        "bitch", "ass", "asshole", "bastard",
        "cunt", "dick", "cock", "pussy",
        "damn", "crap", "hell",
    }
)
_HOMOPHONE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"their", "there", "theyre"}),
    frozenset({"your", "youre"}),
    frozenset({"to", "too", "two"}),
    frozenset({"then", "than"}),
    frozenset({"affect", "effect"}),
    frozenset({"accept", "except"}),
    frozenset({"whether", "weather"}),
    frozenset({"passed", "past"}),
    frozenset({"loose", "lose"}),
    frozenset({"hear", "here"}),
    frozenset({"know", "no"}),
    frozenset({"write", "right"}),
)
_EUPHEMISM_MAP: dict[str, frozenset[str]] = {
    "fuck": frozenset({"freak", "freaking", "frick", "fricking", "eff", "effing", "f***", "f**k", "very", "darn"}),
    "fucking": frozenset({"freaking", "fricking", "effing", "f***ing", "f**king", "very", "really", "darn"}),
    "shit": frozenset({"crap", "heck", "shoot", "s***", "sh*t", "stuff", "thing"}),
    "bullshit": frozenset({"nonsense", "b***", "bs"}),
    "bitch": frozenset({"b***h", "b****"}),
    "asshole": frozenset({"a**hole", "jerk"}),
    "damn": frozenset({"darn", "dang"}),
    "hell": frozenset({"heck"}),
}
_CONTRACTION_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "i'm": ("i", "am"), "i've": ("i", "have"), "i'll": ("i", "will"), "i'd": ("i", "would"),
    "it's": ("it", "is"), "that's": ("that", "is"), "what's": ("what", "is"),
    "there's": ("there", "is"), "here's": ("here", "is"), "who's": ("who", "is"),
    "where's": ("where", "is"), "he's": ("he", "is"), "she's": ("she", "is"),
    "don't": ("do", "not"), "doesn't": ("does", "not"), "didn't": ("did", "not"),
    "won't": ("will", "not"), "can't": ("can", "not"), "couldn't": ("could", "not"),
    "wouldn't": ("would", "not"), "shouldn't": ("should", "not"),
    "isn't": ("is", "not"), "aren't": ("are", "not"), "wasn't": ("was", "not"),
    "weren't": ("were", "not"), "haven't": ("have", "not"), "hasn't": ("has", "not"),
    "hadn't": ("had", "not"),
    "you're": ("you", "are"), "you've": ("you", "have"), "you'll": ("you", "will"), "you'd": ("you", "would"),
    "we're": ("we", "are"), "we've": ("we", "have"), "we'll": ("we", "will"), "we'd": ("we", "would"),
    "they're": ("they", "are"), "they've": ("they", "have"), "they'll": ("they", "will"),
    "let's": ("let", "us"), "'cause": ("because",), "cause": ("because",),
    "gonna": ("going", "to"), "wanna": ("want", "to"), "gotta": ("got", "to"),
}
_GLUE_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "so", "if", "of", "to", "in", "on", "at",
        "for", "with", "by", "as", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "have", "has", "had", "it", "its", "that", "this",
        "not", "no", "we", "you", "they", "i", "he", "she", "there", "here", "than",
        "then", "just", "very", "too", "also", "us", "will", "would", "can", "could",
        "should", "etc", "into", "from", "about", "what", "which", "who", "when", "where",
    }
)
_CLAUSE_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "you", "know", "like", "mean", "just", "kind", "sort", "actually", "basically",
        "literally", "well", "yeah", "okay", "ok", "really", "maybe", "probably",
        "uh", "um", "er", "erm", "hmm", "so", "right",
        "yada", "guess", "better", "thing", "stuff", "something", "whatever",
        "anyway", "regardless", "generally", "speaking", "honestly", "obviously", "necessarily",
    }
)
_WORD_NUM_VALUES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


@dataclass(frozen=True)
class LookbackResult:
    text: str
    applied_edits: list[tuple[str, str]]
    rejected_edits: list[tuple[str, str, str]]
    elapsed_s: float
    used_llm: bool = True


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    text: str
    notes: list[str]
    drift_ratio: float


def _parse_reconcile_edits_json(content: str) -> list[dict[str, Any]]:
    """Parse JSON edits array, salvaging complete items if truncated mid-stream."""
    try:
        parsed = json.loads(content)
        raw_edits = parsed.get("edits") if isinstance(parsed, dict) else []
        return raw_edits if isinstance(raw_edits, list) else []
    except json.JSONDecodeError:
        key_idx = content.find('"edits"')
        if key_idx < 0:
            return []
        arr_idx = content.find("[", key_idx)
        if arr_idx < 0:
            return []
        decoder = json.JSONDecoder()
        pos = arr_idx + 1
        salvaged: list[dict[str, Any]] = []
        n = len(content)
        while pos < n:
            brace_idx = content.find("{", pos)
            if brace_idx < 0:
                break
            try:
                obj, end_idx = decoder.raw_decode(content, brace_idx)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict) and isinstance(obj.get("find"), str) and isinstance(obj.get("replace"), str):
                salvaged.append(obj)
            pos = end_idx
        return salvaged


def _normalize_digit_and_percent_words(words: list[str]) -> str:
    mapped: list[str] = []
    for w in words:
        low = _NON_ALNUM_DOT_PCT_RE.sub("", w.lower())
        if not low:
            continue
        if low == "percent":
            mapped.append("%")
        elif low in _DIGIT_WORDS:
            mapped.append(_DIGIT_WORDS[low])
        else:
            mapped.append(low)
    return "".join(mapped)


def _extract_word_tokens(s: str) -> list[str]:
    return _WORD_TOK_RE.findall(s.lower())


def _profanity_tokens(s: str) -> list[str]:
    return [w for w in _extract_word_tokens(s) if w in _PROFANITY_ROOTS]


def _is_spoken_quote_edit(find: str, replace: str) -> bool:
    if '"' not in replace or "quote" not in find.lower():
        return False
    f_core = [t for t in _extract_word_tokens(find) if t not in {"quote", "unquote", "end"}]
    return bool(f_core) and f_core == _extract_word_tokens(replace)


def _is_homophone_pair(a: str, b: str) -> bool:
    ca = _NON_ALNUM_RE.sub("", a.lower())
    cb = _NON_ALNUM_RE.sub("", b.lower())
    if ca == cb:
        return True
    return any(ca in grp and cb in grp for grp in _HOMOPHONE_GROUPS)


def _is_tech_style_term(replace: str) -> bool:
    return (
        any(c.isupper() for c in replace[1:])
        or any(c.isdigit() for c in replace)
        or "_" in replace
        or ("-" in replace and any(c.isupper() or c.isdigit() for c in replace))
    )


def _vocab_base_term(entry: str) -> str:
    text = str(entry or "").strip()
    if " (" in text and text.endswith(")"):
        return text.split(" (", 1)[0].strip()
    return text


def _collect_domain_compact(domain_terms: list[str] | tuple[str, ...] | None) -> set[str]:
    compact: set[str] = set()
    for term in domain_terms or ():
        s = str(term).lower()
        for tok in _ALNUM_SEQ_RE.findall(s):
            if len(tok) >= 2:
                compact.add(tok)
        joined = _NON_ALNUM_RE.sub("", s)
        if len(joined) >= 2:
            compact.add(joined)
    return compact


def _collect_context_terms(
    context: Any | None,
    vocabulary: list[str] | tuple[str, ...] | None,
    domain_terms: list[str] | tuple[str, ...] | None = None,
) -> set[str]:
    terms: set[str] = set()
    if vocabulary:
        for v in vocabulary:
            base = _vocab_base_term(str(v)).lower()
            al = _NON_ALNUM_RE.sub("", base)
            if al:
                terms.add(al)
            for tok in _ALNUM_SEQ_RE.findall(base):
                if len(tok) >= 2:
                    terms.add(tok)
    if domain_terms:
        terms.update(_collect_domain_compact(domain_terms))
    if context is not None:
        for field_name in ("app_name", "window_title", "control_name", "text_before_caret"):
            val = str(getattr(context, field_name, "") or "").lower()
            for tok in _ALNUM_SEQ_RE.findall(val):
                if len(tok) >= 2:
                    terms.add(tok)
    return terms


def _token_looks_similar(raw_tok: str, clean_tok: str) -> bool:
    if raw_tok == clean_tok:
        return True
    ra = _NON_ALNUM_RE.sub("", raw_tok.lower())
    ca = _NON_ALNUM_RE.sub("", clean_tok.lower())
    if ra == ca and ra:
        return True
    if _is_homophone_pair(ra, ca):
        return True
    if not ra or not ca:
        return False
    if _NUM_ZERO_DEC_RE.fullmatch(ra) and _NUM_ZERO_DEC_RE.fullmatch(ca):
        return float(ra) == float(ca)
    if difflib.SequenceMatcher(None, ra, ca).ratio() >= 0.48:
        return True
    ph_r = phonetic_skeleton(_NON_ALPHA_RE.sub("", ra))
    ph_c = phonetic_skeleton(_NON_ALPHA_RE.sub("", ca))
    if ph_r and ph_c and (ph_r == ph_c or difflib.SequenceMatcher(None, ph_r, ph_c).ratio() >= 0.65):
        return True
    if _is_tech_style_term(clean_tok) and ph_r and ph_c:
        if difflib.SequenceMatcher(None, ph_r, ph_c).ratio() >= 0.48:
            return True
    return False


def _is_valid_reconcile_edit(
    find: str,
    replace: str,
    *,
    full_text: str,
    ctx_terms: set[str],
    vocab_compact: set[str],
    domain_compact: set[str] | None = None,
) -> tuple[bool, str]:
    if not find:
        return False, "empty"
    if find == replace:
        return False, "noop"
    if "\n" in replace and "\n" not in find:
        return False, "newline_not_allowed"

    f_words = find.split()
    r_words = replace.split()
    has_retraction = bool(_RETRACTION_CUE_RE.search(find))
    max_words = 45 if has_retraction else 12
    max_chars = 360 if has_retraction else 120
    if len(f_words) > max_words or len(find) > max_chars:
        return False, "span_too_long"

    if not r_words:
        f_alpha_toks = [_NON_ALPHA_RE.sub("", t.lower()) for t in f_words]
        f_alpha_toks = [t for t in f_alpha_toks if t]
        if f_alpha_toks and all(t in _FILLER_TOKENS for t in f_alpha_toks):
            return True, "ok_filler_delete"
        if has_retraction:
            return True, "ok_retraction_delete"
        return False, "empty_replacement"

    if _profanity_tokens(find) != _profanity_tokens(replace):
        return False, "profanity_changed"

    if '"' in find and '"' not in replace:
        if "quote" in find.lower():
            return True, "ok_unquote_restore"
        return False, "blocked_quote_strip"

    if _is_spoken_quote_edit(find, replace):
        return True, "ok_quote"

    f_compact = _NON_ALNUM_RE.sub("", find.lower())
    r_compact = _NON_ALNUM_RE.sub("", replace.lower())
    if f_compact and f_compact == r_compact:
        return True, "ok_seam_or_format"

    f_toks = [t for t in _WS_SPLIT_RE.split(find.strip()) if t]
    r_toks = [t for t in _WS_SPLIT_RE.split(replace.strip()) if t]

    def _tok_key(tok: str) -> str:
        return re.sub(r"[^a-z0-9']", "", tok.lower())

    lo = 0
    while lo < len(f_toks) and lo < len(r_toks) and _tok_key(f_toks[lo]) == _tok_key(r_toks[lo]):
        lo += 1
    f_rem = f_toks[lo:]
    r_rem = r_toks[lo:]
    while f_rem and r_rem and _tok_key(f_rem[-1]) == _tok_key(r_rem[-1]):
        f_rem.pop()
        r_rem.pop()

    f_rem_norm = [_tok_key(t) for t in f_toks if _tok_key(t)]
    r_rem_norm = [_tok_key(t) for t in r_toks if _tok_key(t)]
    if r_rem_norm and set(f_rem_norm) <= set(r_rem_norm) and len(f_rem_norm) > len(r_rem_norm):
        return True, "ok_seam_dedup"
    if (
        f_rem_norm
        and len(r_rem_norm) > len(f_rem_norm)
        and set(f_rem_norm) <= set(r_rem_norm)
        and all(t in _GLUE_WORDS for t in (set(r_rem_norm) - set(f_rem_norm)))
    ):
        return False, "glue_only_insertion"

    if not f_rem or not r_rem:
        f_rem_alpha = tuple(_NON_ALPHA_RE.sub("", t.lower()) for t in f_rem if _NON_ALPHA_RE.sub("", t.lower()))
        if f_rem_alpha and not r_rem and all(t in _FILLER_TOKENS for t in f_rem_alpha):
            return True, "ok_filler_delete"
        if f_rem_alpha and not r_rem and f_rem_alpha in _DISCOURSE_FILLER_SEQUENCES and len(f_toks) >= 3:
            return True, "ok_filler_delete"
        if f_rem and not r_rem and has_retraction:
            return True, "ok_retraction_delete"
        return False, "pure_insertion_or_deletion"

    f_core = [t for t in f_rem if _NON_ALPHA_RE.sub("", t.lower()) not in _FILLER_TOKENS]
    if f_core and len(f_core) < len(f_rem):
        fc_join = _NON_ALNUM_RE.sub("", "".join(f_core).lower())
        rr_join = _NON_ALNUM_RE.sub("", "".join(r_rem).lower())
        if fc_join and fc_join == rr_join:
            return True, "ok_filler_delete"

    f_alnum = _NON_ALNUM_PCT_RE.sub("", _normalize_digit_and_percent_words(f_rem))
    r_alnum = _NON_ALNUM_PCT_RE.sub("", _normalize_digit_and_percent_words(r_rem))
    if f_alnum and f_alnum == r_alnum:
        return True, "ok_seam_or_format"

    if _is_homophone_pair(f_alnum, r_alnum):
        return True, "ok_homophone"

    ratio = difflib.SequenceMatcher(None, f_alnum, r_alnum).ratio() if (f_alnum and r_alnum) else 0.0
    if ratio >= 0.62:
        return True, "ok_close_spelling"

    ph_f = phonetic_skeleton(_NON_ALPHA_RE.sub("", f_alnum))
    ph_r = phonetic_skeleton(_NON_ALPHA_RE.sub("", r_alnum))
    if ph_f and ph_r and (ph_f == ph_r or difflib.SequenceMatcher(None, ph_f, ph_r).ratio() >= 0.72) and ratio >= 0.45:
        return True, "ok_phonetic"

    f_tok_set = {_NON_ALNUM_RE.sub("", t.lower()) for t in f_rem}
    novel_r = [t for t in r_rem if _NON_ALNUM_RE.sub("", t.lower()) not in f_tok_set]
    outside_text = full_text.replace(find, " ")
    if novel_r:
        all_supported = True
        for raw_rt in novel_r:
            rt_clean = raw_rt.strip(".,;:!?\"'()")
            rt_alnum = _NON_ALNUM_RE.sub("", rt_clean.lower())
            if not rt_alnum or rt_alnum in _GLUE_WORDS:
                continue
            if (rt_alnum in vocab_compact or rt_alnum in ctx_terms) and ratio >= 0.45:
                continue
            if _token_looks_similar(f_alnum, rt_alnum):
                continue
            if domain_compact and rt_alnum in domain_compact and ratio >= 0.45:
                continue
            is_distinct_term = bool(
                rt_clean
                and (rt_clean[0].isupper() or _is_tech_style_term(rt_clean))
                and re.search(rf"(?<![A-Za-z0-9]){re.escape(rt_clean)}(?![A-Za-z0-9])", outside_text)
            )
            if is_distinct_term:
                continue
            is_in_doc_phonetic = bool(
                len(rt_alnum) >= 4
                and ratio >= 0.50
                and re.search(
                    rf"(?<![A-Za-z0-9]){re.escape(rt_clean)}(?![A-Za-z0-9])",
                    outside_text,
                    re.IGNORECASE,
                )
            )
            if is_in_doc_phonetic:
                continue
            all_supported = False
            break
        has_content_novel = any(_NON_ALNUM_RE.sub("", t.lower()) not in _GLUE_WORDS for t in novel_r)
        if all_supported and has_content_novel:
            return True, "ok_in_doc_term"

    return False, f"blocked_non_phonetic_rewrite(ratio={ratio:.2f})"


def _apply_accepted_spans(
    text: str,
    accepted_spans: list[tuple[int, int, str, str]],
) -> tuple[str, list[tuple[str, str]]]:
    """Splice non-overlapping (start, end, find, replace) spans into text cleanly."""
    if not accepted_spans:
        return text, []
    accepted_spans.sort(key=lambda item: item[0])
    out_parts: list[str] = []
    cursor = 0
    applied: list[tuple[str, str]] = []
    for start, end, find, replace in accepted_spans:
        out_parts.append(text[cursor:start])
        if replace == "":
            prev_tail = "".join(out_parts).rstrip(" \t")
            if not prev_tail or prev_tail[-1] in ".?!\n":
                next_pos = end
                while next_pos < len(text) and text[next_pos] in " \t":
                    next_pos += 1
                if next_pos < len(text) and text[next_pos].islower():
                    out_parts.append(text[end:next_pos])
                    out_parts.append(text[next_pos].upper())
                    cursor = next_pos + 1
                    applied.append((find, replace))
                    continue
        else:
            if (
                find.endswith(" ")
                and not replace.endswith((" ", "\n"))
                and end < len(text)
                and not text[end].isspace()
            ):
                out_parts.append(replace + " ")
            else:
                out_parts.append(replace)
        cursor = end
        applied.append((find, replace))
    out_parts.append(text[cursor:])
    patched_out = "".join(out_parts)
    if any(rep == "" for _, rep in applied):
        patched_out = _MULTI_SPACE_RE.sub(" ", patched_out)
        patched_out = _NL_SPACE_RE.sub("\n", patched_out)
        patched_out = _SPACE_NL_RE.sub("\n", patched_out)
        patched_out = _HSPACE_BEFORE_PUNCT_RE.sub(r"\1", patched_out)
        patched_out = patched_out.strip(" \t")
    return patched_out, applied


def validate_and_apply_reconcile_patches(
    text: str,
    raw_edits: list[dict[str, Any]],
    *,
    context: Any | None = None,
    vocabulary: list[str] | tuple[str, ...] | None = None,
    domain_terms: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Validate global reconciliation patches allowing multi-match term fixes and seam repairs."""
    if not text or not raw_edits:
        return text, [], []

    vocab_compact = {
        _NON_ALNUM_RE.sub("", _vocab_base_term(str(v)).lower())
        for v in (vocabulary or [])
        if _vocab_base_term(str(v))
    }
    domain_compact = _collect_domain_compact(domain_terms)
    ctx_terms = _collect_context_terms(context, vocabulary)
    total_words = max(1, len(text.split()))
    total_chars = max(1, len(text))

    accepted_spans: list[tuple[int, int, str, str]] = []
    rejected: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    cum_deleted_words = 0
    cum_deleted_chars = 0

    for item in raw_edits[:12]:
        if not isinstance(item, dict):
            continue
        find = str(item.get("find") or "")
        replace = str(item.get("replace") or "")
        pair = (find, replace)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        if find and find != replace:
            per_del_w = max(0, len(find.split()) - len(replace.split()))
            per_del_c = max(0, len(find) - len(replace))
            if (per_del_w >= 2 and (per_del_w / float(total_words)) > 0.15) or (
                per_del_c > max(12, int(total_chars * 0.15))
            ):
                rejected.append((find, replace, "single_edit_deletion"))
                continue
        ok, reason = _is_valid_reconcile_edit(
            find,
            replace,
            full_text=text,
            ctx_terms=ctx_terms,
            vocab_compact=vocab_compact,
            domain_compact=domain_compact,
        )
        if not ok:
            rejected.append((find, replace, reason))
            continue

        matches = [m for m in re.finditer(re.escape(find), text)]
        if not matches:
            rejected.append((find, replace, "match_count=0"))
            continue

        cand_spans: list[tuple[int, int, str, str]] = []
        for m in matches:
            start, end = m.start(), m.end()
            if start > 0 and find[0].isalnum() and text[start - 1].isalnum():
                rejected.append((find, replace, "mid_word_start"))
                continue
            if end < len(text) and find[-1].isalnum() and text[end].isalnum():
                rejected.append((find, replace, "mid_word_end"))
                continue
            if any(not (end <= s or start >= e) for s, e, _, _ in accepted_spans):
                rejected.append((find, replace, "overlapping_span"))
                continue
            if any(not (end <= s or start >= e) for s, e, _, _ in cand_spans):
                continue
            cand_spans.append((start, end, find, replace))

        if not cand_spans:
            if not any(r[0] == find for r in rejected):
                rejected.append((find, replace, "match_count=0"))
            continue

        per_match_del_words = max(0, len(find.split()) - len(replace.split()))
        per_match_del_chars = max(0, len(find) - len(replace))
        edit_del_words = per_match_del_words * len(cand_spans)
        edit_del_chars = per_match_del_chars * len(cand_spans)

        if (edit_del_words >= 2 and (edit_del_words / float(total_words)) > 0.15) or (
            edit_del_chars > max(12, int(total_chars * 0.15))
        ):
            rejected.append((find, replace, "single_edit_deletion"))
            continue

        if (
            (cum_deleted_words + edit_del_words >= 3 and ((cum_deleted_words + edit_del_words) / float(total_words)) > 0.20)
            or (cum_deleted_chars + edit_del_chars > max(16, int(total_chars * 0.20)))
        ):
            rejected.append((find, replace, "total_deletion_limit"))
            continue

        accepted_spans.extend(cand_spans)
        cum_deleted_words += edit_del_words
        cum_deleted_chars += edit_del_chars

    patched_out, applied = _apply_accepted_spans(text, accepted_spans)
    return patched_out, applied, rejected


def _normalize_for_alignment(text: str) -> list[str]:
    """Expand contractions and fold simple number words into comparable normalized tokens."""
    stripped = _LEAKED_PAUSE_RE.sub(" ", text or "")
    raw_toks = _ALIGN_TOK_RE.findall(stripped.lower().replace("’", "'"))
    out: list[str] = []
    i = 0
    while i < len(raw_toks):
        tok = raw_toks[i].strip(".,;:!?\"'()")
        if not tok:
            i += 1
            continue
        if tok in _CONTRACTION_EXPANSIONS:
            out.extend(_CONTRACTION_EXPANSIONS[tok])
            i += 1
            continue
        if tok in _WORD_NUM_VALUES:
            val = _WORD_NUM_VALUES[tok]
            if (
                val >= 20
                and val % 10 == 0
                and i + 1 < len(raw_toks)
                and raw_toks[i + 1].strip(".,;:!?") in _WORD_NUM_VALUES
                and 1 <= _WORD_NUM_VALUES[raw_toks[i + 1].strip(".,;:!?")] <= 9
            ):
                val += _WORD_NUM_VALUES[raw_toks[i + 1].strip(".,;:!?")]
                out.append(str(val))
                i += 2
                continue
            out.append(str(val))
            i += 1
            continue
        clean_tok = re.sub(r"[^a-z0-9.]", "", tok).strip(".")
        if clean_tok:
            out.append(clean_tok)
        i += 1
    return out


def _extract_raw_case_tokens_with_sent_flag(text: str) -> list[tuple[str, bool]]:
    """Extract surface-case word tokens with a flag indicating sentence-initial position."""
    stripped = _LEAKED_PAUSE_RE.sub(" ", text or "")
    out: list[tuple[str, bool]] = []
    at_sent_start = True
    pos = 0
    for m in _ALIGN_TOK_RE.finditer(stripped.replace("’", "'")):
        gap = stripped[pos : m.start()]
        if any(ch in ".?!\n" for ch in gap):
            at_sent_start = True
        tok = m.group(0).strip(".,;:!?\"'()")
        if tok:
            out.append((tok, at_sent_start))
            at_sent_start = False
        pos = m.end()
    return out


def _is_suspect_proper_or_acronym(surface: str, at_sent_start: bool) -> bool:
    clean = surface.strip(".,;:!?\"'()")
    if len(clean) < 2 or not re.search(r"[A-Za-z]", clean):
        return False
    alpha = _NON_ALPHA_CASE_RE.sub("", clean)
    if len(alpha) >= 2 and alpha.isupper():
        return True
    if _is_tech_style_term(clean):
        return True
    if not at_sent_start and clean[0].isupper() and clean != "I" and not clean.startswith("I'"):
        return True
    return False


def _extract_session_proper_terms(text: str) -> list[str]:
    """Extract distinctive proper/tech terms from a cleaned block for downstream phonetic retrieval."""
    found: list[str] = []
    seen: set[str] = set()
    for surface, at_start in _extract_raw_case_tokens_with_sent_flag(text):
        low = surface.lower()
        if len(surface) < 3 or low in _GLUE_WORDS or low in _CLAUSE_FILLER_WORDS:
            continue
        if _is_tech_style_term(surface) or (not at_start and surface[0].isupper() and surface.isalpha()):
            if low not in seen:
                seen.add(low)
                found.append(surface)
    return found


def _profanity_was_explicitly_retracted(raw_low: str, root: str) -> bool:
    """Allow dropping profanity only when it sits inside an explicit retraction/dismissal phrase."""
    for m in re.finditer(rf"\b{re.escape(root)}\b", raw_low):
        win_start = max(0, m.start() - 40)
        win_end = min(len(raw_low), m.end() + 40)
        if not _PROFANITY_RETRACT_RE.search(raw_low[win_start:win_end]):
            return False
    return True


_SOFT_BOUNDARY_PREFIXES: tuple[str, ...] = ("broken_fragment:", "run_on_clause:")
_ABBREV_END_LOW: frozenset[str] = frozenset(
    {"etc.", "e.g.", "i.e.", "vs.", "mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "st.", "prof."}
)
_HANGING_PERIOD_WORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "my", "your", "our", "their", "and", "or", "but", "if", "than", "of", "into", "whose"}
)
_SUBORDINATOR_START_WORDS: frozenset[str] = frozenset(
    {"because", "since", "although", "though", "unless", "whereas", "while", "whenever", "which"}
)
_HEDGE_VERBS: frozenset[str] = frozenset({"think", "guess", "suppose", "believe", "assume", "hope", "mean", "know"})
_FINITE_VERB_TAGS: frozenset[str] = frozenset({"VBP", "VBZ", "VBD", "MD"})
_SUBORD_CLAUSE_WORDS: frozenset[str] = frozenset(
    {
        "if", "when", "while", "because", "since", "although", "though", "unless",
        "whereas", "whenever", "before", "after", "until", "once", "as", "whether",
        "that", "which", "who",
    }
)
_SPLICE_PRON_SUBJECTS: frozenset[str] = frozenset(
    {"i", "you", "we", "they", "he", "she", "it", "this", "that", "there"}
)
_MID_SENT_TRANSITION_RE = re.compile(
    r"\b(?:also|anyway)\s+(?:when|if|i|we|you|the|it|they|there)\b",
    re.IGNORECASE,
)
_CLAUSE_PUNCT_SPLIT_RE = re.compile(r"[,.;:!?\n]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.?!])\s+|\n+")


def is_soft_boundary_only(notes: list[str]) -> bool:
    """Return True iff every verifier note is a soft sentence-boundary warning."""
    return bool(notes) and all(n.startswith(_SOFT_BOUNDARY_PREFIXES) for n in notes)


def _short_excerpt(text: str, max_words: int = 8) -> str:
    toks = (text or "").split()
    if len(toks) <= max_words:
        return " ".join(toks)
    return " ".join(toks[:max_words])


def _normalize_word_core(tok: str) -> str:
    return _NON_ALNUM_RE.sub("", (tok or "").lower())


def _is_short_question(sent_text: str) -> bool:
    s = (sent_text or "").strip()
    return s.endswith("?") and len(s.split()) <= 4


def detect_boundary_issues(cleaned_text: str, *, nlp: Any | None = None) -> list[tuple[str, str]]:
    """Detect high-confidence sentence fragments and smashed run-on clauses in cleaned prose."""
    text = (cleaned_text or "").strip()
    if not text:
        return []

    issues: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, excerpt: str) -> None:
        ex = _short_excerpt(excerpt.strip())
        if not ex:
            return
        key = (kind, ex.lower())
        if key not in seen:
            seen.add(key)
            issues.append((kind, ex))

    # 1. Hanging-word period (regex, works with or without spaCy).
    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    for s in raw_sents:
        if s.endswith("."):
            last_tok = s.split()[-1].rstrip("\"'”’)")
            if last_tok.lower() not in _ABBREV_END_LOW:
                core = _normalize_word_core(last_tok)
                if core in _HANGING_PERIOD_WORDS:
                    tail = " ".join(s.split()[-5:])
                    _add("broken_fragment", tail)

    # 2. Unpunctuated run-on clause (>= 38 words between punctuation, or unpunctuated mid-sentence topic transition).
    for span in _CLAUSE_PUNCT_SPLIT_RE.split(text):
        words = span.split()
        if len(words) >= 38:
            _add("run_on_clause", " ".join(words[:8]))
        elif len(words) >= 8:
            for m in _MID_SENT_TRANSITION_RE.finditer(span):
                before_words = span[: m.start()].split()
                if len(before_words) >= 4:
                    ctx_start = max(0, len(before_words) - 2)
                    after_words = span[m.start() :].split()[:5]
                    _add("run_on_clause", " ".join(before_words[ctx_start:] + after_words))
                    break

    # 3. Syntactic fragment checks via already-loaded spaCy model.
    if nlp is not None:
        try:
            doc = nlp(text)
            sents = [s for s in doc.sents if s.text.strip()]
        except Exception:
            sents = []
        if len(sents) >= 2:
            for idx, sent in enumerate(sents):
                s_text = sent.text.strip()
                word_toks = [t for t in sent if not t.is_space and not t.is_punct]
                n_words = len(word_toks)
                if n_words < 2:
                    continue
                first = word_toks[0]
                first_low = first.lower_
                prev_text = sents[idx - 1].text.strip() if idx > 0 else ""

                # 3a. Dangling subordinate clause (e.g. "Because you've already said...").
                # WHY: spaCy sometimes tags sentence-initial "Because" before an adverb/clause as
                # dep_="prep" (ID 166: "Because yesterday I was told..."). Exclude "Because of".
                if (
                    n_words >= 6
                    and first_low in _SUBORDINATOR_START_WORDS
                    and not _is_short_question(prev_text)
                    and (
                        first.dep_ == "mark"
                        or (first_low == "which" and first.dep_ in {"nsubj", "dobj", "pobj"})
                        or (first_low == "because" and first.dep_ == "prep" and word_toks[1].lower_ != "of")
                    )
                    and first.head.i == sent.root.i
                ):
                    _add("broken_fragment", s_text)
                    continue

                # 3b. Bare noun before and/or/but + verb (e.g. "Session and tell it to figure it out.").
                if (
                    n_words >= 3
                    and first.pos_ in {"NOUN", "PROPN"}
                    and word_toks[1].pos_ == "CCONJ"
                    and word_toks[1].lower_ in {"and", "or", "but"}
                    and word_toks[2].pos_ == "VERB"
                    and word_toks[1].i == first.i + 1
                ):
                    _add("broken_fragment", s_text)
                    continue

                # 3c. Orphan NP fused before subject pronoun + aux/verb (e.g. "A shell I don't know for what reason.").
                if n_words >= 5 and first.pos_ == "DET" and first_low in {"a", "an", "the", "this", "that", "my", "your", "our", "their"}:
                    j = 1
                    while j < n_words and j <= 3 and word_toks[j].pos_ in {"ADJ", "ADV", "NUM"}:
                        j += 1
                    if j + 2 < n_words and word_toks[j].pos_ in {"NOUN", "PROPN"}:
                        noun_tok = word_toks[j]
                        subj_tok = word_toks[j + 1]
                        verb_tok = word_toks[j + 2]
                        has_comma_between = any(
                            t.text == "," for t in doc[noun_tok.i + 1 : subj_tok.i]
                        )
                        if (
                            not has_comma_between
                            and subj_tok.pos_ == "PRON"
                            and subj_tok.dep_ in {"nsubj", "nsubjpass"}
                            and verb_tok.pos_ in {"AUX", "VERB"}
                            and (
                                noun_tok.head.i == verb_tok.i
                                or noun_tok.head.i == subj_tok.head.i
                                or (
                                    noun_tok.dep_ == "ROOT"
                                    and subj_tok.head.dep_ == "relcl"
                                    and subj_tok.head.head.i == noun_tok.i
                                )
                            )
                        ):
                            _add("broken_fragment", s_text)
                            continue

                # 3d. Long verbless fragment ending in period without colon (e.g. header/list guard).
                if (
                    n_words >= 5
                    and s_text.endswith(".")
                    and ":" not in s_text
                    and sum(1 for t in word_toks if t.is_alpha and len(t.text) >= 2) >= 5
                    and not any(t.pos_ in {"VERB", "AUX"} for t in word_toks)
                ):
                    _add("broken_fragment", s_text)
                    continue

                # 3e. Dangling infinitive fragment (e.g. ID 177 "To automate, I think." or ID 14 "To fix.").
                if (
                    first_low == "to"
                    and first.pos_ == "PART"
                    and n_words >= 2
                    and word_toks[1].pos_ == "VERB"
                    and s_text.endswith(".")
                ):
                    root = sent.root
                    is_bare_inf = root.tag_ == "VB" and not any(
                        ch.dep_ == "aux" and ch.tag_ in _FINITE_VERB_TAGS for ch in root.children
                    )
                    is_hedge_inf = (
                        root.lemma_.lower() in _HEDGE_VERBS
                        and root.i >= word_toks[-1].i - 1
                        and not any(ch.dep_ in {"ccomp", "dobj", "obj", "xcomp"} for ch in root.children)
                    )
                    if is_bare_inf or is_hedge_inf:
                        _add("broken_fragment", s_text)
                        continue

                # 3f. Negated participle fragment without a finite auxiliary (e.g. ID 172 "Not thrown away, but paused...").
                # WHY: Do not require trailing "." because quoted questions inside the fragment can split sents on "?".
                if (
                    first_low == "not"
                    and n_words >= 4
                    and word_toks[1].tag_ in {"VBN", "VBG"}
                    and sent.root.i == word_toks[1].i
                    and not any(ch.pos_ == "AUX" and ch.tag_ in _FINITE_VERB_TAGS for ch in sent.root.children)
                ):
                    _add("broken_fragment", s_text)

        # 3g. Strict comma-spliced and overlong chained run-on sentences (runs even for single-sentence output).
        for sent in sents:
            s_text = sent.text.strip()
            word_toks = [t for t in sent if not t.is_space and not t.is_punct]
            n_words = len(word_toks)
            if n_words < 28:
                continue
            st = [t for t in sent if not t.is_space]

            if n_words >= 45:
                coord_indep = 0
                for k, tok in enumerate(st):
                    if (
                        tok.lower_ in {"and", "but", "so"}
                        and tok.pos_ in {"CCONJ", "ADV", "SCONJ"}
                        and 4 < k < len(st) - 2
                        and st[k - 1].text == ","
                    ):
                        nxt = st[k + 1]
                        if nxt.dep_ in {"nsubj", "nsubjpass", "expl"} or (
                            nxt.pos_ in {"ADV", "DET"}
                            and k + 3 < len(st)
                            and st[k + 2].dep_ in {"nsubj", "nsubjpass"}
                        ):
                            coord_indep += 1
                if coord_indep >= 2:
                    _add("run_on_clause", s_text)
                    continue

            for k, tok in enumerate(st):
                if tok.text != "," or k < 5 or k + 2 >= len(st):
                    continue
                nxt = st[k + 1]
                nxt2 = st[k + 2]
                if not (
                    nxt.lower_ in _SPLICE_PRON_SUBJECTS
                    and nxt.dep_ in {"nsubj", "nsubjpass", "expl"}
                    and nxt2.tag_ in _FINITE_VERB_TAGS
                ):
                    continue
                nxt_head = nxt.head
                if nxt_head.lemma_.lower() in _HEDGE_VERBS:
                    continue
                if nxt_head.dep_ not in {"ROOT", "parataxis", "ccomp", "conj"} or any(
                    ch.dep_ == "mark" for ch in nxt_head.children
                ):
                    continue
                prev_c = max((i2 for i2 in range(k - 1, -1, -1) if st[i2].text in {",", ":", ";"}), default=-1)
                span_toks = [t for t in st[prev_c + 1 : k] if not t.is_punct]
                left_all = [t for t in st[:k] if not t.is_punct]
                if not span_toks or not left_all:
                    continue
                if left_all[0].lower_ in _SUBORD_CLAUSE_WORDS:
                    continue
                if span_toks[0].pos_ in {"ADP", "ADV", "SCONJ"}:
                    continue
                if any(t.lower_ in _SUBORD_CLAUSE_WORDS for t in span_toks[:3]):
                    continue
                if span_toks[-1].lower_ in {"know", "mean", "like", "is", "was", "says", "said", "told"}:
                    continue
                has_indep_left = any(
                    t.tag_ in _FINITE_VERB_TAGS
                    and t.dep_ in {"ROOT", "ccomp", "conj"}
                    and any(ch.dep_ in {"nsubj", "nsubjpass", "expl"} for ch in t.children)
                    and not any(ch.dep_ == "mark" for ch in t.children)
                    for t in left_all
                )
                span_has_verb_or_adj = any(t.tag_ in _FINITE_VERB_TAGS or t.pos_ == "ADJ" for t in span_toks)
                if has_indep_left and span_has_verb_or_adj:
                    ex_start = max(0, k - 4)
                    ex_end = min(len(st), k + 5)
                    excerpt = " ".join(t.text for t in st[ex_start:ex_end] if not t.is_space)
                    _add("run_on_clause", excerpt)
                    break

    return issues


def verify_cleaned_transcript(
    raw_text: str,
    cleaned_text: str,
    *,
    context: Any | None = None,
    vocabulary: list[str] | tuple[str, ...] | None = None,
    domain_terms: list[str] | tuple[str, ...] | None = None,
    phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
    nlp: Any | None = None,
) -> VerificationResult:
    """Audit full-context LLM output against raw ASR words to block drift, censoring, and chatter."""
    raw_clean = (raw_text or "").strip()
    out = _THINK_BLOCK_RE.sub("", cleaned_text or "").strip()
    if out.startswith("```") and out.endswith("```"):
        lines = out.splitlines()
        if len(lines) >= 3:
            out = "\n".join(lines[1:-1]).strip()
    out = _LEAKED_PAUSE_RE.sub(" ", out)
    out = _MULTI_SPACE_RE.sub(" ", out)
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = "\n".join(line.strip() for line in out.splitlines()).strip()

    if not out:
        return VerificationResult(ok=False, text=raw_clean, notes=["empty_output"], drift_ratio=1.0)

    out_low = out.lower()
    if "[active context" in out_low or "read-only reference" in out_low:
        return VerificationResult(ok=False, text=raw_clean, notes=["context_leak"], drift_ratio=1.0)

    raw_low = raw_clean.lower()
    if (
        ("important: keep every original word" in out_low and "important: keep every original word" not in raw_low)
        or ("important: restore full natural" in out_low and "important: restore full natural" not in raw_low)
        or ("important: do not introduce" in out_low and "important: do not introduce" not in raw_low)
        or ("important: do not drop" in out_low and "important: do not drop" not in raw_low)
        or ("important: fix the sentence fragment" in out_low and "important: fix the sentence fragment" not in raw_low)
        or ("important: add natural commas or a sentence break" in out_low and "important: add natural commas or a sentence break" not in raw_low)
        or ("important: split distinct independent sentences" in out_low and "important: split distinct independent sentences" not in raw_low)
    ):
        return VerificationResult(ok=False, text=raw_clean, notes=["prompt_leak"], drift_ratio=1.0)
    if _META_PREAMBLE_RE.search(out) and not _META_PREAMBLE_RE.search(raw_clean):
        return VerificationResult(ok=False, text=raw_clean, notes=["meta_preamble"], drift_ratio=1.0)

    if "—" in out and "em dash" not in raw_low and "em-dash" not in raw_low and "—" not in raw_clean:
        out = _EM_DASH_RE.sub(", ", out)

    # WHY: Normalize curly/smart quotes emitted by the LLM when raw input uses straight
    # ASCII quotes so adjacent rolling blocks never mix apostrophe or quote styles.
    for smart_q, ascii_q in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        if smart_q in out and smart_q not in raw_clean:
            out = out.replace(smart_q, ascii_q)

    is_terminal_ctx = bool(context is not None and getattr(context, "is_terminal", False))
    if out and out[-1].isalnum() and not is_terminal_ctx:
        out = out + "."

    raw_norm = _normalize_for_alignment(raw_clean)
    clean_norm = _normalize_for_alignment(out)
    raw_count = len(raw_norm)
    clean_count = len(clean_norm)

    sent_marks = len(_SENT_PUNCT_RE.findall(out))
    comma_marks = out.count(",")
    if clean_count >= 35 and sent_marks <= 1 and comma_marks == 0:
        return VerificationResult(ok=False, text=raw_clean, notes=["punctuation_collapse"], drift_ratio=1.0)
    if clean_count >= 80 and (sent_marks + comma_marks) < max(2, clean_count // 45):
        return VerificationResult(ok=False, text=raw_clean, notes=["punctuation_collapse"], drift_ratio=1.0)

    if raw_count > 0:
        if clean_count > max(raw_count + 8, int(raw_count * 1.22) + 5):
            return VerificationResult(ok=False, text=raw_clean, notes=["bloat"], drift_ratio=1.0)
        if raw_count >= 10 and clean_count < max(3, int(raw_count * 0.35)):
            return VerificationResult(ok=False, text=raw_clean, notes=["truncation"], drift_ratio=1.0)

    raw_prof = set(_profanity_tokens(raw_clean))
    clean_prof = set(_profanity_tokens(out))
    if raw_prof:
        raw_tok_set = set(_ALPHA_STAR_RE.findall(raw_low))
        clean_tok_set = set(_ALPHA_STAR_RE.findall(out.lower()))
        missing_prof = raw_prof - clean_prof
        euphemized = False
        for root in missing_prof:
            euphs = _EUPHEMISM_MAP.get(root)
            if euphs and (euphs & (clean_tok_set - raw_tok_set)):
                euphemized = True
                break
        if euphemized:
            return VerificationResult(ok=False, text=raw_clean, notes=["profanity_censored"], drift_ratio=1.0)
        non_retracted_prof = {r for r in raw_prof if not _profanity_was_explicitly_retracted(raw_low, r)}
        if non_retracted_prof and len(clean_prof & non_retracted_prof) < len(non_retracted_prof) * 0.5:
            return VerificationResult(ok=False, text=raw_clean, notes=["profanity_censored"], drift_ratio=1.0)

    extra_cand_terms = [
        str(getattr(c, "term", "") or "").strip()
        for c in (phonetic_candidates or ())
        if str(getattr(c, "term", "") or "").strip()
    ]
    merged_domain = list(domain_terms or ()) + extra_cand_terms
    ctx_terms = _collect_context_terms(context, vocabulary, merged_domain)
    phonetic_cand_spans: list[tuple[set[str], set[str]]] = []
    for cand in phonetic_candidates or ():
        c_term = str(getattr(cand, "term", "") or "").strip()
        c_span = str(getattr(cand, "span", "") or "").strip()
        if not c_term or not c_span:
            continue
        t_keys = {
            k
            for k in (
                [_NON_ALNUM_RE.sub("", tok) for tok in _ALNUM_SEQ_RE.findall(c_term.lower())]
                + [_NON_ALNUM_RE.sub("", c_term.lower())]
            )
            if len(k) >= 2
        }
        s_keys = {
            _NON_ALNUM_RE.sub("", tok)
            for tok in _ALNUM_SEQ_RE.findall(c_span.lower())
            if len(_NON_ALNUM_RE.sub("", tok)) >= 2
        }
        if t_keys and s_keys:
            phonetic_cand_spans.append((t_keys, s_keys))

    def _is_grounded_ctx_term(
        ct_compact: str,
        r_slice_vals: list[str],
        r_join_val: str,
        local_win_vals: set[str],
    ) -> bool:
        # WHY: Active window/app title and glossary terms must NEVER unconditionally
        # authorize replacing unrelated spoken words (e.g. "activate this project" ->
        # "activate the Antigravity application" in ID 116). Require phonetic similarity
        # to the replaced raw span or a matched phonetic candidate span in local context.
        if ct_compact not in ctx_terms:
            return False
        if r_join_val and phonetic_similarity(r_join_val, ct_compact) >= 0.48:
            return True
        if any(phonetic_similarity(rt, ct_compact) >= 0.48 for rt in r_slice_vals):
            return True
        local_compact = {_NON_ALNUM_RE.sub("", t) for t in local_win_vals if _NON_ALNUM_RE.sub("", t)}
        r_compact = {_NON_ALNUM_RE.sub("", t) for t in r_slice_vals if _NON_ALNUM_RE.sub("", t)}
        for t_keys, s_keys in phonetic_cand_spans:
            if ct_compact in t_keys and (s_keys & r_compact or s_keys & local_compact):
                return True
        return False

    raw_norm_set = set(raw_norm)
    raw_compact_set = {_NON_ALNUM_RE.sub("", t) for t in raw_norm if _NON_ALNUM_RE.sub("", t)}
    run_chars: list[str] = []
    for tok in raw_norm:
        al = _NON_ALNUM_RE.sub("", tok)
        if len(al) == 1:
            run_chars.append(al)
        else:
            if len(run_chars) >= 2:
                raw_compact_set.add("".join(run_chars))
            run_chars = []
    if len(run_chars) >= 2:
        raw_compact_set.add("".join(run_chars))

    surface_by_norm: dict[str, list[tuple[str, bool]]] = {}
    for surf, at_start in _extract_raw_case_tokens_with_sent_flag(out):
        key = re.sub(r"[^a-z0-9.]", "", surf.lower()).strip(".")
        if key:
            surface_by_norm.setdefault(key, []).append((surf, at_start))

    sm = difflib.SequenceMatcher(None, raw_norm, clean_norm, autojunk=False)
    unjustified = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue

        if tag == "delete":
            # WHY: Previously required >=12 deleted tokens, >=7 unique content words, and
            # ±40/±35 forgiveness windows, letting entire sentences vanish (e.g. ID 116's
            # "I tried to spell the word that failed that starts with an s."). Checking
            # spans >=9 tokens with >=5 content words, >=4 truly lost, and ±18/±20 windows
            # catches dropped clauses while avoiding false rejects on short false starts.
            d_slice = raw_norm[i1:i2]
            if len(d_slice) >= 9:
                content_del = list(
                    dict.fromkeys(
                        t
                        for t in d_slice
                        if t not in _GLUE_WORDS
                        and t not in _FILLER_TOKENS
                        and t not in _CLAUSE_FILLER_WORDS
                        and len(t) >= 2
                    )
                )
                if len(content_del) >= 5:
                    ctx_window = " ".join(raw_norm[max(0, i1 - 4) : min(len(raw_norm), i2 + 8)])
                    if not _RETRACTION_CUE_RE.search(ctx_window) and not _INLINE_RETRACT_RE.search(ctx_window):
                        nearby_raw = set(raw_norm[max(0, i1 - 18) : i1]) | set(
                            raw_norm[i2 : min(len(raw_norm), i2 + 18)]
                        )
                        near_clean = set(clean_norm[max(0, j1 - 20) : min(len(clean_norm), j2 + 20)])
                        truly_lost = [t for t in content_del if t not in near_clean and t not in nearby_raw]
                        if len(truly_lost) >= 4:
                            return VerificationResult(
                                ok=False,
                                text=raw_clean,
                                notes=["dropped_clause"],
                                drift_ratio=len(truly_lost) / float(max(1, raw_count)),
                            )
            continue

        r_slice = raw_norm[i1:i2]
        c_slice = clean_norm[j1:j2]
        r_join = "".join(_NON_ALNUM_RE.sub("", t) for t in r_slice)
        c_join = "".join(_NON_ALNUM_RE.sub("", t) for t in c_slice)
        local_win = set(raw_norm[max(0, i1 - 12) : min(len(raw_norm), i2 + 12)])

        for ct in c_slice:
            ct_compact = _NON_ALNUM_RE.sub("", ct)
            if not ct_compact or ct in raw_norm_set or ct_compact in raw_compact_set:
                continue
            if ct in local_win:
                continue
            if _is_grounded_ctx_term(ct_compact, r_slice, r_join, local_win):
                continue
            surf_hits = surface_by_norm.get(ct) or []
            suspect_surf = next(
                (surf for surf, at_start in surf_hits if _is_suspect_proper_or_acronym(surf, at_start)),
                None,
            )
            if suspect_surf is None:
                continue
            if r_join and phonetic_similarity(r_join, ct_compact) >= 0.58:
                continue
            if any(phonetic_similarity(rt, ct_compact) >= 0.58 for rt in r_slice):
                continue
            return VerificationResult(
                ok=False,
                text=raw_clean,
                notes=[f"ungrounded_term:{suspect_surf}"],
                drift_ratio=1.0,
            )

        if r_join and c_join and (r_join == c_join or _token_looks_similar(r_join, c_join)):
            continue

        if tag == "insert":
            novel_content = [
                t
                for t in c_slice
                if t not in _GLUE_WORDS
                and not _is_grounded_ctx_term(_NON_ALNUM_RE.sub("", t), r_slice, r_join, local_win)
                and t not in local_win
                and not _NUM_ONLY_RE.fullmatch(t)
            ]
            if len(novel_content) >= 5:
                return VerificationResult(
                    ok=False,
                    text=raw_clean,
                    notes=[f"verbatim_drift:insert:{len(novel_content)}"],
                    drift_ratio=len(novel_content) / float(max(1, clean_count)),
                )
            unjustified += len(novel_content)
            continue

        if len(r_slice) <= 2 and len(c_slice) <= 2 and all(t in _GLUE_WORDS for t in c_slice):
            continue
        for ct in c_slice:
            ct_compact = _NON_ALNUM_RE.sub("", ct)
            if (
                ct in _GLUE_WORDS
                or _is_grounded_ctx_term(ct_compact, r_slice, r_join, local_win)
                or ct in local_win
            ):
                continue
            if _NUM_ONLY_RE.fullmatch(ct) and any(_NUM_ONLY_RE.fullmatch(rt) for rt in r_slice):
                continue
            if any(_token_looks_similar(rt, ct) for rt in r_slice):
                continue
            unjustified += 1

    drift_ratio = unjustified / float(max(1, clean_count))
    if unjustified >= 4 and drift_ratio > 0.14:
        return VerificationResult(
            ok=False,
            text=raw_clean,
            notes=[f"verbatim_drift:{unjustified}/{clean_count}"],
            drift_ratio=drift_ratio,
        )

    boundary_issues = detect_boundary_issues(out, nlp=nlp)
    if boundary_issues:
        return VerificationResult(
            ok=False,
            text=out,
            notes=[f"{kind}:{excerpt}" for kind, excerpt in boundary_issues[:2]],
            drift_ratio=drift_ratio,
        )

    return VerificationResult(ok=True, text=out, notes=[], drift_ratio=drift_ratio)
