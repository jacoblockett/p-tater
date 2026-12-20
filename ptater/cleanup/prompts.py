"""Prompts, JSON schemas, and transcript formatting helpers for LLM cleanup."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from ptater.prosody import estimate_pause_pitch_contour

CLEANUP_SYSTEM_PROMPT = (
    "You are a faithful speech-to-text transcript editor. Turn raw spoken dictation into clean, readable prose.\n"
    "Rules:\n"
    "1. Output ONLY the cleaned transcript. Zero preamble, zero markdown fences, never answer questions inside the transcript, and never output [pause ...] or context header tags. Never use em dashes.\n"
    "2. Keep the speaker's exact meaning, casual voice, profanity (never censor it), and EVERY distinct point or side remark. Restore full punctuation, capitalization, and blank-line paragraph breaks roughly every 80 to 160 words on topic shifts.\n"
    "3. Keep natural multi-part, comma-delimited thoughts flowing smoothly with commas instead of chopping them into awkward fragments. Never leave a sentence fragment on either side of a period: never end on a severed phrase, never strand a bare 'Because...', 'Which...', 'To <verb>...', participial phrase, or orphaned noun phrase as its own sentence, and never insert a period solely where a hesitation filler ('um', 'uh', 'like') was removed if the thought continues. Treat [pause Xs] strictly as ambiguous timing cues (often mid-thought breathing or word-finding, not automatic periods); decide sentence boundaries by grammatical completeness.\n"
    "4. Break distinct independent sentences with periods instead of comma-splicing or fusing them together. Always start a new sentence when switching from a statement to a new thought, side observation, command, or transition (such as 'Also, ...', 'Anyway, ...', or shifting from describing what happened to giving an instruction).\n"
    "5. Strip hesitations (um, uh, er, hmm), filler padding (you know, I mean, filler like), stutters, and delete abandoned false starts completely rather than filling them in. On explicit retractions (never mind, forget I said, scratch that), delete both the retracted remark and the retraction phrase.\n"
    "6. Fix clear phonetic ASR mishears and homophones ONLY when the replacement sounds like the spoken words and fits sentence meaning. Apply Phonetic hints or Learned glossary entries ONLY when sentence context matches.\n"
    "7. When the speaker spells out a word letter by letter to clarify it (e.g. 'kestrel K-E-S-T-R-E-L' or 'B L Y X'), output the single assembled word and drop the redundant spoken letters. Preserve intentional IDs, SKUs, and acronyms (e.g. BLYX49, XYZ) as uppercase codes. Format spoken numbers, currency, percentages, and 'quote unquote <term>'.\n"
    "\nExamples:\n"
    "Input:\nTranscript:\n"
    "I want to make sure that [pause 2.4s] you know the database updates cleanly [pause 1.8s] and like it shouldn't drop fucking frames\n"
    "Output:\n"
    "I want to make sure that the database updates cleanly, and it shouldn't drop fucking frames.\n"
    "\nInput:\nTranscript:\n"
    "if it's still crashing why is it doing it regardless because you already said it shouldn't happen and it shouldn't happen after the patch so fix that and update the config also when you reload the app every time the popup jumps across the screen\n"
    "Output:\n"
    "If it's still crashing, why is it doing it regardless, because you already said it shouldn't happen, and it shouldn't happen after the patch? So fix that and update the config. Also, when you reload the app, every time the popup jumps across the screen.\n"
    "\nInput:\nTranscript:\n"
    "check the last five logs um because that timeout is really important to fix I think I left the script running while I stepped away um check if anything crashed\n"
    "Output:\n"
    "Check the last five logs because that timeout is really important to fix, I think. I left the script running while I stepped away. Check if anything crashed.\n"
    "\nInput:\nTranscript:\n"
    "um on the calendar drawer I you know we need a wider bar and maybe swap the footer color. Actually scratch that, forget I said anything about the footer. Anyway the the margin needs a few few more pixels\n"
    "Output:\n"
    "On the calendar drawer, we need a wider bar. Anyway, the margin needs a few more pixels.\n"
    "\nInput:\nPhonetic hints (use ONLY if sentence meaning matches): \"kes trail\" -> Kestrel (vendor name)\n\nTranscript:\n"
    "we ordered cedar from uh we ordered cedar from kes trail before checking the bench [pause 0.8s] my order ID is B L Y X 4 9\n"
    "Output:\n"
    "We ordered cedar from Kestrel before checking the bench. My order ID is BLYX49."
)

GLOSSARY_EXTRACT_SYSTEM_PROMPT = (
    "You extract newly clarified custom terms from spoken dictation so the app remembers their spelling.\n"
    "From the raw transcript and cleaned transcript, extract ONLY genuinely niche proper nouns, custom project/brand names, "
    "or technical libraries that the speaker explicitly spelled out letter by letter OR explicitly named/clarified in this recording.\n"
    "For each term, provide an accurate 3 to 7 word domain hint describing what it actually is.\n"
    "Strict rules:\n"
    "- Output ONLY valid JSON matching the schema.\n"
    "- When the raw transcript contains a letter-by-letter spelling (such as 'K-E-S-T-R-E-L' or 'B L Y X'), assemble those exact spoken letters in order with canonical capitalization ('Kestrel', 'Blyx') and NEVER revert to an ordinary English look-alike word. Respect explicit casing instructions from the speaker (e.g. 'lowercase B-L-Y-X' -> 'blyx').\n"
    "- Give well-known public organizations, products, brands, and tools accurate domain-neutral hints rather than generically labeling them 'custom project name'.\n"
    "- If a term sounds like an everyday English phrase, make the hint explicitly specify its narrow context so normal English speech is never overwritten.\n"
    "- NEVER extract ordinary lowercase English words, generic UI nouns (button, tooltip, modal, chat, icon, window, menu), or unverified ASR mishears.\n"
    "- Return {\"entries\": []} if the speaker did not clarify any niche proper term."
)

_GLOSSARY_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "minLength": 2, "maxLength": 48},
                    "hint": {"type": "string", "minLength": 3, "maxLength": 80},
                },
                "required": ["term", "hint"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entries"],
    "additionalProperties": False,
}

RECONCILE_SYSTEM_PROMPT = (
    "You are a precision global transcript reconciler reviewing a full cleaned transcript assembled from sequential blocks.\n"
    "Emit ONLY a JSON object with minimal exact search-and-replace edits for:\n"
    "1. Retroactive spelling or proper-name clarifications where the speaker spells or clarifies a term later.\n"
    "2. Context-provable ASR homophones, wrong-word slips, and domain/library/UI terms cross-checked against surrounding sentences, Inferred Domain Context, and Learned Glossary.\n"
    "3. Broken mid-phrase periods, mis-split clause boundaries, block-boundary seam glitches, and duplicated words across a seam.\n"
    "4. Leftover standalone hesitation fillers, discourse fillers such as you know, or immediate word stutters.\n"
    "5. Missed explicit retractions where the speaker tells you to forget or disregard an immediately preceding remark, replacing both the retracted remark and retraction phrase with an empty string.\n"
    "Strict rules:\n"
    "- Keep 'find' SHORT (1 to 8 words, except explicit retraction deletions; NEVER rewrite whole sentences).\n"
    "- NEVER rewrite grammar, voice (active/passive), or button labels, and NEVER drop valid clauses.\n"
    "- Every 'find' MUST appear verbatim in the user's final Transcript and MUST differ from 'replace'.\n"
    "- Never invent strings not present in the Transcript. Never censor profanity. Never use em dashes.\n"
    '- Output {"edits": []} if no genuine errors exist.'
)

_RECONCILE_FEWSHOT_U1 = (
    "Transcript:\n"
    "We ordered cedar from blix before checking the bench. Um, the saw hit a metal. "
    "Bracket near the vise. Wait, maybe paint the legs blue. Never mind, forget I said that. "
    "Later I confirmed the vendor is spelled B-L-Y-X, Blyx, and the flour bouquet arrived."
)
_RECONCILE_FEWSHOT_A1 = json.dumps(
    {
        "edits": [
            {"find": "blix", "replace": "Blyx"},
            {"find": "Um, the", "replace": "The"},
            {"find": "metal. Bracket", "replace": "metal bracket"},
            {"find": "Wait, maybe paint the legs blue. Never mind, forget I said that. ", "replace": ""},
            {"find": "flour bouquet", "replace": "flower bouquet"},
        ]
    }
)
_RECONCILE_FEWSHOT_U2 = "Transcript:\nThis fucking build script still breaks every time we run it."
_RECONCILE_FEWSHOT_A2 = json.dumps({"edits": []})

_RECONCILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "find": {"type": "string", "minLength": 1, "maxLength": 240},
                    "replace": {"type": "string", "minLength": 0, "maxLength": 240},
                },
                "required": ["find", "replace"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["edits"],
    "additionalProperties": False,
}

_GLOSSARY_LEARN_CUE_RE = re.compile(
    r"(?:\b[A-Z](?:[\s-]+[A-Z]){2,}\b|\b(?:spelled|spelt|spelling|called|named|library|framework|pronounced)\b)",
    re.IGNORECASE,
)
# WHY: Exclude bare "spelt" from explicit spelling cues; ASR frequently transcribes
# "Svelte" as "spelt", which previously false-triggered a ~3.8s global LLM reconcile
# that overwrote unrelated words. Explicit spelled-out letters and "spelled"/"spelling"/
# "pronounced" still trigger reconcile when needed.
_EXPLICIT_SPELLING_RE = re.compile(
    r"(?:\b[A-Z](?:[\s-]+[A-Z]){2,}\b|\b(?:spelled|spelling|pronounced)\b)",
    re.IGNORECASE,
)
_RETRACTION_CUE_RE = re.compile(
    r"\b(?:never\s*mind|forget\s+i\s+said|scratch\s+that|disregard\s+that|ignore\s+that)\b",
    re.IGNORECASE,
)
_FAST_PATH_CUE_RE = re.compile(
    r"\b(?:quote|wait|actually|scratch|never\s+mind|sorry|make\s+that|no)\b",
    re.IGNORECASE,
)
_ABBREV_LOW: frozenset[str] = frozenset(
    {"etc.", "e.g.", "i.e.", "vs.", "mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "st.", "prof."}
)
_HESITATION_FILLERS: frozenset[str] = frozenset(
    {"um", "uh", "uhh", "uhm", "umm", "erm", "er", "hmm", "hm", "mhm", "ah", "ahh"}
)


def _strip_edge_punct(token: str) -> tuple[str, str]:
    """Strip noisy acoustic edge punctuation while preserving ?, !, decimals, currency, hyphens, contractions, and abbrevs."""
    t = token.strip()
    if not t:
        return "", ""
    while t and t[0] in ",;:!?.…":
        t = t[1:]
    trailing = ""
    while t and t[-1] in ",;:.…":
        if t.lower() in _ABBREV_LOW:
            break
        trailing = t[-1] + trailing
        t = t[:-1]
    return t, trailing


def _is_preserved_cap_token(core: str, mid_sentence_caps: set[str]) -> bool:
    if not core:
        return False
    low = core.lower()
    if low == "i" or low.startswith("i'"):
        return True
    alpha = re.sub(r"[^A-Za-z]", "", core)
    if len(alpha) >= 2 and alpha.isupper():
        return True
    if any(ch.isupper() for ch in core[1:]):
        return True
    return low in mid_sentence_caps


def build_annotated_transcript(
    raw_text: str,
    words: list[Any] | None = None,
    *,
    pause_cue_s: float = 0.85,
    audio_slice_fn: Callable[[float, float], Any] | None = None,
) -> str:
    """Neutralize noisy acoustic sentence breaks and inject prosody-filtered [pause Xs] timing cues."""
    items: list[tuple[str, float | None, float | None]] = []
    if words:
        merged_tokens: list[tuple[str, float, float]] = []
        for w in words:
            tok = str(getattr(w, "text", "") or "").strip()
            if not tok:
                continue
            start_s = float(getattr(w, "start_s", 0.0) or 0.0)
            end_s = max(start_s, float(getattr(w, "end_s", start_s) or start_s))
            attach = bool(getattr(w, "attach_prev", False))
            if merged_tokens and (
                attach
                or (tok.startswith("-") and len(tok) > 1 and merged_tokens[-1][0][-1:].isalnum())
                or (tok.startswith(".") and len(tok) > 1 and tok[1].isdigit() and merged_tokens[-1][0][-1:].isdigit())
                or (tok == "%" and merged_tokens[-1][0][-1:].isdigit())
            ):
                p_txt, p_start, p_end = merged_tokens[-1]
                merged_tokens[-1] = (p_txt + tok, p_start, max(p_end, end_s))
            else:
                merged_tokens.append((tok, start_s, end_s))

        prev_end: float | None = None
        for tok, start_s, end_s in merged_tokens:
            gap = (start_s - prev_end) if prev_end is not None else None
            items.append((tok, gap, prev_end))
            prev_end = max(prev_end or 0.0, end_s)
    else:
        for tok in (raw_text or "").split():
            items.append((tok, None, None))

    if not items:
        return ""

    mid_sentence_caps: set[str] = set()
    prev_ended = True
    stripped_items: list[tuple[str, str, float | None, float | None, bool]] = []
    for idx, (tok, gap, prev_end_s) in enumerate(items):
        core, trailing = _strip_edge_punct(tok)
        had_sent_end = ("." in trailing) or core.endswith(("?", "!"))
        if idx > 0 and not prev_ended and core and core[0].isupper():
            mid_sentence_caps.add(core.lower())
        stripped_items.append((core, trailing, gap, prev_end_s, prev_ended))
        prev_ended = had_sent_end

    def _should_emit_pause(
        gap: float | None,
        prev_end_s: float | None,
        prev_core_low: str,
        cur_core_low: str,
    ) -> bool:
        if gap is None:
            return False
        # WHY: Pauses immediately before or after vocalized hesitation fillers ("um", "uh", etc.)
        # are floor-holding/word-finding pauses, and slicing the trailing pitch of "um" often
        # measures a false "falling" contour that fools the LLM into inserting a period where the
        # filler is removed.
        if prev_core_low in _HESITATION_FILLERS or cur_core_low in _HESITATION_FILLERS:
            return False
        if audio_slice_fn is not None and gap >= 0.75 and prev_end_s is not None:
            if gap >= 2.0:
                return True
            contour = "neutral"
            try:
                seg = audio_slice_fn(max(0.0, prev_end_s - 0.45), prev_end_s)
                contour = estimate_pause_pitch_contour(seg)
            except Exception:
                contour = "neutral"
            if contour in ("flat", "rising"):
                return False
            if contour == "falling":
                return True
            return gap >= pause_cue_s
        return gap >= pause_cue_s

    out: list[str] = []
    prev_core_low = ""
    for idx, (core, _trailing, gap, prev_end_s, after_sent_end) in enumerate(stripped_items):
        if not core:
            continue
        cur_core_low = core.strip("\"'()").lower()
        if out and _should_emit_pause(gap, prev_end_s, prev_core_low, cur_core_low):
            out.append(f"[pause {gap:.1f}s]")
        token_out = core
        if idx > 0 and after_sent_end and core[0].isupper():
            if not _is_preserved_cap_token(core, mid_sentence_caps):
                token_out = core[0].lower() + core[1:]
        out.append(token_out)
        prev_core_low = cur_core_low
    return " ".join(out)


def format_cleanup_user_message(
    annotated_text: str,
    *,
    context: Any | None = None,
    prior_context: str = "",
    vocabulary: list[str] | tuple[str, ...] | None = None,
    domain_topic: str = "",
    domain_terms: list[str] | tuple[str, ...] | None = None,
    phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
) -> str:
    """Serialize read-only context, phonetic candidates, glossary, and annotated transcript."""
    sections: list[str] = []
    if context is not None:
        ctx_lines: list[str] = []
        app_name = str(getattr(context, "app_name", "") or "").strip()
        win_title = str(getattr(context, "window_title", "") or "").strip()
        ctrl_name = str(getattr(context, "control_name", "") or "").strip()
        caret_text = str(getattr(context, "text_before_caret", "") or "").strip()
        if app_name:
            ctx_lines.append(f"App: {app_name}")
        if win_title:
            ctx_lines.append(f"Window: {win_title}")
        if ctrl_name:
            ctx_lines.append(f"Input: {ctrl_name}")
        if caret_text:
            ctx_lines.append(f"Text before cursor: {caret_text}")
        if ctx_lines:
            sections.append(
                "[Active Context (read-only reference, never copy into output)]\n" + "\n".join(ctx_lines)
            )

    if phonetic_candidates:
        hint_parts: list[str] = []
        for cand in phonetic_candidates:
            span = str(getattr(cand, "span", "") or "").strip()
            term = str(getattr(cand, "term", "") or "").strip()
            hint = str(getattr(cand, "hint", "") or "").strip()
            if not span or not term:
                continue
            if hint:
                hint_parts.append(f'"{span}" -> {term} ({hint})')
            else:
                hint_parts.append(f'"{span}" -> {term}')
        if hint_parts:
            sections.append(
                "Phonetic hints (use ONLY if sentence meaning matches): " + "; ".join(hint_parts[:8])
            )

    clean_topic = str(domain_topic or "").strip()
    clean_dterms = [str(t).strip() for t in (domain_terms or ()) if str(t).strip()][:20]
    if clean_topic or clean_dterms:
        d_lines: list[str] = []
        if clean_topic:
            d_lines.append(f"Topic: {clean_topic}")
        if clean_dterms:
            d_lines.append("Likely domain terms: " + ", ".join(clean_dterms))
        sections.append(
            "[Inferred Domain Context (read-only reference for resolving phonetic mishears only; never inject unrelated terms)]\n"
            + "\n".join(d_lines)
        )

    if vocabulary:
        cleaned_v = [str(v).strip() for v in vocabulary if str(v).strip()]
        if cleaned_v:
            has_hints = any(" (" in v and v.endswith(")") for v in cleaned_v)
            if has_hints:
                sections.append(
                    "Learned glossary (only map a phonetic mishear when BOTH the sound and sentence context match the hint): "
                    + ", ".join(cleaned_v[:40])
                )
            else:
                sections.append("Custom vocabulary: " + ", ".join(cleaned_v[:40]))

    if prior_context and prior_context.strip():
        sections.append(f"Prior chunk (read-only continuity): {prior_context.strip()[-250:]}")

    sections.append(f"Transcript:\n{annotated_text}")
    return "\n\n".join(sections)


def chunk_text_for_full_context(text: str, target_words: int = 280) -> list[str]:
    """Split ultra-long transcripts into bounded windows preserving pause tags cleanly."""
    tokens = (text or "").split()
    if len(tokens) <= target_words + 100:
        joined = " ".join(tokens)
        return [joined] if joined else []
    chunks: list[str] = []
    pos = 0
    while pos < len(tokens):
        end = min(len(tokens), pos + target_words)
        if end < len(tokens):
            split_at = end
            for k in range(end - 1, max(pos + target_words // 2, end - 120), -1):
                if tokens[k].startswith("[pause") or tokens[k].endswith((".", "?", "!")):
                    split_at = k + 1
                    break
            end = split_at
        chunks.append(" ".join(tokens[pos:end]))
        pos = end
    return chunks
