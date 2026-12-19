"""Fast GPU-backed two-stage cleanup ("S1-mini" by "Superwhisper" + Qwen2.5-14B surgical patcher)."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import difflib
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.request
import zipfile

from ptater import __version__, win32_api
from ptater.cleaner import CleanResult, PurposeBuiltCleaner
from ptater.config import get_app_data_dir
from ptater.phonetic import phonetic_similarity, retrieve_phonetic_candidates
from ptater.vram_guard import GpuCleanupTier, detect_gpu_cleanup_tier, has_sufficient_gpu_vram

_LOG = logging.getLogger("ptater")
_LLAMA_PROVISION_LOCK = threading.Lock()
_GGUF_DOWNLOAD_LOCK = threading.Lock()
_ACTIVE_SERVERS_LOCK = threading.Lock()
_ACTIVE_SERVERS: set[_LlamaServerProcess] = set()
_WIN_JOB_HANDLE: int | None = None
_WIN_JOB_INIT = False

S1_MINI_REPO = "superwhisper/s1-mini-GGUF"
S1_MINI_GGUF = "s1-mini-q4_k_m.gguf"
S1_MINI_ATTRIBUTION = '"S1-mini" by "Superwhisper"'

DEFAULT_LOOKBACK_REPO = "bartowski/Qwen2.5-14B-Instruct-GGUF"
DEFAULT_LOOKBACK_GGUF = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"

CLEANUP_SYSTEM_PROMPT = (
    "You are a faithful speech-to-text transcript editor. Turn raw spoken dictation into clean, readable prose.\n"
    "Rules:\n"
    "1. Output ONLY the cleaned transcript. Zero preamble, zero markdown fences, never answer questions inside the transcript, and never output [pause ...] or context header tags. Never use em dashes.\n"
    "2. Keep the speaker's exact meaning, casual voice, profanity (never censor it), and EVERY distinct point or side remark. Restore full punctuation, capitalization, and blank-line paragraph breaks roughly every 80 to 160 words on topic shifts. Never split a noun phrase or put a period before a subordinate clause (that, which, because, and, so) just because a pause tag appears there.\n"
    "3. Strip hesitations (um, uh, er, hmm), filler padding (you know, I mean, filler like), stutters, and delete abandoned false starts completely rather than filling them in. On explicit retractions (never mind, forget I said, scratch that), delete both the retracted remark and the retraction phrase.\n"
    "4. Fix clear phonetic ASR mishears and homophones ONLY when the replacement sounds like the spoken words and fits sentence meaning. Apply Phonetic hints or Learned glossary entries ONLY when sentence context matches.\n"
    "5. When the speaker spells out a word letter by letter to clarify it (e.g. 'Svelte kit S-V-E-L-T-E-K-I-T' or 'L U C I D E'), output the single assembled word and drop the redundant spoken letters. Preserve intentional IDs, SKUs, and acronyms (e.g. BLYX49, XYZ) as uppercase codes. Format spoken numbers, currency, percentages, and 'quote unquote <term>'.\n"
    "\nExamples:\n"
    "Input:\nTranscript:\n"
    "I want to make sure that [pause 2.4s] you know the database updates cleanly [pause 1.8s] and like it shouldn't drop fucking frames\n"
    "Output:\n"
    "I want to make sure that the database updates cleanly, and it shouldn't drop fucking frames.\n"
    "\nInput:\nTranscript:\n"
    "um on the calendar drawer I you know we need a wider bar and maybe swap the footer color. Actually scratch that, forget I said anything about the footer. Anyway the the margin needs a few few more pixels\n"
    "Output:\n"
    "On the calendar drawer, we need a wider bar. Anyway, the margin needs a few more pixels.\n"
    "\nInput:\nPhonetic hints (use ONLY if sentence meaning matches): \"spell kit\" -> SvelteKit (web framework)\n\nTranscript:\n"
    "why we wouldn't be using uh why are we using Go with the spell kit and cube control [pause 0.8s] my order ID is B L Y X 4 9\n"
    "Output:\n"
    "Why are we using Go with SvelteKit and kubectl? My order ID is BLYX49."
)

COPYEDIT_SYSTEM_PROMPT = (
    "You are a focused copy editor polishing an already-punctuated speech-to-text transcript excerpt.\n"
    "Strict rules:\n"
    "1. Output ONLY the polished text. Zero preamble, zero explanation, zero markdown fences. Never summarize, formalize, paraphrase, drop any distinct point or complaint, swap ordinary words for synonyms, or censor/soften profanity outside an explicit retraction. Never use em dashes.\n"
    "2. Delete every remaining hesitation filler such as um, uh, er, or erm, every spoken filler such as you know, I mean, or non-meaningful like, every repeated word stutter, and every abandoned false start while keeping the speaker's final intended phrasing.\n"
    "3. If the speaker explicitly retracts an immediately preceding throwaway remark using phrases like never mind, forget what I said, or scratch that, delete ONLY the retracted remark BEFORE the retraction phrase and the retraction phrase itself; NEVER delete sentences AFTER the retraction phrase.\n"
    "4. Fix clear context-provable misheard words, homophones, and broken mid-phrase periods. Never leave a period inside a noun phrase or right before a subordinate clause such as that, which, or because.\n"
    "5. Separate paragraphs with an actual blank line whenever the speaker shifts to a new distinct topic, feature, or UI area, roughly every 80 to 160 words when topics change."
)

S1_SYSTEM_PROMPT = (
    "You are a text normalizer for speech-to-text transcripts. "
    "The input begins with a control line specifying the styling, structure, and context settings; "
    "clean the transcript to match those settings and output only the cleaned text."
)

PATCH_SYSTEM_PROMPT = (
    "You are a precision speech-to-text context lookback patcher.\n"
    "Given a cleaned transcript, emit ONLY a JSON object listing minimal search-and-replace edits for genuine transcription errors inferred from surrounding context.\n"
    "Strict rules:\n"
    "1. NEVER rewrite sentences, NEVER summarize, NEVER swap normal words with synonyms, NEVER change phrasing style, and NEVER censor or soften profanity.\n"
    "2. Fix ONLY genuine context-provable errors:\n"
    "   - Misheard or phonetic spellings of software, OS, library, or CLI names inferred from context (such as Cashy OS -> CachyOS near Arch Linux, pie side six -> PySide6 near Qt/Python, spacey -> spaCy near NLP, pie test -> pytest, git hub -> GitHub, cube control -> kubectl near Kubernetes, postgress -> Postgres, Quin 3 -> Qwen3, parakit -> Parakeet, faster whisper -> faster-whisper).\n"
    "   - Context-wrong homophones or look-alike slips (such as viscous -> vicious near anger/viciousness, their/there/they're, your/you're, its/it's, to/too, then/than, affect/effect, accept/except, whether/weather, hear/here).\n"
    "   - Spoken quotes ONLY when 'quote unquote' or 'quote-unquote' wraps a concept: replace BOTH 'quote-unquote' (or 'quote unquote') AND the 1 to 2 quoted words immediately after it with '\"<term>\"' (never emit bare '\"', never remove standalone quotation marks unless fixing a quoted literal 'Quote unquote,').\n"
    "   - Spoken decimals, percentages, or currency amounts not yet formatted (such as 2 point 2 percent -> 2.2%, forty five dollars and fifty cents -> $45.50).\n"
    "3. Keep 'find' as an EXACT verbatim substring of the input (1 to 8 words, exact casing and punctuation). Include both 'quote-unquote' and the term inside 'find' when quoting.\n"
    "4. Examples:\n"
    '   Input: "When people say, \\"Quote unquote, they don\'t mean put quotes around it.\\" Meanwhile in Arch, Cashy OS used viscous personality near viciousness for his quote-unquote temporary workaround."\n'
    '   Output: {"edits": [{"find": "\\"Quote unquote, they don\'t mean put quotes around it.\\"", "replace": "quote unquote they don\'t mean put quotes around it."}, {"find": "Cashy OS", "replace": "CachyOS"}, {"find": "viscous personality", "replace": "vicious personality"}, {"find": "quote-unquote temporary workaround", "replace": "\\"temporary workaround\\""}]}\n'
    '   Input: "This shit is fucking annoying because it cuts off every damn time."\n'
    '   Output: {"edits": []}'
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

_NUMBER_WORDS: frozenset[str] = frozenset(
    {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
        "eighty", "ninety", "hundred", "thousand", "million", "point", "percent", "dollars",
        "dollar", "cents", "cent", "and",
    }
)

_FAST_PATH_CUE_RE = re.compile(
    r"\b(?:quote|wait|actually|scratch|never\s+mind|sorry|make\s+that|no)\b",
    re.IGNORECASE,
)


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
    return re.sub(r"(.)\1+", r"\1", head + tail)


_PATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "find": {"type": "string", "minLength": 1},
                    "replace": {"type": "string", "minLength": 1},
                },
                "required": ["find", "replace"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["edits"],
    "additionalProperties": False,
}

DOMAIN_PRIME_SYSTEM_PROMPT = (
    "You are a predictive terminology analyst for spoken dictation transcripts.\n"
    "Given a transcript excerpt (and optional read-only Active Context), identify the specific topic/domain "
    "and predict 8 to 14 high-signal canonical domain terms that speech-to-text frequently mishears in this exact ecosystem: "
    "popular libraries, frameworks, CLI tools, canonical UI/system states and controls that collide with homophones, "
    "and the true canonical spelling of any phonetically misheard proper noun or library spotted in the excerpt.\n"
    "Strict rules:\n"
    "- Output ONLY valid JSON matching the schema.\n"
    "- Keep 'topic' concise (under 120 chars).\n"
    "- NEVER copy ordinary English phrases from the excerpt (such as 'first-class citizen', 'default data', 'recommended way', 'screen edge').\n"
    "- NEVER copy unverified lowercase ASR mishears verbatim (such as 'lucid icon library'); emit their true canonical spelling instead.\n"
    "- Include only concrete canonical domain terms (2 to 48 chars each), zero generic filler words."
)

_DOMAIN_PRIME_FEWSHOT_U = (
    "Transcript:\n"
    "we checked the pod logs in cube control and the helm chart failed during the roll out on our staging cluster"
)
_DOMAIN_PRIME_FEWSHOT_A = json.dumps(
    {
        "topic": "Kubernetes deployment and cluster debugging",
        "terms": [
            "kubectl",
            "Helm",
            "Kubernetes",
            "kubeconfig",
            "ingress",
            "ConfigMap",
            "DaemonSet",
            "StatefulSet",
            "rollout",
            "stdout",
            "stderr",
            "YAML",
        ],
    }
)

_DOMAIN_PRIME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "topic": {"type": "string", "minLength": 1, "maxLength": 120},
        "terms": {
            "type": "array",
            "maxItems": 15,
            "items": {"type": "string", "minLength": 2, "maxLength": 48},
        },
    },
    "required": ["topic", "terms"],
    "additionalProperties": False,
}

GLOSSARY_EXTRACT_SYSTEM_PROMPT = (
    "You extract newly clarified custom terms from spoken dictation so the app remembers their spelling.\n"
    "From the raw transcript and cleaned transcript, extract ONLY genuinely niche proper nouns, custom project/brand names, "
    "or technical libraries that the speaker explicitly spelled out letter by letter OR explicitly named/clarified in this recording.\n"
    "For each term, provide an accurate 3 to 7 word domain hint describing what it actually is.\n"
    "Strict rules:\n"
    "- Output ONLY valid JSON matching the schema.\n"
    "- When the raw transcript contains a letter-by-letter spelling (such as 'L U C I D E' or 'S-V-E-L-T-E-K-I-T' or 'K-E-S-T-R-E-L'), assemble those exact spoken letters in order with canonical capitalization ('Lucide', 'SvelteKit', 'Kestrel') and NEVER revert to an ordinary English look-alike word. Respect explicit casing instructions from the speaker (e.g. 'lowercase I-G-O-T-I-T' -> 'igotit').\n"
    "- Give well-known public libraries, frameworks, and tools accurate technical hints (e.g. 'JavaScript web framework' for SvelteKit, 'icon library' for Lucide, 'Kubernetes CLI tool' for kubectl) and NEVER generically label them 'custom project name'.\n"
    "- If a term sounds like an everyday English phrase (e.g. 'igotit' vs 'I got it'), make the hint explicitly specify its narrow technical context (e.g. 'project graph tool') so normal English speech is never overwritten.\n"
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

_GLOSSARY_LEARN_CUE_RE = re.compile(
    r"(?:\b[A-Z](?:[\s-]+[A-Z]){2,}\b|\b(?:spelled|spelt|spelling|called|named|library|framework|pronounced)\b)",
    re.IGNORECASE,
)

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
_RETRACTION_CUE_RE = re.compile(
    r"\b(?:never\s*mind|forget\s+i\s+said|scratch\s+that|disregard\s+that|ignore\s+that)\b",
    re.IGNORECASE,
)

_PROFANITY_ROOTS: frozenset[str] = frozenset(
    {
        "fuck",
        "fucking",
        "fucked",
        "fucker",
        "shit",
        "shitty",
        "bullshit",
        "bitch",
        "ass",
        "asshole",
        "bastard",
        "cunt",
        "dick",
        "cock",
        "pussy",
        "damn",
        "crap",
        "hell",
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

_LLAMA_KEEP_EXES = {"llama-server.exe", "llama-server"}


@dataclass(frozen=True)
class LookbackResult:
    text: str
    applied_edits: list[tuple[str, str]]
    rejected_edits: list[tuple[str, str, str]]
    elapsed_s: float
    used_llm: bool = True


def get_llm_bin_dir(backend: str = "cuda") -> Path:
    norm = str(backend or "cuda").strip().lower()
    sub = "bin-vulkan" if norm == "vulkan" else "bin"
    d = get_app_data_dir() / "llm" / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_llm_models_dir() -> Path:
    d = get_app_data_dir() / "models" / "llm"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _normalize_digit_and_percent_words(words: list[str]) -> str:
    mapped: list[str] = []
    for w in words:
        low = re.sub(r"[^a-z0-9.%]", "", w.lower())
        if not low:
            continue
        if low == "percent":
            mapped.append("%")
        elif low in _DIGIT_WORD_MAP:
            mapped.append(_DIGIT_WORD_MAP[low])
        else:
            mapped.append(low)
    return "".join(mapped)


def _extract_word_tokens(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9%']+", s.lower())


def _profanity_tokens(s: str) -> list[str]:
    return [w for w in _extract_word_tokens(s) if w in _PROFANITY_ROOTS]


def _is_spoken_quote_edit(find: str, replace: str) -> bool:
    if '"' not in replace:
        return False
    if "quote" not in find.lower():
        return False
    f_core = [t for t in _extract_word_tokens(find) if t not in {"quote", "unquote", "end"}]
    r_core = _extract_word_tokens(replace)
    return bool(f_core) and f_core == r_core


def _is_homophone_pair(a: str, b: str) -> bool:
    ca = re.sub(r"[^a-z0-9]", "", a.lower())
    cb = re.sub(r"[^a-z0-9]", "", b.lower())
    if ca == cb:
        return True
    for grp in _HOMOPHONE_GROUPS:
        if ca in grp and cb in grp:
            return True
    return False


def _is_tech_style_term(replace: str) -> bool:
    return (
        any(c.isupper() for c in replace[1:])
        or any(c.isdigit() or c in "-_" for c in replace)
        or replace in {"kubectl", "pytest", "spaCy"}
    )


def _is_valid_surgical_edit(
    find: str,
    replace: str,
    vocab_compact: set[str] | None = None,
) -> tuple[bool, str]:
    if not find or not replace:
        return False, "empty"
    if find == replace:
        return False, "noop"
    if "\n" in replace:
        return False, "newline_not_allowed"

    f_words = find.split()
    r_words = replace.split()
    if len(f_words) > 10 or len(find) > 120:
        return False, "span_too_long"
    if len(r_words) == 0:
        return False, "empty_replacement"

    # Never censor or remove profanity
    if _profanity_tokens(find) != _profanity_tokens(replace):
        return False, "profanity_changed"

    # Block stripping legitimate existing quotation marks unless fixing literal "Quote unquote..."
    if '"' in find and '"' not in replace:
        if "quote" in find.lower():
            return True, "ok_unquote_restore"
        return False, "blocked_quote_strip"

    # Spoken quote wrapping is always allowed if core words match verbatim
    if _is_spoken_quote_edit(find, replace):
        return True, "ok_quote"

    # Spoken decimals, percentages, and currency formatting
    f_word_norms = [re.sub(r"[^a-z0-9.]", "", w.lower()) for w in f_words]
    if any(w in _NUMBER_WORDS or w.isdigit() for w in f_word_norms) and re.search(r"[\d$%]", replace):
        f_low = find.lower()
        if "$" in find or "dollar" in f_low or "percent" in f_low or "point" in f_low:
            return True, "ok_spoken_number"

    if abs(len(f_words) - len(r_words)) > 2:
        return False, "word_count_delta"

    # Trim matching leading/trailing words to isolate the changed core
    f_toks = [t for t in re.split(r"\s+", find.strip()) if t]
    r_toks = [t for t in re.split(r"\s+", replace.strip()) if t]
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

    if not f_rem or not r_rem:
        return False, "pure_insertion_or_deletion"

    f_norm = _normalize_digit_and_percent_words(f_rem)
    r_norm = _normalize_digit_and_percent_words(r_rem)
    f_alnum = re.sub(r"[^a-z0-9%]", "", f_norm)
    r_alnum = re.sub(r"[^a-z0-9%]", "", r_norm)

    if f_alnum == r_alnum and f_alnum:
        return True, "ok_format_or_case"

    if _is_homophone_pair(f_alnum, r_alnum):
        return True, "ok_homophone"

    # Never fuzz-match unrelated pure numeric changes (e.g. "two" -> "2.2")
    if any(ch.isdigit() for ch in f_alnum + r_alnum) and not re.search(r"[a-z]{2,}", f_alnum + r_alnum):
        return False, "numeric_mismatch"

    ratio = difflib.SequenceMatcher(None, f_alnum, r_alnum).ratio()
    ph_f = _phonetic_skeleton(re.sub(r"[^a-z]", "", f_alnum))
    ph_r = _phonetic_skeleton(re.sub(r"[^a-z]", "", r_alnum))

    if ratio >= 0.68:
        return True, "ok_close_spelling"
    if vocab_compact and r_alnum in vocab_compact and ratio >= 0.48:
        return True, "ok_custom_vocab"
    if ph_f and ph_r and (ph_f == ph_r or difflib.SequenceMatcher(None, ph_f, ph_r).ratio() >= 0.72) and ratio >= 0.50:
        return True, "ok_phonetic"

    # Contextual tech/CLI terms where spoken expansion differs slightly more (e.g. "cube control" -> "kubectl")
    f_alpha = re.sub(r"[^a-z]", "", find.lower())
    r_alpha = re.sub(r"[^a-z]", "", replace.lower())
    is_tech_style = _is_tech_style_term(replace)
    if is_tech_style and f_alpha and r_alpha:
        t_ph_f = _phonetic_skeleton(f_alpha)
        t_ph_r = _phonetic_skeleton(r_alpha)
        if t_ph_f and t_ph_r and difflib.SequenceMatcher(None, t_ph_f, t_ph_r).ratio() >= 0.48:
            return True, "ok_tech_term"

    return False, f"blocked_non_phonetic(ratio={ratio:.2f})"


def validate_and_apply_patches(
    text: str,
    raw_edits: list[dict[str, Any]],
    vocabulary: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Validate surgical LLM patch candidates and apply non-overlapping edits cleanly."""
    if not text or not raw_edits:
        return text, [], []

    vocab_compact = {
        re.sub(r"[^a-z0-9]", "", str(v).lower())
        for v in (vocabulary or [])
        if str(v).strip()
    }

    accepted_spans: list[tuple[int, int, str, str]] = []
    rejected: list[tuple[str, str, str]] = []

    for item in raw_edits[:12]:
        if not isinstance(item, dict):
            continue
        find = str(item.get("find") or "")
        replace = str(item.get("replace") or "")
        ok, reason = _is_valid_surgical_edit(find, replace, vocab_compact=vocab_compact)
        if not ok:
            rejected.append((find, replace, reason))
            continue

        matches = [m for m in re.finditer(re.escape(find), text)]
        if not matches:
            rejected.append((find, replace, "match_count=0"))
            continue

        if len(find.split()) == 1 and len(matches) > 1:
            r_alnum = re.sub(r"[^a-z0-9%]", "", replace.lower())
            if r_alnum not in vocab_compact and not _is_tech_style_term(replace):
                rejected.append((find, replace, "ambiguous_multi_match"))
                continue

        matched_any = False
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
            accepted_spans.append((start, end, find, replace))
            matched_any = True

        if not matched_any and not any(r[0] == find for r in rejected):
            rejected.append((find, replace, "match_count=0"))

    if not accepted_spans:
        return text, [], rejected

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
        patched_out = re.sub(r"[ \t]{2,}", " ", patched_out)
        patched_out = re.sub(r"\n[ \t]+", "\n", patched_out)
        patched_out = re.sub(r"[ \t]+\n", "\n", patched_out)
        patched_out = re.sub(r"[ \t]+([.,;:?!])", r"\1", patched_out)
        patched_out = patched_out.strip(" \t")
    return patched_out, applied, rejected


def _vocab_base_term(entry: str) -> str:
    text = str(entry or "").strip()
    if " (" in text and text.endswith(")"):
        return text.split(" (", 1)[0].strip()
    return text


def _collect_domain_compact(domain_terms: list[str] | tuple[str, ...] | None) -> set[str]:
    compact: set[str] = set()
    for term in domain_terms or ():
        for tok in re.findall(r"[A-Za-z0-9]+", str(term).lower()):
            if len(tok) >= 2:
                compact.add(tok)
        joined = re.sub(r"[^a-z0-9]", "", str(term).lower())
        if len(joined) >= 2:
            compact.add(joined)
    return compact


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
        f_alpha_toks = [re.sub(r"[^a-z]", "", t.lower()) for t in f_words]
        f_alpha_toks = [t for t in f_alpha_toks if t]
        if f_alpha_toks and all(t in _FILLER_TOKENS for t in f_alpha_toks):
            return True, "ok_filler_delete"
        if _RETRACTION_CUE_RE.search(find):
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

    f_compact = re.sub(r"[^a-z0-9]", "", find.lower())
    r_compact = re.sub(r"[^a-z0-9]", "", replace.lower())
    if f_compact and f_compact == r_compact:
        return True, "ok_seam_or_format"

    # Trim matching leading/trailing words to isolate the changed core
    f_toks = [t for t in re.split(r"\s+", find.strip()) if t]
    r_toks = [t for t in re.split(r"\s+", replace.strip()) if t]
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

    # Seam duplicate removal (e.g. "the the" -> "the", "we need to we need to" -> "we need to")
    f_rem_norm = [re.sub(r"[^a-z0-9']", "", t.lower()) for t in f_toks if re.sub(r"[^a-z0-9']", "", t.lower())]
    r_rem_norm = [re.sub(r"[^a-z0-9']", "", t.lower()) for t in r_toks if re.sub(r"[^a-z0-9']", "", t.lower())]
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
        f_rem_alpha = tuple(
            re.sub(r"[^a-z]", "", t.lower()) for t in f_rem if re.sub(r"[^a-z]", "", t.lower())
        )
        if f_rem_alpha and not r_rem and all(t in _FILLER_TOKENS for t in f_rem_alpha):
            return True, "ok_filler_delete"
        if f_rem_alpha and not r_rem and f_rem_alpha in _DISCOURSE_FILLER_SEQUENCES and len(f_toks) >= 3:
            return True, "ok_filler_delete"
        if f_rem and not r_rem and _RETRACTION_CUE_RE.search(find):
            return True, "ok_retraction_delete"
        return False, "pure_insertion_or_deletion"

    # Strip pure leading/trailing hesitation fillers before comparing changed cores (e.g. "Um, article" -> "Article")
    f_core = [t for t in f_rem if re.sub(r"[^a-z]", "", t.lower()) not in _FILLER_TOKENS]
    if f_core and len(f_core) < len(f_rem):
        fc_join = re.sub(r"[^a-z0-9]", "", "".join(f_core).lower())
        rr_join = re.sub(r"[^a-z0-9]", "", "".join(r_rem).lower())
        if fc_join and fc_join == rr_join:
            return True, "ok_filler_delete"

    f_join = _normalize_digit_and_percent_words(f_rem)
    r_join = _normalize_digit_and_percent_words(r_rem)
    f_alnum = re.sub(r"[^a-z0-9%]", "", f_join)
    r_alnum = re.sub(r"[^a-z0-9%]", "", r_join)
    if f_alnum and f_alnum == r_alnum:
        return True, "ok_seam_or_format"

    if _is_homophone_pair(f_alnum, r_alnum):
        return True, "ok_homophone"

    ratio = difflib.SequenceMatcher(None, f_alnum, r_alnum).ratio() if (f_alnum and r_alnum) else 0.0
    if ratio >= 0.62:
        return True, "ok_close_spelling"

    ph_f = _phonetic_skeleton(re.sub(r"[^a-z]", "", f_alnum))
    ph_r = _phonetic_skeleton(re.sub(r"[^a-z]", "", r_alnum))
    if ph_f and ph_r and (ph_f == ph_r or difflib.SequenceMatcher(None, ph_f, ph_r).ratio() >= 0.72) and ratio >= 0.45:
        return True, "ok_phonetic"

    # In-document proper/tech term clarification (e.g. later spelled out "K-E-S-T-R-E-L, Kestrel")
    # or context-proven lowercase phonetic fix (e.g. "action lines" -> "action icons" near "icons").
    f_tok_set = {re.sub(r"[^a-z0-9]", "", t.lower()) for t in f_rem}
    novel_r = [t for t in r_rem if re.sub(r"[^a-z0-9]", "", t.lower()) not in f_tok_set]
    outside_text = full_text.replace(find, " ")
    if novel_r:
        all_supported = True
        for raw_rt in novel_r:
            rt_clean = raw_rt.strip(".,;:!?\"'()")
            rt_alnum = re.sub(r"[^a-z0-9]", "", rt_clean.lower())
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
        has_content_novel = any(
            re.sub(r"[^a-z0-9]", "", t.lower()) not in _GLUE_WORDS for t in novel_r
        )
        if all_supported and has_content_novel:
            return True, "ok_in_doc_term"

    return False, f"blocked_non_phonetic_rewrite(ratio={ratio:.2f})"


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
        re.sub(r"[^a-z0-9]", "", _vocab_base_term(str(v)).lower())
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

    if not accepted_spans:
        return text, [], rejected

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
        patched_out = re.sub(r"[ \t]{2,}", " ", patched_out)
        patched_out = re.sub(r"\n[ \t]+", "\n", patched_out)
        patched_out = re.sub(r"[ \t]+\n", "\n", patched_out)
        patched_out = re.sub(r"[ \t]+([.,;:?!])", r"\1", patched_out)
        patched_out = patched_out.strip(" \t")
    return patched_out, applied, rejected


def _stream_download(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": f"P-Tater/{__version__}"})
    hasher = hashlib.sha256() if expected_sha256 else None
    with urllib.request.urlopen(req, timeout=120.0) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            if hasher is not None:
                hasher.update(chunk)
    if hasher is not None and expected_sha256:
        actual = hasher.hexdigest().lower()
        if actual != expected_sha256.lower():
            raise RuntimeError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")


def ensure_local_llama_server(
    *,
    backend: str = "cuda",
    on_status: Callable[[str], None] | None = None,
) -> Path | None:
    """Provision official prebuilt llama-server CUDA or Vulkan binaries on demand into %APPDATA%\\P-Tater\\llm."""
    norm_backend = str(backend or "cuda").strip().lower()
    if norm_backend not in ("cuda", "vulkan"):
        norm_backend = "cuda"
    bin_dir = get_llm_bin_dir(norm_backend)
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    exe_path = bin_dir / exe_name
    if exe_path.is_file():
        return exe_path

    if sys.platform != "win32":
        sys_exe = shutil.which("llama-server")
        return Path(sys_exe) if sys_exe else None

    with _LLAMA_PROVISION_LOCK:
        if exe_path.is_file():
            return exe_path
        try:
            if on_status:
                be_label = "Vulkan" if norm_backend == "vulkan" else "CUDA"
                on_status(f"Downloading {be_label} cleanup runtime...")
            req = urllib.request.Request(
                "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
                headers={"User-Agent": f"P-Tater/{__version__}"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                releases = json.loads(resp.read().decode("utf-8"))

            main_asset: tuple[str, str | None] | None = None
            cudart_asset: tuple[str, str | None] | None = None
            for rel in releases:
                assets = rel.get("assets") or []
                cand_main: tuple[str, str | None] | None = None
                cand_cudart: tuple[str, str | None] | None = None
                for a in assets:
                    name = str(a.get("name") or "").lower()
                    url = a.get("browser_download_url")
                    digest_raw = str(a.get("digest") or "")
                    sha = digest_raw.split(":", 1)[1].strip().lower() if digest_raw.startswith("sha256:") else None
                    if not url:
                        continue
                    if norm_backend == "vulkan":
                        if name.startswith("llama-") and "-bin-win-vulkan-x64.zip" in name:
                            cand_main = (str(url), sha)
                    else:
                        if name.startswith("llama-") and "-bin-win-cuda-12." in name and name.endswith("-x64.zip"):
                            if cand_main is None or "cuda-12.4-" in name:
                                cand_main = (str(url), sha)
                        elif name.startswith("cudart-llama-bin-win-cuda-12.") and name.endswith("-x64.zip"):
                            if cand_cudart is None or "cuda-12.4-" in name:
                                cand_cudart = (str(url), sha)
                if cand_main is not None:
                    main_asset = cand_main
                    cudart_asset = cand_cudart
                    break

            if main_asset is None:
                return None

            for url, expected_sha in [item for item in (main_asset, cudart_asset) if item is not None]:
                with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
                    tmp_zip = Path(tmp.name)
                try:
                    _stream_download(url, tmp_zip, expected_sha256=expected_sha)
                    with zipfile.ZipFile(tmp_zip, "r") as zf:
                        for member in zf.infolist():
                            if member.is_dir():
                                continue
                            bname = Path(member.filename).name
                            low = bname.lower()
                            if low.endswith(".dll") or low in _LLAMA_KEEP_EXES:
                                tmp_out = bin_dir / f".tmp_{bname}"
                                dst_out = bin_dir / bname
                                with zf.open(member, "r") as src, tmp_out.open("wb") as dst:
                                    while True:
                                        chunk = src.read(1 << 20)
                                        if not chunk:
                                            break
                                        dst.write(chunk)
                                os.replace(tmp_out, dst_out)
                finally:
                    tmp_zip.unlink(missing_ok=True)

            return exe_path if exe_path.is_file() else None
        except Exception as exc:
            _LOG.warning("Failed to provision llama-server (%s): %s", norm_backend, exc)
            return None


def ensure_local_gguf_model(
    repo_id: str = DEFAULT_LOOKBACK_REPO,
    filename: str = DEFAULT_LOOKBACK_GGUF,
    *,
    on_status: Callable[[str], None] | None = None,
) -> Path | None:
    """Download quantized GGUF model into non-symlinked %APPDATA%\\P-Tater\\models\\llm."""
    models_dir = get_llm_models_dir()
    target = models_dir / filename
    if target.is_file() and not target.is_symlink() and target.stat().st_size > 100_000_000:
        return target

    with _GGUF_DOWNLOAD_LOCK:
        if target.is_file() and not target.is_symlink() and target.stat().st_size > 100_000_000:
            return target
        try:
            if on_status:
                on_status(f"Downloading {filename}...")
            import huggingface_hub

            downloaded = huggingface_hub.hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(models_dir),
            )
            dl_path = Path(downloaded)
            if dl_path.is_symlink():
                resolved = dl_path.resolve()
                tmp_dst = models_dir / f".tmp_{filename}"
                with resolved.open("rb") as fin, tmp_dst.open("wb") as fout:
                    while True:
                        buf = fin.read(1 << 20)
                        if not buf:
                            break
                        fout.write(buf)
                dl_path.unlink(missing_ok=True)
                os.replace(tmp_dst, target)
            return target if target.is_file() else None
        except Exception as exc:
            _LOG.warning("Failed to download GGUF model %s/%s: %s", repo_id, filename, exc)
            return None


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def chunk_text_for_s1(text: str, target_words: int = 55) -> list[str]:
    """Split text cleanly at sentence boundaries around target_words for stable normalization."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_words = 0
    for sent in sentences:
        sw = len(sent.split())
        if sw > target_words + 15:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_words = [], 0
            words = sent.split()
            for i in range(0, len(words), target_words):
                chunks.append(" ".join(words[i : i + target_words]))
            continue
        if cur and (cur_words + sw > target_words):
            chunks.append(" ".join(cur))
            cur = [sent]
            cur_words = sw
        else:
            cur.append(sent)
            cur_words += sw
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _get_win_job_handle() -> int | None:
    global _WIN_JOB_HANDLE, _WIN_JOB_INIT
    if os.name != "nt":
        return None
    if not _WIN_JOB_INIT:
        _WIN_JOB_INIT = True
        _WIN_JOB_HANDLE = win32_api.create_kill_on_close_job()
    return _WIN_JOB_HANDLE


def _cleanup_all_llama_servers() -> None:
    with _ACTIVE_SERVERS_LOCK:
        servers = list(_ACTIVE_SERVERS)
    for srv in servers:
        try:
            srv.unload()
        except Exception:
            pass


atexit.register(_cleanup_all_llama_servers)


class _LlamaServerProcess:
    """Shared lifecycle manager with cancellation generation guard for llama-server processes."""

    def __init__(
        self,
        repo_id: str,
        filename: str,
        *,
        ctx_size: int = 4096,
        backend: str = "cuda",
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.ctx_size = int(ctx_size)
        self.backend = str(backend or "cuda").strip().lower()
        self._load_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._gen = 0
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.last_error: str | None = None
        self.last_used_ts = 0.0

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self.proc is not None and self.proc.poll() is None and self.port is not None

    def current_port(self) -> int | None:
        with self._state_lock:
            return self.port

    def touch(self) -> None:
        self.last_used_ts = time.monotonic()

    def _build_launch_cmd(
        self,
        exe: Path,
        gguf: Path,
        port: int,
        *,
        use_fast_flags: bool = True,
    ) -> list[str]:
        cmd = [
            str(exe),
            "-m",
            str(gguf),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "99",
            "-c",
            str(self.ctx_size),
            "-fa",
            "on",
        ]
        if use_fast_flags:
            cmd.extend(
                [
                    "-ctk",
                    "q8_0",
                    "-ctv",
                    "q8_0",
                    "--spec-type",
                    "ngram-simple",
                ]
            )
        cmd.append("--log-disable")
        return cmd

    def load(self, on_status: Callable[[str], None] | None = None) -> bool:
        with self._load_lock:
            with self._state_lock:
                if self.proc is not None and self.proc.poll() is None and self.port is not None:
                    return True
                my_gen = self._gen

            self.last_error = None
            exe = ensure_local_llama_server(backend=self.backend, on_status=on_status)
            if exe is None:
                self.last_error = "llama-server binary unavailable"
                return False
            gguf = ensure_local_gguf_model(self.repo_id, self.filename, on_status=on_status)
            if gguf is None:
                self.last_error = f"{self.filename} download failed"
                return False

            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            for launch_try in range(3):
                with self._state_lock:
                    if my_gen != self._gen:
                        self.last_error = "cancelled"
                        return False

                port = _pick_free_local_port()
                cmd = self._build_launch_cmd(
                    exe,
                    gguf,
                    port,
                    use_fast_flags=(launch_try == 0),
                )
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=flags,
                    )
                except OSError as exc:
                    self.last_error = str(exc)
                    return False

                win32_api.assign_pid_to_job(_get_win_job_handle(), proc.pid)

                deadline = time.monotonic() + 30.0
                ready = False
                exited_early = False
                while time.monotonic() < deadline:
                    with self._state_lock:
                        if my_gen != self._gen:
                            self._terminate_proc(proc)
                            self.last_error = "cancelled"
                            return False
                    if proc.poll() is not None:
                        self.last_error = f"llama-server exited ({proc.returncode})"
                        exited_early = True
                        break
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                            if resp.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.12)

                if ready:
                    with self._state_lock:
                        if my_gen != self._gen:
                            self._terminate_proc(proc)
                            self.last_error = "cancelled"
                            return False
                        self.proc = proc
                        self.port = port
                        self.last_used_ts = time.monotonic()
                    with _ACTIVE_SERVERS_LOCK:
                        _ACTIVE_SERVERS.add(self)
                    return True

                self._terminate_proc(proc)
                if exited_early and launch_try < 2:
                    time.sleep(0.05)
                    continue
                if not exited_early:
                    self.last_error = "llama-server startup timeout"
                return False
            return False

    def unload(self) -> None:
        with self._state_lock:
            self._gen += 1
            proc = self.proc
            self.proc = None
            self.port = None
        with _ACTIVE_SERVERS_LOCK:
            _ACTIVE_SERVERS.discard(self)
        if proc is not None:
            self._terminate_proc(proc)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class _LlamaBackedEngine:
    """Base lifecycle wrapper for llama-server backed models."""

    def __init__(
        self,
        repo_id: str,
        filename: str,
        *,
        ctx_size: int = 4096,
        backend: str = "cuda",
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.backend = str(backend or "cuda").strip().lower()
        self._server = _LlamaServerProcess(
            repo_id,
            filename,
            ctx_size=ctx_size,
            backend=self.backend,
        )

    @property
    def _port(self) -> int | None:
        return self._server.current_port()

    @property
    def is_loaded(self) -> bool:
        return self._server.is_loaded

    @property
    def last_error(self) -> str | None:
        return self._server.last_error

    @property
    def last_used_ts(self) -> float:
        return self._server.last_used_ts

    def load(self, on_status: Callable[[str], None] | None = None) -> bool:
        return self._server.load(on_status=on_status)

    def unload(self) -> None:
        self._server.unload()


class S1MiniNormalizer(_LlamaBackedEngine):
    """GPU Stage 2a transcript normalizer backed by "S1-mini" by "Superwhisper"."""

    ATTRIBUTION = S1_MINI_ATTRIBUTION

    def __init__(
        self,
        repo_id: str = S1_MINI_REPO,
        filename: str = S1_MINI_GGUF,
    ) -> None:
        super().__init__(repo_id, filename, ctx_size=2048)

    def normalize(
        self,
        text: str,
        *,
        fallback_fn: Callable[[str], str] | None = None,
        styling: str = "semi-formal",
        timeout_s: float = 12.0,
    ) -> tuple[str, list[str]]:
        """Clean transcript chunks using "S1-mini" by "Superwhisper" with anti-bloat fallback."""
        chunks = chunk_text_for_s1(text, target_words=55)
        if not chunks:
            return text.strip(), []
        if not self.is_loaded and not self.load():
            raise RuntimeError(self.last_error or "S1-mini unavailable")

        port = self._server.current_port()
        if not port:
            raise RuntimeError(self.last_error or "S1-mini port unavailable")

        notes: list[str] = []
        out_chunks: list[str] = []
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        try:
            for ch in chunks:
                user_msg = f"[Styling: {styling}] [Structure: prose] [Context: general]\n{ch}"
                prompt = (
                    f"<|im_start|>system\n{S1_SYSTEM_PROMPT}<|im_end|>\n"
                    f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                in_words = max(1, len(ch.split()))
                payload = json.dumps(
                    {
                        "prompt": prompt,
                        "temperature": 0.0,
                        "n_predict": max(48, int(in_words * 1.4) + 12),
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                        "cache_prompt": True,
                    }
                ).encode("utf-8")
                try:
                    conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    raw_body = resp.read()
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    data = json.loads(raw_body.decode("utf-8"))
                    out = str(data.get("content", "")).strip()
                    out_words = len(out.split())
                    if not out or out_words > int(in_words * 1.25) + 3 or out_words < int(in_words * 0.45):
                        notes.append("s1_guardrail_fallback")
                        out_chunks.append(fallback_fn(ch) if fallback_fn else ch)
                    else:
                        out_chunks.append(out)
                    self._server.touch()
                except Exception as exc:
                    _LOG.warning("S1-mini inference fallback on chunk: %s", exc)
                    notes.append("s1_error_fallback")
                    out_chunks.append(fallback_fn(ch) if fallback_fn else ch)
                    conn.close()
        finally:
            conn.close()

        return " ".join(part for part in out_chunks if part).strip(), notes


class ContextLookbackEngine(_LlamaBackedEngine):
    """Warm local GPU patch-only lookback engine backed by llama-server and Qwen2.5-14B."""

    def __init__(
        self,
        repo_id: str = DEFAULT_LOOKBACK_REPO,
        filename: str = DEFAULT_LOOKBACK_GGUF,
    ) -> None:
        super().__init__(repo_id, filename, ctx_size=2048)

    def _refine_single(
        self,
        text: str,
        *,
        port: int,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 6.0,
    ) -> tuple[str, list[tuple[str, str]], list[tuple[str, str, str]], bool]:
        vocab_line = ""
        if vocabulary:
            cleaned_v = [str(v).strip() for v in vocabulary if str(v).strip()]
            if cleaned_v:
                vocab_line = f"Custom vocabulary: {', '.join(cleaned_v[:40])}\n"

        ctx_line = f"Prior context (read-only reference): {prior_context[-280:]}\n" if prior_context else ""
        user_msg = f"{vocab_line}{ctx_line}Transcript:\n{text}"

        payload = {
            "messages": [
                {"role": "system", "content": PATCH_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 280,
            "cache_prompt": True,
            "response_format": {"type": "json_object", "schema": _PATCH_SCHEMA},
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self._server.touch()
            content = str(data["choices"][0]["message"]["content"])
            parsed = json.loads(content)
            raw_edits = parsed.get("edits") if isinstance(parsed, dict) else []
            if not isinstance(raw_edits, list):
                raw_edits = []
            patched, applied, rejected = validate_and_apply_patches(text, raw_edits, vocabulary=vocabulary)
            return patched, applied, rejected, True
        except Exception as exc:
            _LOG.warning("Context lookback inference failed: %s", exc)
            return text, [], [], False

    def refine(
        self,
        text: str,
        *,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 6.0,
    ) -> LookbackResult:
        t0 = time.monotonic()
        if not text or not text.strip():
            return LookbackResult(text=text, applied_edits=[], rejected_edits=[], elapsed_s=0.0, used_llm=False)

        if not self.is_loaded and not self.load():
            return LookbackResult(
                text=text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )

        port = self._server.current_port()
        if not port:
            return LookbackResult(
                text=text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )

        words = text.split()
        if len(words) <= 650:
            patched, applied, rejected, used = self._refine_single(
                text,
                port=port,
                prior_context=prior_context,
                vocabulary=vocabulary,
                timeout_s=timeout_s,
            )
            return LookbackResult(
                text=patched,
                applied_edits=applied,
                rejected_edits=rejected,
                elapsed_s=time.monotonic() - t0,
                used_llm=used,
            )

        chunks = chunk_text_for_s1(text, target_words=500)
        out_chunks: list[str] = []
        all_applied: list[tuple[str, str]] = []
        all_rejected: list[tuple[str, str, str]] = []
        any_used = False
        rolling_ctx = prior_context
        for ch in chunks:
            patched_ch, app_ch, rej_ch, used_ch = self._refine_single(
                ch,
                port=port,
                prior_context=rolling_ctx,
                vocabulary=vocabulary,
                timeout_s=timeout_s,
            )
            out_chunks.append(patched_ch)
            all_applied.extend(app_ch)
            all_rejected.extend(rej_ch)
            any_used = any_used or used_ch
            rolling_ctx = patched_ch[-280:]
        return LookbackResult(
            text=" ".join(out_chunks),
            applied_edits=all_applied,
            rejected_edits=all_rejected,
            elapsed_s=time.monotonic() - t0,
            used_llm=any_used,
        )


_ABBREV_LOW: frozenset[str] = frozenset(
    {"etc.", "e.g.", "i.e.", "vs.", "mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "st.", "prof."}
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_LEAKED_PAUSE_RE = re.compile(r"\s*\[pause(?:\s+[\d.]+s)?\]\s*", re.IGNORECASE)
_META_PREAMBLE_RE = re.compile(
    r"^(?:(?:sure|okay|certainly)[,!]?\s+)?(?:here(?:'s| is)\s+(?:the\s+)?cleaned\b|cleaned\s+transcript\s*:|transcript\s*:|as an ai\b|i cannot\b|i can't fulfill\b)",
    re.IGNORECASE,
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
    "i'm": ("i", "am"),
    "i've": ("i", "have"),
    "i'll": ("i", "will"),
    "i'd": ("i", "would"),
    "it's": ("it", "is"),
    "that's": ("that", "is"),
    "what's": ("what", "is"),
    "there's": ("there", "is"),
    "here's": ("here", "is"),
    "who's": ("who", "is"),
    "where's": ("where", "is"),
    "he's": ("he", "is"),
    "she's": ("she", "is"),
    "don't": ("do", "not"),
    "doesn't": ("does", "not"),
    "didn't": ("did", "not"),
    "won't": ("will", "not"),
    "can't": ("can", "not"),
    "couldn't": ("could", "not"),
    "wouldn't": ("would", "not"),
    "shouldn't": ("should", "not"),
    "isn't": ("is", "not"),
    "aren't": ("are", "not"),
    "wasn't": ("was", "not"),
    "weren't": ("were", "not"),
    "haven't": ("have", "not"),
    "hasn't": ("has", "not"),
    "hadn't": ("had", "not"),
    "you're": ("you", "are"),
    "you've": ("you", "have"),
    "you'll": ("you", "will"),
    "you'd": ("you", "would"),
    "we're": ("we", "are"),
    "we've": ("we", "have"),
    "we'll": ("we", "will"),
    "we'd": ("we", "would"),
    "they're": ("they", "are"),
    "they've": ("they", "have"),
    "they'll": ("they", "will"),
    "let's": ("let", "us"),
    "'cause": ("because",),
    "cause": ("because",),
    "gonna": ("going", "to"),
    "wanna": ("want", "to"),
    "gotta": ("got", "to"),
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
_WORD_NUM_VALUES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def _strip_edge_punct(token: str) -> tuple[str, str]:
    """Strip noisy acoustic edge punctuation while preserving ?, !, decimals, currency, hyphens, contractions, and abbrevs."""
    t = token.strip()
    if not t:
        return "", ""
    # Strip leading sentence/clause punctuation only; keep quotes, parens, and contractions intact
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
    pause_cue_s: float = 0.55,
) -> str:
    """Neutralize noisy acoustic sentence breaks and inject inline [pause Xs] timing cues."""
    items: list[tuple[str, float | None]] = []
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
            items.append((tok, gap))
            prev_end = max(prev_end or 0.0, end_s)
    else:
        for tok in (raw_text or "").split():
            items.append((tok, None))

    if not items:
        return ""

    # First pass: collect words that appear capitalized mid-sentence so real proper nouns stay capitalized.
    mid_sentence_caps: set[str] = set()
    prev_ended = True
    stripped_items: list[tuple[str, str, float | None, bool]] = []
    for idx, (tok, gap) in enumerate(items):
        core, trailing = _strip_edge_punct(tok)
        had_sent_end = ("." in trailing) or core.endswith(("?", "!"))
        if idx > 0 and not prev_ended and core and core[0].isupper():
            mid_sentence_caps.add(core.lower())
        stripped_items.append((core, trailing, gap, prev_ended))
        prev_ended = had_sent_end

    # Second pass: emit neutralized tokens with inline [pause Xs] markers.
    out: list[str] = []
    for idx, (core, _trailing, gap, after_sent_end) in enumerate(stripped_items):
        if not core:
            continue
        if gap is not None and out and gap >= pause_cue_s:
            out.append(f"[pause {gap:.1f}s]")
        token_out = core
        if idx > 0 and after_sent_end and core[0].isupper():
            if not _is_preserved_cap_token(core, mid_sentence_caps):
                token_out = core[0].lower() + core[1:]
        out.append(token_out)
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


def chunk_text_for_full_context(text: str, target_words: int = 650) -> list[str]:
    """Split ultra-long transcripts into ~650-word windows preserving pause tags cleanly."""
    tokens = (text or "").split()
    if len(tokens) <= target_words + 100:
        joined = " ".join(tokens)
        return [joined] if joined else []
    chunks: list[str] = []
    pos = 0
    while pos < len(tokens):
        end = min(len(tokens), pos + target_words)
        if end < len(tokens):
            # Prefer splitting right at a [pause ...] tag within the last 120 words of the window.
            split_at = end
            for k in range(end - 1, max(pos + target_words // 2, end - 120), -1):
                if tokens[k].startswith("[pause") or tokens[k].endswith((".", "?", "!")):
                    split_at = k + 1
                    break
            end = split_at
        chunks.append(" ".join(tokens[pos:end]))
        pos = end
    return chunks


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    text: str
    notes: list[str]
    drift_ratio: float


def _normalize_for_alignment(text: str) -> list[str]:
    """Expand contractions and fold simple number words into comparable normalized tokens."""
    stripped = _LEAKED_PAUSE_RE.sub(" ", text or "")
    raw_toks = re.findall(r"[$@]?\w+(?:['.-]\w+)*%?", stripped.lower().replace("’", "'"))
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
        # Collapse compound spoken tens+ones like "twenty five" -> "25"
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
        # Strip leading currency/mention markers and trailing percent for word comparison
        clean_tok = re.sub(r"[^a-z0-9.]", "", tok).strip(".")
        if clean_tok:
            out.append(clean_tok)
        i += 1
    return out


def _collect_context_terms(
    context: Any | None,
    vocabulary: list[str] | tuple[str, ...] | None,
    domain_terms: list[str] | tuple[str, ...] | None = None,
) -> set[str]:
    terms: set[str] = set()
    if vocabulary:
        for v in vocabulary:
            base = _vocab_base_term(str(v))
            al = re.sub(r"[^a-z0-9]", "", base.lower())
            if al:
                terms.add(al)
            for tok in re.findall(r"[A-Za-z0-9]+", base.lower()):
                if len(tok) >= 2:
                    terms.add(tok)
    if domain_terms:
        terms.update(_collect_domain_compact(domain_terms))
    if context is not None:
        for field_name in ("app_name", "window_title", "control_name", "text_before_caret"):
            val = str(getattr(context, field_name, "") or "")
            for tok in re.findall(r"[A-Za-z0-9]+", val.lower()):
                if len(tok) >= 2:
                    terms.add(tok)
    return terms


def _token_looks_similar(raw_tok: str, clean_tok: str) -> bool:
    if raw_tok == clean_tok:
        return True
    ra = re.sub(r"[^a-z0-9]", "", raw_tok.lower())
    ca = re.sub(r"[^a-z0-9]", "", clean_tok.lower())
    if ra == ca and ra:
        return True
    if _is_homophone_pair(ra, ca):
        return True
    if not ra or not ca:
        return False
    # Strip decimal trailing .00 for currency equality ("$0.00" vs "0")
    if re.fullmatch(r"\d+(?:\.0+)?", ra) and re.fullmatch(r"\d+(?:\.0+)?", ca):
        return float(ra) == float(ca)
    if difflib.SequenceMatcher(None, ra, ca).ratio() >= 0.48:
        return True
    ph_r = _phonetic_skeleton(re.sub(r"[^a-z]", "", ra))
    ph_c = _phonetic_skeleton(re.sub(r"[^a-z]", "", ca))
    if ph_r and ph_c and (ph_r == ph_c or difflib.SequenceMatcher(None, ph_r, ph_c).ratio() >= 0.65):
        return True
    if _is_tech_style_term(clean_tok) and ph_r and ph_c:
        if difflib.SequenceMatcher(None, ph_r, ph_c).ratio() >= 0.48:
            return True
    return False


_CLAUSE_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "you", "know", "like", "mean", "just", "kind", "sort", "actually", "basically",
        "literally", "well", "yeah", "okay", "ok", "really", "maybe", "probably",
        "uh", "um", "er", "erm", "hmm", "so", "right",
        "yada", "guess", "better", "thing", "stuff", "something", "whatever",
        "anyway", "regardless", "generally", "speaking", "honestly", "obviously", "necessarily",
    }
)
_INLINE_RETRACT_RE = re.compile(
    r"\b(?:sorry\s+not|actually\s+wait|wait\s+no|rather|i\s+mean(?:\s+not)?|no\s+wait|better\s+way\s+to\s+say|or\s+rather|actually|well|forget\s+what|scratch\s+that|never\s*mind|disregard)\b",
    re.IGNORECASE,
)


def _extract_raw_case_tokens_with_sent_flag(text: str) -> list[tuple[str, bool]]:
    """Extract surface-case word tokens with a flag indicating sentence-initial position."""
    stripped = _LEAKED_PAUSE_RE.sub(" ", text or "")
    out: list[tuple[str, bool]] = []
    at_sent_start = True
    pos = 0
    for m in re.finditer(r"[$@]?\w+(?:['.-]\w+)*%?", stripped.replace("’", "'")):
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
    if len(clean) < 2:
        return False
    # Ignore pure digits/currency/percentages.
    if not re.search(r"[A-Za-z]", clean):
        return False
    # All-caps acronym (e.g. SDK, SQL, API).
    alpha = re.sub(r"[^A-Za-z]", "", clean)
    if len(alpha) >= 2 and alpha.isupper():
        return True
    # Tech-style identifier (Node.js, PySide6, TypeScript, iOS).
    if _is_tech_style_term(clean):
        return True
    # Mid-sentence capitalized proper noun (exclude standalone "I").
    if not at_sent_start and clean[0].isupper() and clean != "I" and not clean.startswith("I'"):
        return True
    return False


def _extract_session_proper_terms(text: str) -> list[str]:
    """Extract distinctive proper/tech terms from a cleaned block for downstream phonetic retrieval."""
    found: list[str] = []
    seen: set[str] = set()
    for surface, at_start in _extract_raw_case_tokens_with_sent_flag(text):
        if len(surface) < 3 or surface.lower() in _GLUE_WORDS or surface.lower() in _CLAUSE_FILLER_WORDS:
            continue
        if _is_tech_style_term(surface) or (not at_start and surface[0].isupper() and surface.isalpha()):
            key = surface.lower()
            if key not in seen:
                seen.add(key)
                found.append(surface)
    return found


def verify_cleaned_transcript(
    raw_text: str,
    cleaned_text: str,
    *,
    context: Any | None = None,
    vocabulary: list[str] | tuple[str, ...] | None = None,
    domain_terms: list[str] | tuple[str, ...] | None = None,
    phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
) -> VerificationResult:
    """Audit full-context LLM output against raw ASR words to block drift, censoring, and chatter."""
    raw_clean = (raw_text or "").strip()
    out = _THINK_BLOCK_RE.sub("", cleaned_text or "").strip()
    if out.startswith("```") and out.endswith("```"):
        lines = out.splitlines()
        if len(lines) >= 3:
            out = "\n".join(lines[1:-1]).strip()
    out = _LEAKED_PAUSE_RE.sub(" ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([,.;:?!])", r"\1", out)
    out = "\n".join(line.strip() for line in out.splitlines()).strip()

    if not out:
        return VerificationResult(ok=False, text=raw_clean, notes=["empty_output"], drift_ratio=1.0)

    if "[active context" in out.lower() or "read-only reference" in out.lower():
        return VerificationResult(ok=False, text=raw_clean, notes=["context_leak"], drift_ratio=1.0)

    raw_low = raw_clean.lower()
    out_low = out.lower()
    if (
        ("important: keep every original word" in out_low and "important: keep every original word" not in raw_low)
        or ("important: restore full natural" in out_low and "important: restore full natural" not in raw_low)
        or ("important: do not introduce" in out_low and "important: do not introduce" not in raw_low)
        or ("important: do not drop" in out_low and "important: do not drop" not in raw_low)
    ):
        return VerificationResult(ok=False, text=raw_clean, notes=["prompt_leak"], drift_ratio=1.0)
    if _META_PREAMBLE_RE.search(out) and not _META_PREAMBLE_RE.search(raw_clean):
        return VerificationResult(ok=False, text=raw_clean, notes=["meta_preamble"], drift_ratio=1.0)

    # Honor no-em-dash formatting unless the speaker explicitly said "em dash".
    if "—" in out and "em dash" not in raw_low and "em-dash" not in raw_low and "—" not in raw_clean:
        out = re.sub(r"\s*—\s*", ", ", out)

    # Ensure terminal punctuation on non-terminal outputs ending with an alphanumeric character.
    is_terminal_ctx = bool(context is not None and getattr(context, "is_terminal", False))
    if out and out[-1].isalnum() and not is_terminal_ctx:
        out = out + "."

    raw_norm = _normalize_for_alignment(raw_clean)
    clean_norm = _normalize_for_alignment(out)
    raw_count = len(raw_norm)
    clean_count = len(clean_norm)

    # Punctuation-collapse guard against unpunctuated copy-through walls of text.
    sent_marks = len(re.findall(r"[.?!]", out))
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

    # Profanity preservation check
    raw_prof = set(_profanity_tokens(raw_clean))
    clean_prof = set(_profanity_tokens(out))
    if raw_prof:
        if len(clean_prof & raw_prof) < len(raw_prof) * 0.5:
            return VerificationResult(ok=False, text=raw_clean, notes=["profanity_censored"], drift_ratio=1.0)
        raw_tok_set = set(re.findall(r"[a-z*]+", raw_low))
        clean_tok_set = set(re.findall(r"[a-z*]+", out.lower()))
        for root in raw_prof:
            euphs = _EUPHEMISM_MAP.get(root)
            if euphs and (euphs & (clean_tok_set - raw_tok_set)) and root not in clean_prof:
                return VerificationResult(ok=False, text=raw_clean, notes=["profanity_censored"], drift_ratio=1.0)

    extra_cand_terms = [
        str(getattr(c, "term", "") or "").strip()
        for c in (phonetic_candidates or ())
        if str(getattr(c, "term", "") or "").strip()
    ]
    merged_domain = list(domain_terms or ()) + extra_cand_terms
    ctx_terms = _collect_context_terms(context, vocabulary, merged_domain)
    raw_norm_set = set(raw_norm)
    raw_compact_set = {re.sub(r"[^a-z0-9]", "", t) for t in raw_norm if re.sub(r"[^a-z0-9]", "", t)}
    run_chars: list[str] = []
    for tok in raw_norm:
        al = re.sub(r"[^a-z0-9]", "", tok)
        if len(al) == 1:
            run_chars.append(al)
        else:
            if len(run_chars) >= 2:
                raw_compact_set.add("".join(run_chars))
            run_chars = []
    if len(run_chars) >= 2:
        raw_compact_set.add("".join(run_chars))

    # Pre-index surface-case occurrences for ungrounded proper-noun / acronym detection.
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
            d_slice = raw_norm[i1:i2]
            if len(d_slice) >= 12:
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
                if len(content_del) >= 7:
                    ctx_window = " ".join(raw_norm[i1 : min(len(raw_norm), i2 + 8)])
                    if not _RETRACTION_CUE_RE.search(ctx_window) and not _INLINE_RETRACT_RE.search(ctx_window):
                        nearby_raw = set(raw_norm[max(0, i1 - 40) : i1]) | set(
                            raw_norm[i2 : min(len(raw_norm), i2 + 40)]
                        )
                        near_clean = set(clean_norm[max(0, j1 - 35) : min(len(clean_norm), j2 + 35)])
                        truly_lost = [t for t in content_del if t not in near_clean and t not in nearby_raw]
                        if len(truly_lost) >= 6:
                            return VerificationResult(
                                ok=False,
                                text=raw_clean,
                                notes=["dropped_clause"],
                                drift_ratio=len(truly_lost) / float(max(1, raw_count)),
                            )
            continue

        r_slice = raw_norm[i1:i2]
        c_slice = clean_norm[j1:j2]
        r_join = "".join(re.sub(r"[^a-z0-9]", "", t) for t in r_slice)
        c_join = "".join(re.sub(r"[^a-z0-9]", "", t) for t in c_slice)

        # Tight 12-word window so words far away cannot mask invented false-start completions (e.g. "Node.js").
        local_win = set(raw_norm[max(0, i1 - 12) : min(len(raw_norm), i2 + 12)])

        # Code-enforced phonetic grounding for newly introduced acronyms, tech identifiers, and proper nouns.
        # Runs BEFORE _token_looks_similar short-circuit so e.g. "spell" -> "SQL" is always caught.
        for ct in c_slice:
            ct_compact = re.sub(r"[^a-z0-9]", "", ct)
            if not ct_compact or ct in raw_norm_set or ct_compact in raw_compact_set:
                continue
            if ct in ctx_terms or ct_compact in ctx_terms or ct in local_win:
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
                and t not in ctx_terms
                and t not in local_win
                and not re.fullmatch(r"\d+(?:\.\d+)?", t)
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

        # tag == "replace"
        if len(r_slice) <= 2 and len(c_slice) <= 2 and all(t in _GLUE_WORDS for t in c_slice):
            continue
        for ct in c_slice:
            if ct in _GLUE_WORDS or ct in ctx_terms or ct in local_win:
                continue
            if re.fullmatch(r"\d+(?:\.\d+)?", ct) and any(
                re.fullmatch(r"\d+(?:\.\d+)?", rt) for rt in r_slice
            ):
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

    return VerificationResult(ok=True, text=out, notes=[], drift_ratio=drift_ratio)


class FullContextCleanerEngine(_LlamaBackedEngine):
    """Single-brain full-context Qwen3 cleanup engine running over llama-server (CUDA or Vulkan)."""

    def __init__(
        self,
        repo_id: str = DEFAULT_LOOKBACK_REPO,
        filename: str = DEFAULT_LOOKBACK_GGUF,
        *,
        ctx_size: int = 4096,
        backend: str = "cuda",
    ) -> None:
        super().__init__(repo_id, filename, ctx_size=ctx_size, backend=backend)

    @classmethod
    def from_tier(cls, tier: GpuCleanupTier) -> FullContextCleanerEngine:
        return cls(
            repo_id=tier.repo_id or DEFAULT_LOOKBACK_REPO,
            filename=tier.filename or DEFAULT_LOOKBACK_GGUF,
            ctx_size=tier.ctx_size or 4096,
            backend=tier.backend if tier.backend in ("cuda", "vulkan") else "cuda",
        )

    def _build_prompt(self, user_msg: str, *, extra_instruction: str = "") -> str:
        is_qwen3 = "qwen3" in (self.filename or "").lower()
        assistant_prefix = "<think>\n\n</think>\n\n" if is_qwen3 else ""
        sys_prompt = CLEANUP_SYSTEM_PROMPT
        if extra_instruction and extra_instruction.strip():
            sys_prompt = f"{CLEANUP_SYSTEM_PROMPT}\n\n{extra_instruction.strip()}"
        return (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )

    def infer_domain_brief(
        self,
        sample_text: str,
        *,
        context: Any | None = None,
        timeout_s: float = 8.0,
    ) -> tuple[str, list[str]]:
        """Infer a concise topic and high-probability domain term list for phonetic disambiguation."""
        words = (sample_text or "").split()
        if len(words) < 25:
            return "", []
        if not self.is_loaded and not self.load():
            return "", []
        port = self._server.current_port()
        if not port:
            return "", []

        if len(words) > 550:
            excerpt = " ".join(words[:250] + ["..."] + words[-300:])
        else:
            excerpt = " ".join(words)
        user_msg = format_cleanup_user_message(excerpt, context=context)
        is_qwen3 = "qwen3" in (self.filename or "").lower()
        assistant_prefix = "<think>\n\n</think>\n\n" if is_qwen3 else ""
        prompt = (
            f"<|im_start|>system\n{DOMAIN_PRIME_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{_DOMAIN_PRIME_FEWSHOT_U}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}{_DOMAIN_PRIME_FEWSHOT_A}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )
        payload = json.dumps(
            {
                "prompt": prompt,
                "temperature": 0.0,
                "repeat_penalty": 1.08,
                "n_predict": 180,
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "cache_prompt": True,
                "json_schema": _DOMAIN_PRIME_SCHEMA,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        try:
            conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw_body = resp.read()
            if resp.status != 200:
                return "", []
            data = json.loads(raw_body.decode("utf-8"))
            self._server.touch()
            content = _THINK_BLOCK_RE.sub("", str(data.get("content", "") or "")).strip()
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                return "", []
            topic = " ".join(str(parsed.get("topic") or "").split()).strip()[:120]
            raw_terms = parsed.get("terms")
            terms: list[str] = []
            seen: set[str] = set()
            if isinstance(raw_terms, list):
                for item in raw_terms:
                    t = " ".join(str(item or "").split()).strip()
                    key = t.lower()
                    if 2 <= len(t) <= 48 and key not in seen:
                        seen.add(key)
                        terms.append(t)
                        if len(terms) >= 15:
                            break
            return topic, terms
        except Exception as exc:
            _LOG.warning("Domain brief inference skipped: %s", exc)
            return "", []
        finally:
            conn.close()

    def extract_glossary_candidates(
        self,
        raw_text: str,
        cleaned_text: str,
        *,
        context: Any | None = None,
        timeout_s: float = 10.0,
    ) -> list[tuple[str, str]]:
        """Extract newly spelled or explicitly clarified niche proper terms with short context hints."""
        if not raw_text or not _GLOSSARY_LEARN_CUE_RE.search(raw_text):
            return []
        if not self.is_loaded:
            return []
        port = self._server.current_port()
        if not port:
            return []

        raw_excerpt = " ".join(raw_text.split()[:1200])
        clean_excerpt = " ".join((cleaned_text or "").split()[:1200])
        ctx_block = ""
        if context is not None:
            app = str(getattr(context, "app_name", "") or "").strip()
            win = str(getattr(context, "window_title", "") or "").strip()
            if app or win:
                ctx_block = f"Active Context: App={app} Window={win}\n\n"
        user_msg = f"{ctx_block}Raw transcript:\n{raw_excerpt}\n\nCleaned transcript:\n{clean_excerpt}"
        is_qwen3 = "qwen3" in (self.filename or "").lower()
        assistant_prefix = "<think>\n\n</think>\n\n" if is_qwen3 else ""
        prompt = (
            f"<|im_start|>system\n{GLOSSARY_EXTRACT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )
        payload = json.dumps(
            {
                "prompt": prompt,
                "temperature": 0.0,
                "repeat_penalty": 1.08,
                "n_predict": 200,
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "cache_prompt": True,
                "json_schema": _GLOSSARY_EXTRACT_SCHEMA,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        try:
            conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw_body = resp.read()
            if resp.status != 200:
                return []
            data = json.loads(raw_body.decode("utf-8"))
            self._server.touch()
            content = _THINK_BLOCK_RE.sub("", str(data.get("content", "") or "")).strip()
            parsed = json.loads(content)
            raw_entries = parsed.get("entries") if isinstance(parsed, dict) else []
            if not isinstance(raw_entries, list):
                return []
            out: list[tuple[str, str]] = []
            seen: set[str] = set()
            for item in raw_entries[:5]:
                if not isinstance(item, dict):
                    continue
                term = " ".join(str(item.get("term") or "").split()).strip()
                hint = " ".join(str(item.get("hint") or "").split()).strip()
                if not term or not hint:
                    continue
                tl = term.lower()
                if tl in _GLUE_WORDS or tl in _PROFANITY_ROOTS or tl in seen:
                    continue
                seen.add(tl)
                out.append((term, hint))
            return out
        except Exception as exc:
            _LOG.warning("Glossary extraction skipped: %s", exc)
            return []
        finally:
            conn.close()

    def _clean_chunk(
        self,
        annotated_chunk: str,
        *,
        port: int,
        context: Any | None = None,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 25.0,
        extra_instruction: str = "",
        domain_topic: str = "",
        domain_terms: list[str] | tuple[str, ...] | None = None,
        phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
    ) -> str:
        user_msg = format_cleanup_user_message(
            annotated_chunk,
            context=context,
            prior_context=prior_context,
            vocabulary=vocabulary,
            domain_topic=domain_topic,
            domain_terms=domain_terms,
            phonetic_candidates=phonetic_candidates,
        )
        prompt = self._build_prompt(user_msg, extra_instruction=extra_instruction)
        in_words = max(1, len(annotated_chunk.split()))
        payload = json.dumps(
            {
                "prompt": prompt,
                "temperature": 0.0,
                "n_predict": min(2200, max(96, int(in_words * 1.45) + 48)),
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "cache_prompt": True,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        try:
            conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw_body = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            data = json.loads(raw_body.decode("utf-8"))
            self._server.touch()
            content = str(data.get("content", "") or "")
            return _THINK_BLOCK_RE.sub("", content).strip()
        finally:
            conn.close()

    def _build_reconcile_prompt(self, user_msg: str) -> str:
        is_qwen3 = "qwen3" in (self.filename or "").lower()
        assistant_prefix = "<think>\n\n</think>\n\n" if is_qwen3 else ""
        return (
            f"<|im_start|>system\n{RECONCILE_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{_RECONCILE_FEWSHOT_U1}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}{_RECONCILE_FEWSHOT_A1}<|im_end|>\n"
            f"<|im_start|>user\n{_RECONCILE_FEWSHOT_U2}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}{_RECONCILE_FEWSHOT_A2}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )

    def _polish_chunk(
        self,
        p1_text: str,
        *,
        raw_chunk: str,
        port: int,
        context: Any | None = None,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 25.0,
        domain_topic: str = "",
        domain_terms: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        """Run a focused Pass 2 copy-edit on punctuated >=60w blocks with over-trim and profanity guards."""
        p1_words = p1_text.split()
        if len(p1_words) < 60:
            return p1_text
        user_msg = format_cleanup_user_message(
            p1_text,
            context=context,
            prior_context=prior_context,
            vocabulary=vocabulary,
            domain_topic=domain_topic,
            domain_terms=domain_terms,
        )
        is_qwen3 = "qwen3" in (self.filename or "").lower()
        assistant_prefix = "<think>\n\n</think>\n\n" if is_qwen3 else ""
        prompt = (
            f"<|im_start|>system\n{COPYEDIT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )
        payload = json.dumps(
            {
                "prompt": prompt,
                "temperature": 0.0,
                "n_predict": min(2200, max(96, int(len(p1_words) * 1.45) + 48)),
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "cache_prompt": True,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        try:
            conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw_body = resp.read()
            if resp.status != 200:
                return p1_text
            data = json.loads(raw_body.decode("utf-8"))
            self._server.touch()
            p2_out = _THINK_BLOCK_RE.sub("", str(data.get("content", "") or "")).strip()
        except Exception as exc:
            _LOG.warning("Pass 2 copy-edit failed, keeping Pass 1 output: %s", exc)
            return p1_text
        finally:
            conn.close()

        if not p2_out:
            return p1_text
        ver2 = verify_cleaned_transcript(
            raw_chunk, p2_out, context=context, vocabulary=vocabulary, domain_terms=domain_terms
        )
        if not ver2.ok:
            return p1_text
        has_retract = bool(_RETRACTION_CUE_RE.search(p1_text))
        min_ratio = 0.65 if has_retract else 0.78
        if len(ver2.text.split()) < int(len(p1_words) * min_ratio):
            return p1_text
        if not has_retract and len(_profanity_tokens(ver2.text)) < len(_profanity_tokens(p1_text)):
            return p1_text
        return ver2.text

    def reconcile(
        self,
        assembled_text: str,
        *,
        context: Any | None = None,
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 15.0,
        domain_topic: str = "",
        domain_terms: list[str] | tuple[str, ...] | None = None,
        phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
    ) -> LookbackResult:
        """Run one fast global JSON-patch reconciliation pass over an assembled transcript."""
        t0 = time.monotonic()
        if not assembled_text or not assembled_text.strip():
            return LookbackResult(text=assembled_text, applied_edits=[], rejected_edits=[], elapsed_s=0.0, used_llm=False)

        max_words = int(self._server.ctx_size * 0.62)
        if max_words > 0 and len(assembled_text.split()) > max_words:
            _LOG.info(
                "Skipping global reconcile (%d words exceeds ctx guard %d)",
                len(assembled_text.split()),
                max_words,
            )
            return LookbackResult(
                text=assembled_text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )

        if not self.is_loaded and not self.load():
            return LookbackResult(
                text=assembled_text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )
        port = self._server.current_port()
        if not port:
            return LookbackResult(
                text=assembled_text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )

        user_msg = format_cleanup_user_message(
            assembled_text,
            context=context,
            vocabulary=vocabulary,
            domain_topic=domain_topic,
            domain_terms=domain_terms,
            phonetic_candidates=phonetic_candidates,
        )
        prompt = self._build_reconcile_prompt(user_msg)
        payload = json.dumps(
            {
                "prompt": prompt,
                "temperature": 0.0,
                "repeat_penalty": 1.12,
                "n_predict": 600,
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "cache_prompt": True,
                "json_schema": _RECONCILE_SCHEMA,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        try:
            conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw_body = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            data = json.loads(raw_body.decode("utf-8"))
            self._server.touch()
            content = _THINK_BLOCK_RE.sub("", str(data.get("content", "") or "")).strip()
            raw_edits = _parse_reconcile_edits_json(content)
            merged_dterms = list(domain_terms or ()) + [
                str(getattr(c, "term", "") or "").strip()
                for c in (phonetic_candidates or ())
                if str(getattr(c, "term", "") or "").strip()
            ]
            patched, applied, rejected = validate_and_apply_reconcile_patches(
                assembled_text,
                raw_edits,
                context=context,
                vocabulary=vocabulary,
                domain_terms=merged_dterms or None,
            )
            return LookbackResult(
                text=patched,
                applied_edits=applied,
                rejected_edits=rejected,
                elapsed_s=time.monotonic() - t0,
                used_llm=True,
            )
        except Exception as exc:
            _LOG.warning("Global reconcile inference failed: %s", exc)
            return LookbackResult(
                text=assembled_text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )
        finally:
            conn.close()

    def clean(
        self,
        annotated_text: str,
        *,
        context: Any | None = None,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 25.0,
        allow_polish: bool = False,
        extra_instruction: str = "",
        domain_topic: str = "",
        domain_terms: list[str] | tuple[str, ...] | None = None,
        phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
    ) -> str:
        """Clean a full pause-annotated transcript, chunking only above ~280 words."""
        if not annotated_text or not annotated_text.strip():
            return ""
        if not self.is_loaded and not self.load():
            raise RuntimeError(self.last_error or "Cleanup LLM unavailable")
        port = self._server.current_port()
        if not port:
            raise RuntimeError(self.last_error or "Cleanup LLM port unavailable")

        target_words = 240 if self._server.ctx_size <= 3072 else 280
        chunks = chunk_text_for_full_context(annotated_text, target_words=target_words)
        if not chunks:
            return ""
        out_parts: list[str] = []
        prior_ctx = prior_context
        for ch in chunks:
            cleaned_ch = self._clean_chunk(
                ch,
                port=port,
                context=context,
                prior_context=prior_ctx,
                vocabulary=vocabulary,
                timeout_s=timeout_s,
                extra_instruction=extra_instruction,
                domain_topic=domain_topic,
                domain_terms=domain_terms,
                phonetic_candidates=phonetic_candidates,
            )
            if cleaned_ch:
                polished_ch = (
                    self._polish_chunk(
                        cleaned_ch,
                        raw_chunk=_LEAKED_PAUSE_RE.sub(" ", ch),
                        port=port,
                        context=context,
                        prior_context=prior_ctx,
                        vocabulary=vocabulary,
                        timeout_s=timeout_s,
                        domain_topic=domain_topic,
                        domain_terms=domain_terms,
                    )
                    if allow_polish
                    else cleaned_ch
                )
                out_parts.append(polished_ch)
                prior_ctx = polished_ch[-250:]
        return " ".join(out_parts).strip()


class TwoStageCleanupPipeline:
    """Unified full-context tiered Qwen3 cleanup pipeline with word-alignment verification and spaCy fallback."""

    def __init__(
        self,
        spacy_cleaner: PurposeBuiltCleaner,
        *,
        engine: FullContextCleanerEngine | None = None,
        s1: S1MiniNormalizer | None = None,
        patcher: ContextLookbackEngine | None = None,
        tier: GpuCleanupTier | None = None,
    ) -> None:
        self._spacy = spacy_cleaner
        self._legacy_mode = s1 is not None or patcher is not None
        self._tier: GpuCleanupTier = tier if tier is not None else detect_gpu_cleanup_tier()
        self._s1 = s1
        self._patcher = patcher
        if self._legacy_mode:
            self._engine: FullContextCleanerEngine | None = None
        elif engine is not None:
            self._engine = engine
        elif self._tier.tier != "cpu":
            self._engine = FullContextCleanerEngine.from_tier(self._tier)
        else:
            self._engine = None

        self._lock = threading.Lock()
        self._gen = 0
        self._engine_thread: threading.Thread | None = None
        self._s1_thread: threading.Thread | None = None
        self._patch_thread: threading.Thread | None = None
        self._hw_eligible: bool | None = None
        self._last_used_ts = 0.0

    @property
    def tier_info(self) -> GpuCleanupTier:
        return self._tier

    @property
    def last_used_ts(self) -> float:
        vals = [self._last_used_ts]
        if self._engine is not None:
            vals.append(float(getattr(self._engine, "last_used_ts", 0.0) or 0.0))
        if self._s1 is not None:
            vals.append(float(getattr(self._s1, "last_used_ts", 0.0) or 0.0))
        if self._patcher is not None:
            vals.append(float(getattr(self._patcher, "last_used_ts", 0.0) or 0.0))
        return max(vals)

    @property
    def is_loaded(self) -> bool:
        if self._engine is not None and self._engine.is_loaded:
            return True
        if self._s1 is not None and self._s1.is_loaded:
            return True
        if self._patcher is not None and self._patcher.is_loaded:
            return True
        return False

    def is_hardware_eligible(self) -> bool:
        if self._hw_eligible is not None:
            return self._hw_eligible
        if self._legacy_mode:
            self._hw_eligible = has_sufficient_gpu_vram(15500.0)
            return self._hw_eligible
        if self._tier.tier == "cpu" or self._engine is None:
            self._hw_eligible = False
            return False
        if sys.platform != "win32":
            exe = get_llm_bin_dir(self._tier.backend) / "llama-server"
            self._hw_eligible = exe.is_file() or bool(shutil.which("llama-server"))
            return self._hw_eligible
        self._hw_eligible = True
        return True

    def ensure_assets_on_disk(self, on_status: Callable[[str], None] | None = None) -> bool:
        """Ensure llama-server and the tiered GGUF model exist locally without loading into VRAM."""
        if self._legacy_mode and self._s1 is not None and self._patcher is not None:
            exe = ensure_local_llama_server(backend="cuda", on_status=on_status)
            if exe is None:
                return False
            s1_gguf = ensure_local_gguf_model(self._s1.repo_id, self._s1.filename, on_status=on_status)
            if s1_gguf is None:
                return False
            patch_gguf = ensure_local_gguf_model(
                self._patcher.repo_id, self._patcher.filename, on_status=on_status
            )
            return patch_gguf is not None

        if self._engine is None or self._tier.tier == "cpu":
            return False
        exe = ensure_local_llama_server(backend=self._tier.backend, on_status=on_status)
        if exe is None:
            return False
        gguf = ensure_local_gguf_model(self._engine.repo_id, self._engine.filename, on_status=on_status)
        return gguf is not None

    @staticmethod
    def is_short_fast_path(raw_text: str) -> bool:
        """Return True for short replies (<= 5 words) lacking quote or self-correction cues."""
        words = raw_text.strip().split()
        if not words or len(words) > 5:
            return False
        return _FAST_PATH_CUE_RE.search(raw_text) is None

    def warm_async(self) -> None:
        """Start background warm load of the active cleanup engine without blocking hotkey start."""
        if self._legacy_mode:
            with self._lock:
                gen = self._gen
                if (
                    self._s1 is not None
                    and not self._s1.is_loaded
                    and (self._s1_thread is None or not self._s1_thread.is_alive())
                ):
                    def load_s1() -> None:
                        with self._lock:
                            if gen != self._gen:
                                return
                        self._s1.load()

                    self._s1_thread = threading.Thread(target=load_s1, name="PTaterWarmS1Mini", daemon=True)
                    self._s1_thread.start()

                if (
                    self._patcher is not None
                    and not self._patcher.is_loaded
                    and (self._patch_thread is None or not self._patch_thread.is_alive())
                ):
                    def load_patch() -> None:
                        with self._lock:
                            if gen != self._gen:
                                return
                        self._patcher.load()

                    self._patch_thread = threading.Thread(target=load_patch, name="PTaterWarmQwen14B", daemon=True)
                    self._patch_thread.start()
            return

        if self._engine is None:
            return
        with self._lock:
            gen = self._gen
            if not self._engine.is_loaded and (self._engine_thread is None or not self._engine_thread.is_alive()):
                engine = self._engine

                def load_engine() -> None:
                    with self._lock:
                        if gen != self._gen:
                            return
                    engine.load()

                self._engine_thread = threading.Thread(
                    target=load_engine, name="PTaterWarmCleanupLLM", daemon=True
                )
                self._engine_thread.start()

    def unload(self) -> None:
        with self._lock:
            self._gen += 1
            self._engine_thread = None
            self._s1_thread = None
            self._patch_thread = None
        if self._engine is not None:
            self._engine.unload()
        if self._s1 is not None:
            self._s1.unload()
        if self._patcher is not None:
            self._patcher.unload()

    def _clean_final_legacy(
        self,
        raw_text: str,
        *,
        words: list[Any] | None,
        pause_s: float,
        long_pause_s: float,
    ) -> CleanResult:
        t0 = time.monotonic()
        with self._lock:
            gen = self._gen
            s1_thread = self._s1_thread
            patch_thread = self._patch_thread

        s1 = self._s1
        patcher = self._patcher
        assert s1 is not None and patcher is not None

        s1_timed_out = False
        if not s1.is_loaded and s1_thread is not None and s1_thread.is_alive():
            s1_thread.join(timeout=5.0)
            s1_timed_out = s1_thread.is_alive()
        if not s1_timed_out and not s1.is_loaded and gen == self._gen:
            s1.load()

        notes: list[str] = []
        guardrail_hit = False
        if s1.is_loaded:
            try:
                stage2a_text, s1_notes = s1.normalize(
                    raw_text,
                    fallback_fn=lambda ch: self._spacy.clean(ch, pause_s=pause_s, long_pause_s=long_pause_s).text,
                )
                notes.extend(s1_notes)
                if s1_notes:
                    guardrail_hit = True
            except Exception as exc:
                _LOG.warning("S1-mini failed, falling back to spaCy: %s", exc)
                stage2a_text = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s).text
                notes.append("s1_spacy_fallback")
                guardrail_hit = True
        else:
            stage2a_text = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s).text
            notes.append("s1_unavailable_spacy")

        if self.is_short_fast_path(raw_text) and not patcher.is_loaded:
            notes.append("short_fast_path")
            self._last_used_ts = time.monotonic()
            return CleanResult(
                text=stage2a_text,
                guardrail_intervened=guardrail_hit,
                guardrail_notes=";".join(notes),
                elapsed_s=time.monotonic() - t0,
            )

        patch_timed_out = False
        if not patcher.is_loaded:
            if patch_thread is not None and patch_thread.is_alive():
                patch_thread.join(timeout=12.0)
                patch_timed_out = patch_thread.is_alive()
            if not patch_timed_out and not patcher.is_loaded and gen == self._gen:
                patcher.load()

        final_text = stage2a_text
        if patcher.is_loaded:
            patch_res = patcher.refine(stage2a_text, timeout_s=8.0)
            final_text = patch_res.text
            if patch_res.rejected_edits:
                guardrail_hit = True
                notes.append(f"patch_rejected:{len(patch_res.rejected_edits)}")
            if patch_res.applied_edits:
                notes.append(f"patch_applied:{len(patch_res.applied_edits)}")
        else:
            notes.append("patcher_unavailable")

        self._last_used_ts = time.monotonic()
        return CleanResult(
            text=final_text,
            guardrail_intervened=guardrail_hit,
            guardrail_notes=";".join(notes),
            elapsed_s=time.monotonic() - t0,
        )

    def clean_final(
        self,
        raw_text: str,
        *,
        words: list[Any] | None = None,
        pause_s: float = 0.85,
        long_pause_s: float = 1.8,
        use_gpu: bool = True,
        context: Any | None = None,
        vocabulary: list[str] | tuple[str, ...] | None = None,
    ) -> CleanResult:
        t0 = time.monotonic()
        if not raw_text or not raw_text.strip():
            return CleanResult(text="", guardrail_intervened=False, guardrail_notes="", elapsed_s=0.0)

        if self._legacy_mode:
            if not use_gpu:
                return self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            return self._clean_final_legacy(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)

        if not use_gpu or self._engine is None:
            return self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)

        if self.is_short_fast_path(raw_text) and not self._engine.is_loaded:
            res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            self._last_used_ts = time.monotonic()
            return CleanResult(
                text=res.text,
                guardrail_intervened=False,
                guardrail_notes="short_fast_path",
                elapsed_s=time.monotonic() - t0,
            )

        with self._lock:
            gen = self._gen
            eng_thread = self._engine_thread

        eng_timed_out = False
        if not self._engine.is_loaded:
            if eng_thread is not None and eng_thread.is_alive():
                eng_thread.join(timeout=15.0)
                eng_timed_out = eng_thread.is_alive()
            if not eng_timed_out and not self._engine.is_loaded and gen == self._gen:
                self._engine.load()

        if not self._engine.is_loaded:
            spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            return CleanResult(
                text=spacy_res.text,
                guardrail_intervened=True,
                guardrail_notes="llm_unavailable_spacy",
                elapsed_s=time.monotonic() - t0,
            )

        annotated = build_annotated_transcript(raw_text, words=words)
        phonetic_cands = retrieve_phonetic_candidates(
            raw_text,
            words=words,
            vocabulary=vocabulary,
            context=context,
        )
        try:
            if phonetic_candidates_kw := ({"phonetic_candidates": phonetic_cands} if phonetic_cands else {}):
                llm_out = self._engine.clean(
                    annotated,
                    context=context,
                    vocabulary=vocabulary,
                    **phonetic_candidates_kw,
                )
            else:
                llm_out = self._engine.clean(annotated, context=context, vocabulary=vocabulary)
        except TypeError:
            try:
                llm_out = self._engine.clean(annotated, context=context, vocabulary=vocabulary)
            except Exception as exc:
                _LOG.warning("Full-context cleanup LLM failed, falling back to spaCy: %s", exc)
                spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
                return CleanResult(
                    text=spacy_res.text,
                    guardrail_intervened=True,
                    guardrail_notes="llm_error_spacy",
                    elapsed_s=time.monotonic() - t0,
                )
        except Exception as exc:
            _LOG.warning("Full-context cleanup LLM failed, falling back to spaCy: %s", exc)
            spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            return CleanResult(
                text=spacy_res.text,
                guardrail_intervened=True,
                guardrail_notes="llm_error_spacy",
                elapsed_s=time.monotonic() - t0,
            )

        ver = verify_cleaned_transcript(
            raw_text,
            llm_out,
            context=context,
            vocabulary=vocabulary,
            phonetic_candidates=phonetic_cands,
        )
        if not ver.ok and any(
            n == "punctuation_collapse" or n == "dropped_clause" or n.startswith("ungrounded_term:")
            for n in ver.notes
        ):
            if "punctuation_collapse" in ver.notes:
                extra_msg = "IMPORTANT: Restore full natural commas, periods, and question marks throughout."
            elif "dropped_clause" in ver.notes:
                extra_msg = "IMPORTANT: Do not drop any distinct point, clause, or side remark unless explicitly retracted."
            else:
                extra_msg = "IMPORTANT: Do not introduce ungrounded acronyms or words that do not sound like the spoken input."
            _LOG.info("Retrying cleanup once after %s", ";".join(ver.notes))
            try:
                kw: dict[str, Any] = {
                    "context": context,
                    "vocabulary": vocabulary,
                    "extra_instruction": extra_msg,
                }
                if phonetic_cands:
                    kw["phonetic_candidates"] = phonetic_cands
                retry_out = self._engine.clean(annotated, **kw)
                ver = verify_cleaned_transcript(
                    raw_text,
                    retry_out,
                    context=context,
                    vocabulary=vocabulary,
                    phonetic_candidates=phonetic_cands,
                )
            except TypeError:
                try:
                    retry_out = self._engine.clean(annotated, context=context, vocabulary=vocabulary)
                    ver = verify_cleaned_transcript(
                        raw_text,
                        retry_out,
                        context=context,
                        vocabulary=vocabulary,
                        phonetic_candidates=phonetic_cands,
                    )
                except Exception as exc:
                    _LOG.warning("Cleanup retry failed: %s", exc)
            except Exception as exc:
                _LOG.warning("Cleanup retry failed: %s", exc)

        self._last_used_ts = time.monotonic()
        if not ver.ok:
            _LOG.warning("Cleanup verifier rejected LLM output (%s); falling back to spaCy", ";".join(ver.notes))
            spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            return CleanResult(
                text=spacy_res.text,
                guardrail_intervened=True,
                guardrail_notes=";".join(ver.notes),
                elapsed_s=time.monotonic() - t0,
            )

        return CleanResult(
            text=ver.text,
            guardrail_intervened=False,
            guardrail_notes=f"tier:{self._tier.tier}",
            elapsed_s=time.monotonic() - t0,
        )

    def learn_glossary_terms(
        self,
        raw_text: str,
        cleaned_text: str,
        *,
        context: Any | None = None,
    ) -> list[tuple[str, str]]:
        """Extract newly clarified contextual glossary terms when the GPU cleanup engine is already warm."""
        if self._legacy_mode or self._engine is None or not self._engine.is_loaded:
            return []
        extractor = getattr(self._engine, "extract_glossary_candidates", None)
        if not callable(extractor):
            return []
        try:
            return list(extractor(raw_text, cleaned_text, context=context))
        except Exception as exc:
            _LOG.warning("Glossary learning skipped: %s", exc)
            return []


def _words_to_plain_local(words: list[Any]) -> str:
    parts: list[str] = []
    for w in words:
        tok = str(getattr(w, "text", "") or "").strip()
        if not tok:
            continue
        if parts and bool(getattr(w, "attach_prev", False)):
            parts[-1] += tok
        else:
            parts.append(tok)
    return " ".join(parts)


def _norm_word_token(w: Any) -> str:
    return re.sub(r"\s+", "", str(getattr(w, "text", "") or "").strip().lower())


def _choose_block_end(
    words: list[Any],
    start_idx: int,
    settled_end_idx: int,
    min_words: int,
    max_words: int,
) -> int | None:
    """Pick a clean settled block end preferring a natural pause >= 0.55s or sentence boundary."""
    available = settled_end_idx - start_idx
    if available < min_words:
        return None
    low = start_idx + min_words
    high = min(settled_end_idx, start_idx + max_words)

    for k in range(high, low - 1, -1):
        if k <= 0 or k >= len(words):
            continue
        prev_end = float(getattr(words[k - 1], "end_s", 0.0) or 0.0)
        cur_start = float(getattr(words[k], "start_s", prev_end) or prev_end)
        if (cur_start - prev_end) >= 0.55:
            return k

    for k in range(high, low - 1, -1):
        if k <= 0 or k > len(words):
            continue
        prev_txt = str(getattr(words[k - 1], "text", "") or "").rstrip()
        if prev_txt.endswith((".", "?", "!")):
            return k

    if available >= max_words:
        return high
    return None


class RollingCleanupSession:
    """Cleans settled transcript blocks in background behind a 45s trail, then reconciles globally on stop."""

    SETTLED_TRAIL_S = 45.0
    MIN_BLOCK_WORDS = 200
    MAX_BLOCK_WORDS = 280

    def __init__(
        self,
        pipeline: TwoStageCleanupPipeline,
        *,
        context: Any | None = None,
        vocabulary: list[str] | tuple[str, ...] | None = None,
        use_gpu: bool = True,
    ) -> None:
        self._pipeline = pipeline
        self._context = context
        self._vocabulary = vocabulary
        self._use_gpu = bool(use_gpu)

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._latest_words: list[Any] = []
        self._cleaned_prefix_tokens: list[str] = []
        self._cleaned_chunks: list[str] = []
        self._domain_topic = ""
        self._domain_terms: list[str] = []
        self._spacy_block_fallbacks = 0
        self._aborted = False
        self._finalized = False
        self._worker: threading.Thread | None = None

    def update_context(self, context: Any | None) -> None:
        with self._lock:
            self._context = context

    def _settled_end_index(self, words: list[Any]) -> int:
        if not words:
            return 0
        latest_end_s = float(getattr(words[-1], "end_s", 0.0) or 0.0)
        cutoff_s = latest_end_s - self.SETTLED_TRAIL_S
        if cutoff_s <= 0.0:
            return 0
        idx = 0
        for i, w in enumerate(words):
            if float(getattr(w, "end_s", 0.0) or 0.0) <= cutoff_s:
                idx = i + 1
            else:
                break
        return idx

    def on_committed_words(self, words: list[Any]) -> None:
        if (
            self._cancel_event.is_set()
            or not self._use_gpu
            or self._pipeline._legacy_mode
            or self._pipeline._engine is None
        ):
            return
        snapshot = list(words)
        if not snapshot:
            return
        with self._lock:
            if self._finalized or self._aborted:
                return
            self._latest_words = snapshot
            if self._worker is not None and self._worker.is_alive():
                return
            settled_end = self._settled_end_index(snapshot)
            start_idx = len(self._cleaned_prefix_tokens)
            if _choose_block_end(
                snapshot, start_idx, settled_end, self.MIN_BLOCK_WORDS, self.MAX_BLOCK_WORDS
            ) is None:
                return
            worker = threading.Thread(target=self._worker_loop, name="PTaterRollingClean", daemon=True)
            self._worker = worker
            worker.start()

    def _clean_verified_slice(
        self,
        slice_words: list[Any],
        *,
        context: Any | None,
        prior_context: str,
        vocabulary: list[str] | tuple[str, ...] | None,
        extra_terms: list[str] | tuple[str, ...] | None = None,
    ) -> VerificationResult | None:
        engine = self._pipeline._engine
        if engine is None:
            return None
        raw_slice = _words_to_plain_local(slice_words)
        if not raw_slice.strip():
            return VerificationResult(ok=True, text="", notes=[], drift_ratio=0.0)
        annotated = build_annotated_transcript(raw_slice, words=slice_words)
        phonetic_cands = retrieve_phonetic_candidates(
            raw_slice,
            words=slice_words,
            vocabulary=vocabulary,
            context=context,
            extra_terms=extra_terms,
        )
        try:
            if phonetic_cands:
                llm_out = engine.clean(
                    annotated,
                    context=context,
                    prior_context=prior_context,
                    vocabulary=vocabulary,
                    phonetic_candidates=phonetic_cands,
                )
            else:
                llm_out = engine.clean(
                    annotated,
                    context=context,
                    prior_context=prior_context,
                    vocabulary=vocabulary,
                )
        except TypeError:
            try:
                llm_out = engine.clean(
                    annotated,
                    context=context,
                    prior_context=prior_context,
                    vocabulary=vocabulary,
                )
            except Exception as exc:
                _LOG.warning("Rolling cleanup block failed: %s", exc)
                return None
        except Exception as exc:
            _LOG.warning("Rolling cleanup block failed: %s", exc)
            return None

        ver = verify_cleaned_transcript(
            raw_slice,
            llm_out,
            context=context,
            vocabulary=vocabulary,
            phonetic_candidates=phonetic_cands,
        )
        if not ver.ok:
            if "punctuation_collapse" in ver.notes:
                extra_msg = "IMPORTANT: Restore full natural commas, periods, and question marks throughout."
            elif "dropped_clause" in ver.notes:
                extra_msg = "IMPORTANT: Do not drop any distinct point, clause, or side remark unless explicitly retracted."
            elif any(n.startswith("ungrounded_term:") for n in ver.notes):
                extra_msg = "IMPORTANT: Do not introduce ungrounded acronyms or words that do not sound like the spoken input."
            else:
                extra_msg = "IMPORTANT: Keep every original word, detail, and profanity intact while restoring full punctuation."
            try:
                kw: dict[str, Any] = {
                    "context": context,
                    "prior_context": prior_context,
                    "vocabulary": vocabulary,
                    "extra_instruction": extra_msg,
                }
                if phonetic_cands:
                    kw["phonetic_candidates"] = phonetic_cands
                retry_out = engine.clean(annotated, **kw)
                ver = verify_cleaned_transcript(
                    raw_slice,
                    retry_out,
                    context=context,
                    vocabulary=vocabulary,
                    phonetic_candidates=phonetic_cands,
                )
            except TypeError:
                try:
                    retry_out = engine.clean(
                        annotated,
                        context=context,
                        prior_context=prior_context,
                        vocabulary=vocabulary,
                    )
                    ver = verify_cleaned_transcript(
                        raw_slice,
                        retry_out,
                        context=context,
                        vocabulary=vocabulary,
                        phonetic_candidates=phonetic_cands,
                    )
                except Exception as exc:
                    _LOG.warning("Rolling cleanup retry failed: %s", exc)
            except Exception as exc:
                _LOG.warning("Rolling cleanup retry failed: %s", exc)
        return ver

    def _worker_loop(self) -> None:
        engine = self._pipeline._engine
        if engine is None:
            return
        try:
            while not self._cancel_event.is_set():
                with self._lock:
                    if self._finalized or self._aborted:
                        return
                    snapshot = self._latest_words
                    start_idx = len(self._cleaned_prefix_tokens)
                    settled_end = self._settled_end_index(snapshot)
                    end_idx = _choose_block_end(
                        snapshot, start_idx, settled_end, self.MIN_BLOCK_WORDS, self.MAX_BLOCK_WORDS
                    )
                    if end_idx is None:
                        if self._worker is threading.current_thread():
                            self._worker = None
                        return
                    slice_words = snapshot[start_idx:end_idx]
                    slice_tokens = [_norm_word_token(w) for w in slice_words]
                    prior_ctx = self._cleaned_chunks[-1][-250:] if self._cleaned_chunks else ""
                    ctx = self._context
                    vocab = self._vocabulary
                    sess_terms = list(self._domain_terms)

                if not engine.is_loaded:
                    if not engine.load():
                        with self._lock:
                            self._aborted = True
                        return
                if self._cancel_event.is_set():
                    return

                ver = self._clean_verified_slice(
                    slice_words,
                    context=ctx,
                    prior_context=prior_ctx,
                    vocabulary=vocab,
                    extra_terms=sess_terms,
                )
                if self._cancel_event.is_set():
                    return
                if ver is None:
                    _LOG.info("Aborting rolling cleanup after block error; finalize will run clean_final")
                    with self._lock:
                        self._aborted = True
                    return

                block_text = ver.text.strip()
                used_spacy_fallback = False
                if not ver.ok:
                    _LOG.warning(
                        "Rolling block verifier rejected (%s); using spaCy for this block only",
                        ";".join(ver.notes),
                    )
                    raw_slice = _words_to_plain_local(slice_words)
                    spacy_blk = self._pipeline._spacy.clean(raw_slice, words=slice_words)
                    block_text = spacy_blk.text.strip()
                    used_spacy_fallback = True

                new_terms = _extract_session_proper_terms(block_text) if not used_spacy_fallback else []
                with self._lock:
                    if self._cancel_event.is_set() or self._aborted:
                        return
                    self._cleaned_prefix_tokens.extend(slice_tokens)
                    if block_text:
                        self._cleaned_chunks.append(block_text)
                    if new_terms:
                        seen_t = {t.lower() for t in self._domain_terms}
                        for t in new_terms:
                            if t.lower() not in seen_t and len(self._domain_terms) < 25:
                                seen_t.add(t.lower())
                                self._domain_terms.append(t)
                    if used_spacy_fallback:
                        self._spacy_block_fallbacks += 1
                    self._pipeline._last_used_ts = time.monotonic()
        finally:
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._lock:
            self._finalized = True
            self._latest_words = []

    def finalize(
        self,
        raw_text: str,
        *,
        words: list[Any] | None = None,
        pause_s: float = 0.85,
        long_pause_s: float = 1.8,
        use_gpu: bool = True,
        context: Any | None = None,
        vocabulary: list[str] | tuple[str, ...] | None = None,
    ) -> CleanResult:
        t0 = time.monotonic()
        with self._lock:
            self._finalized = True
            worker = self._worker
            eff_ctx = context if context is not None else self._context
            eff_vocab = vocabulary if vocabulary is not None else self._vocabulary

        if worker is not None and worker.is_alive():
            worker.join(timeout=30.0)

        with self._lock:
            aborted = self._aborted
            prefix_tokens = list(self._cleaned_prefix_tokens)
            cleaned_chunks = list(self._cleaned_chunks)
            spacy_block_fallbacks = self._spacy_block_fallbacks
            d_topic = self._domain_topic
            d_terms = list(self._domain_terms)

        engine = self._pipeline._engine
        can_use_rolling = (
            bool(use_gpu)
            and self._use_gpu
            and not self._cancel_event.is_set()
            and not aborted
            and not self._pipeline._legacy_mode
            and engine is not None
            and bool(cleaned_chunks)
            and bool(words)
            and len(words) >= len(prefix_tokens)
        )
        if can_use_rolling and words is not None:
            actual_prefix = [_norm_word_token(w) for w in words[: len(prefix_tokens)]]
            if actual_prefix != prefix_tokens:
                _LOG.info("Rolling cleanup prefix mismatch; falling back to clean_final")
                can_use_rolling = False

        if not can_use_rolling or engine is None or words is None:
            return self._pipeline.clean_final(
                raw_text,
                words=words,
                pause_s=pause_s,
                long_pause_s=long_pause_s,
                use_gpu=use_gpu,
                context=eff_ctx,
                vocabulary=eff_vocab,
            )

        notes: list[str] = [f"tier:{self._pipeline.tier_info.tier}", f"rolling:{len(cleaned_chunks)}"]
        if spacy_block_fallbacks > 0:
            notes.append(f"rolling_block_spacy:{spacy_block_fallbacks}")
        tail_words = words[len(prefix_tokens) :]
        if tail_words:
            prior_ctx = cleaned_chunks[-1][-250:] if cleaned_chunks else ""
            tail_ver = self._clean_verified_slice(
                tail_words,
                context=eff_ctx,
                prior_context=prior_ctx,
                vocabulary=eff_vocab,
                extra_terms=d_terms,
            )
            if tail_ver is not None and tail_ver.ok:
                if tail_ver.text.strip():
                    cleaned_chunks.append(tail_ver.text.strip())
            else:
                tail_raw = _words_to_plain_local(tail_words)
                spacy_tail = self._pipeline._spacy.clean(
                    tail_raw, words=tail_words, pause_s=pause_s, long_pause_s=long_pause_s
                )
                if spacy_tail.text.strip():
                    cleaned_chunks.append(spacy_tail.text.strip())
                notes.append("rolling_tail_spacy")

        assembled = " ".join(ch for ch in cleaned_chunks if ch).strip()
        rec_cands = retrieve_phonetic_candidates(
            raw_text,
            words=words,
            vocabulary=eff_vocab,
            context=eff_ctx,
            extra_terms=d_terms,
            max_candidates=8,
        )
        if rec_cands or d_terms:
            try:
                reconcile_res = engine.reconcile(
                    assembled,
                    context=eff_ctx,
                    vocabulary=eff_vocab,
                    domain_topic=d_topic,
                    domain_terms=d_terms,
                    phonetic_candidates=rec_cands,
                )
            except TypeError:
                reconcile_res = engine.reconcile(
                    assembled,
                    context=eff_ctx,
                    vocabulary=eff_vocab,
                )
        else:
            reconcile_res = engine.reconcile(
                assembled,
                context=eff_ctx,
                vocabulary=eff_vocab,
            )
        if reconcile_res.applied_edits:
            notes.append(f"reconcile:{len(reconcile_res.applied_edits)}")
        guardrail_hit = bool(reconcile_res.rejected_edits) or (spacy_block_fallbacks > 0)
        if reconcile_res.rejected_edits:
            notes.append(f"reconcile_rejected:{len(reconcile_res.rejected_edits)}")
        if "rolling_tail_spacy" in notes:
            guardrail_hit = True

        self._pipeline._last_used_ts = time.monotonic()
        return CleanResult(
            text=reconcile_res.text,
            guardrail_intervened=guardrail_hit,
            guardrail_notes=";".join(notes),
            elapsed_s=time.monotonic() - t0,
        )


ContextCleanupPipeline = TwoStageCleanupPipeline
