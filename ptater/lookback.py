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
from ptater.vram_guard import has_sufficient_gpu_vram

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


def get_llm_bin_dir() -> Path:
    d = get_app_data_dir() / "llm" / "bin"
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
    lo = 0
    while lo < len(f_toks) and lo < len(r_toks) and f_toks[lo] == r_toks[lo]:
        lo += 1
    f_rem = f_toks[lo:]
    r_rem = r_toks[lo:]
    while f_rem and r_rem and f_rem[-1] == r_rem[-1]:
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
        out_parts.append(replace)
        cursor = end
        applied.append((find, replace))
    out_parts.append(text[cursor:])
    return "".join(out_parts), applied, rejected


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
    on_status: Callable[[str], None] | None = None,
) -> Path | None:
    """Provision official prebuilt llama-server CUDA binaries on demand into %APPDATA%\\P-Tater\\llm\\bin."""
    bin_dir = get_llm_bin_dir()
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
                on_status("Downloading CUDA cleanup runtime...")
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
            _LOG.warning("Failed to provision llama-server: %s", exc)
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

    def __init__(self, repo_id: str, filename: str, *, ctx_size: int = 2048) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.ctx_size = int(ctx_size)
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

    def load(self, on_status: Callable[[str], None] | None = None) -> bool:
        with self._load_lock:
            with self._state_lock:
                if self.proc is not None and self.proc.poll() is None and self.port is not None:
                    return True
                my_gen = self._gen

            self.last_error = None
            exe = ensure_local_llama_server(on_status=on_status)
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
                    "--log-disable",
                ]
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

    def __init__(self, repo_id: str, filename: str, *, ctx_size: int = 2048) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self._server = _LlamaServerProcess(repo_id, filename, ctx_size=ctx_size)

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


class TwoStageCleanupPipeline:
    """Lazy-loaded GPU pipeline: "S1-mini" by "Superwhisper" + Qwen2.5-14B patcher with spaCy fallback."""

    def __init__(
        self,
        spacy_cleaner: PurposeBuiltCleaner,
        *,
        s1: S1MiniNormalizer | None = None,
        patcher: ContextLookbackEngine | None = None,
    ) -> None:
        self._spacy = spacy_cleaner
        self._s1 = s1 or S1MiniNormalizer()
        self._patcher = patcher or ContextLookbackEngine()
        self._lock = threading.Lock()
        self._gen = 0
        self._s1_thread: threading.Thread | None = None
        self._patch_thread: threading.Thread | None = None
        self._hw_eligible: bool | None = None
        self._last_used_ts = 0.0

    @property
    def last_used_ts(self) -> float:
        return max(
            self._last_used_ts,
            float(getattr(self._s1, "last_used_ts", 0.0) or 0.0),
            float(getattr(self._patcher, "last_used_ts", 0.0) or 0.0),
        )

    @property
    def is_loaded(self) -> bool:
        return self._s1.is_loaded or self._patcher.is_loaded

    def is_hardware_eligible(self) -> bool:
        if self._hw_eligible is not None:
            return self._hw_eligible
        if not has_sufficient_gpu_vram(15500.0):
            self._hw_eligible = False
            return False
        if sys.platform != "win32":
            exe = get_llm_bin_dir() / "llama-server"
            self._hw_eligible = exe.is_file() or bool(shutil.which("llama-server"))
            return self._hw_eligible
        self._hw_eligible = True
        return True

    def ensure_assets_on_disk(self, on_status: Callable[[str], None] | None = None) -> bool:
        """Ensure llama-server and GGUF models exist locally without loading them into VRAM."""
        exe = ensure_local_llama_server(on_status=on_status)
        if exe is None:
            return False
        s1_gguf = ensure_local_gguf_model(self._s1.repo_id, self._s1.filename, on_status=on_status)
        if s1_gguf is None:
            return False
        patch_gguf = ensure_local_gguf_model(self._patcher.repo_id, self._patcher.filename, on_status=on_status)
        return patch_gguf is not None

    @staticmethod
    def is_short_fast_path(raw_text: str) -> bool:
        """Return True for short replies (<= 6 words) lacking quote or self-correction cues."""
        words = raw_text.strip().split()
        if not words or len(words) > 6:
            return False
        return _FAST_PATH_CUE_RE.search(raw_text) is None

    def warm_async(self) -> None:
        """Start parallel background loads of S1-mini and Qwen2.5-14B without blocking hotkey start."""
        with self._lock:
            gen = self._gen
            if not self._s1.is_loaded and (self._s1_thread is None or not self._s1_thread.is_alive()):
                def load_s1() -> None:
                    with self._lock:
                        if gen != self._gen:
                            return
                    self._s1.load()

                self._s1_thread = threading.Thread(target=load_s1, name="PTaterWarmS1Mini", daemon=True)
                self._s1_thread.start()

            if not self._patcher.is_loaded and (self._patch_thread is None or not self._patch_thread.is_alive()):
                def load_patch() -> None:
                    with self._lock:
                        if gen != self._gen:
                            return
                    self._patcher.load()

                self._patch_thread = threading.Thread(target=load_patch, name="PTaterWarmQwen14B", daemon=True)
                self._patch_thread.start()

    def unload(self) -> None:
        with self._lock:
            self._gen += 1
            self._s1_thread = None
            self._patch_thread = None
        self._s1.unload()
        self._patcher.unload()

    def clean_final(
        self,
        raw_text: str,
        *,
        words: list[Any] | None = None,
        pause_s: float = 0.85,
        long_pause_s: float = 1.8,
        use_gpu: bool = True,
    ) -> CleanResult:
        t0 = time.monotonic()
        if not raw_text or not raw_text.strip():
            return CleanResult(text="", guardrail_intervened=False, guardrail_notes="", elapsed_s=0.0)

        if not use_gpu:
            return self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)

        with self._lock:
            gen = self._gen
            s1_thread = self._s1_thread
            patch_thread = self._patch_thread

        s1_timed_out = False
        if not self._s1.is_loaded and s1_thread is not None and s1_thread.is_alive():
            s1_thread.join(timeout=5.0)
            s1_timed_out = s1_thread.is_alive()
        if not s1_timed_out and not self._s1.is_loaded and gen == self._gen:
            self._s1.load()

        notes: list[str] = []
        guardrail_hit = False

        if self._s1.is_loaded:
            try:
                stage2a_text, s1_notes = self._s1.normalize(
                    raw_text,
                    fallback_fn=lambda ch: self._spacy.clean(ch, pause_s=pause_s, long_pause_s=long_pause_s).text,
                )
                notes.extend(s1_notes)
                if s1_notes:
                    guardrail_hit = True
            except Exception as exc:
                _LOG.warning("S1-mini failed, falling back to spaCy: %s", exc)
                spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
                stage2a_text = spacy_res.text
                notes.append("s1_spacy_fallback")
                guardrail_hit = True
        else:
            spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            stage2a_text = spacy_res.text
            notes.append("s1_unavailable_spacy")

        if self.is_short_fast_path(raw_text) and not self._patcher.is_loaded:
            notes.append("short_fast_path")
            self._last_used_ts = time.monotonic()
            return CleanResult(
                text=stage2a_text,
                guardrail_intervened=guardrail_hit,
                guardrail_notes=";".join(notes),
                elapsed_s=time.monotonic() - t0,
            )

        patch_timed_out = False
        if not self._patcher.is_loaded:
            if patch_thread is not None and patch_thread.is_alive():
                patch_thread.join(timeout=12.0)
                patch_timed_out = patch_thread.is_alive()
            if not patch_timed_out and not self._patcher.is_loaded and gen == self._gen:
                self._patcher.load()

        final_text = stage2a_text
        if self._patcher.is_loaded:
            patch_res = self._patcher.refine(stage2a_text, timeout_s=8.0)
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
