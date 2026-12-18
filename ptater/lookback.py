"""Fast GPU-backed patch-only context lookback via official llama-server with GBNF JSON constraints."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import zipfile

from ptater.config import get_app_data_dir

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

_LOG = logging.getLogger("ptater")

DEFAULT_LOOKBACK_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
DEFAULT_LOOKBACK_GGUF = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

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
    frozenset({"its", "its"}),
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

_LLAMA_WIN_NEEDED_EXTS = (".exe", ".dll")
_LLAMA_KEEP_EXES = {"llama-server.exe", "llama-server"}

_SYSTEM_PROMPT = (
    "You are a precision speech-to-text lookback patcher.\n"
    "Given Custom vocabulary (if any) and Transcript, output ONLY JSON matching the schema with minimal surgical edits.\n"
    "Rules:\n"
    "1. NEVER rewrite sentences, NEVER summarize, NEVER swap normal words for synonyms, and NEVER censor profanity.\n"
    "2. Emit an edit ONLY when context clearly shows a transcription slip:\n"
    "   - Proper nouns, software names, or phonetic approximations (especially matching Custom vocabulary, including phonetic multi-word forms like cube control -> kubectl, pie side six -> PySide6, CashyOS -> CachyOS, Quin 3 -> Qwen3, spacey -> spaCy, pee tater -> P-Tater, parakit -> Parakeet, anti gravity -> Antigravity, faster whisper -> faster-whisper).\n"
    "   - Context-wrong homophones or look-alike words (for example: viscous -> vicious when near anger/viciousness, their/there/they're, your/you're, its/it's, to/too, then/than, affect/effect, accept/except, whether/weather, hear/here, loose/lose, passed/past).\n"
    "   - Spoken quote markers converted to ASCII double quotes: replace 'quote <phrase> unquote' or 'quote unquote <1-2 word term>' with '\"<phrase>\"' (include the quoted words in both find and replace, never replace with bare '\"'). For 'quote unquote <term> mode/tool', quote only <term> if mode/tool is generic. Ignore normal nouns like 'price quote' or 'stock quotes'.\n"
    "   - Split decimals and percents (for example: 2 .2 percent -> 2.2%).\n"
    "3. CRITICAL: 'find' MUST be an EXACT verbatim substring of the Transcript (1 to 6 words) with exact casing/punctuation. Preserve any adjacent trailing noun if quoting only the modifier before it.\n"
    "4. Examples:\n"
    '   Transcript: "I run CashyOS and his quote unquote fast mode on my viscous day."\n'
    '   Output: {"edits": [{"find": "CashyOS", "replace": "CachyOS"}, {"find": "quote unquote fast", "replace": "\\"fast\\""}]}\n'
    '   Transcript: "This shit fucking works like a charm."\n'
    '   Output: {"edits": []}'
)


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
    f_low = find.lower()
    if "quote" not in f_low:
        return False
    f_core = [
        t for t in _extract_word_tokens(find) if t not in {"quote", "unquote", "end"}
    ]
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

    # Spoken quote wrapping is always allowed if core words match verbatim
    if _is_spoken_quote_edit(find, replace):
        return True, "ok_quote"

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

    # Never fuzz-match pure numeric changes (e.g. "two" -> "2.2")
    if any(ch.isdigit() for ch in f_alnum + r_alnum) and not re.search(r"[a-z]{2,}", f_alnum + r_alnum):
        return False, "numeric_mismatch"

    # Multi-token change where each changed word must stay similar/homophonic unless combining compounds
    ratio = difflib.SequenceMatcher(None, f_alnum, r_alnum).ratio()
    ph_f = _phonetic_skeleton(re.sub(r"[^a-z]", "", f_alnum))
    ph_r = _phonetic_skeleton(re.sub(r"[^a-z]", "", r_alnum))

    if ratio >= 0.68:
        return True, "ok_close_spelling"
    if vocab_compact and r_alnum in vocab_compact and ratio >= 0.48:
        return True, "ok_custom_vocab"
    if ph_f and ph_r and (ph_f == ph_r or difflib.SequenceMatcher(None, ph_f, ph_r).ratio() >= 0.72) and ratio >= 0.50:
        return True, "ok_phonetic"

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
        if len(matches) != 1:
            rejected.append((find, replace, f"match_count={len(matches)}"))
            continue

        m = matches[0]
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
        return None

    try:
        if on_status:
            on_status("Downloading CUDA lookback runtime...")
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={"User-Agent": "P-Tater"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            releases = json.loads(resp.read().decode("utf-8"))

        main_url = None
        cudart_url = None
        for rel in releases:
            assets = rel.get("assets") or []
            for a in assets:
                name = str(a.get("name") or "").lower()
                if name.endswith("-bin-win-cuda-12.4-x64.zip") and name.startswith("llama-"):
                    main_url = a.get("browser_download_url")
                elif name.startswith("cudart-llama-bin-win-cuda-12.4-x64"):
                    cudart_url = a.get("browser_download_url")
            if main_url:
                break

        if not main_url:
            return None

        for url in [u for u in (main_url, cudart_url) if u]:
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
                tmp_zip = Path(tmp.name)
            try:
                urllib.request.urlretrieve(url, tmp_zip)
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
    """Download quantized GGUF lookback model into non-symlinked %APPDATA%\\P-Tater\\models\\llm."""
    models_dir = get_llm_models_dir()
    target = models_dir / filename
    if target.is_file() and not target.is_symlink() and target.stat().st_size > 100_000_000:
        return target

    try:
        if on_status:
            on_status("Downloading lookback language model...")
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
        _LOG.warning("Failed to download lookback GGUF: %s", exc)
        return None


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ContextLookbackEngine:
    """Warm local GPU patch-only lookback engine backed by llama-server."""

    def __init__(
        self,
        repo_id: str = DEFAULT_LOOKBACK_REPO,
        filename: str = DEFAULT_LOOKBACK_GGUF,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self._proc: subprocess.Popen | None = None
        self._port: int | None = None
        self._lock = threading.Lock()
        self.last_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._port is not None

    def load(self, on_status: Callable[[str], None] | None = None) -> bool:
        with self._lock:
            if self.is_loaded:
                return True
            self.last_error = None
            exe = ensure_local_llama_server(on_status=on_status)
            if exe is None:
                self.last_error = "llama-server binary unavailable"
                return False
            gguf = ensure_local_gguf_model(self.repo_id, self.filename, on_status=on_status)
            if gguf is None:
                self.last_error = "lookback GGUF download failed"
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
                "2048",
                "-fa",
                "on",
                "--log-disable",
            ]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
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

            deadline = time.monotonic() + 25.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    self.last_error = f"llama-server exited ({proc.returncode})"
                    return False
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.15)

            if not ready:
                try:
                    proc.terminate()
                except Exception:
                    pass
                self.last_error = "llama-server startup timeout"
                return False

            self._proc = proc
            self._port = port
            return True

    def unload(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._port = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def refine(
        self,
        text: str,
        *,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 2.0,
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

        vocab_line = ""
        if vocabulary:
            cleaned_v = [str(v).strip() for v in vocabulary if str(v).strip()]
            if cleaned_v:
                vocab_line = f"Custom vocabulary: {', '.join(cleaned_v[:40])}\n"

        ctx_line = f"Prior context (read-only reference): {prior_context[-280:]}\n" if prior_context else ""
        user_msg = f"{vocab_line}{ctx_line}Transcript:\n{text}"

        payload = {
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 260,
            "cache_prompt": True,
            "response_format": {"type": "json_object", "schema": _PATCH_SCHEMA},
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = str(data["choices"][0]["message"]["content"])
            parsed = json.loads(content)
            raw_edits = parsed.get("edits") if isinstance(parsed, dict) else []
            if not isinstance(raw_edits, list):
                raw_edits = []
            patched, applied, rejected = validate_and_apply_patches(text, raw_edits, vocabulary=vocabulary)
            return LookbackResult(
                text=patched,
                applied_edits=applied,
                rejected_edits=rejected,
                elapsed_s=time.monotonic() - t0,
                used_llm=True,
            )
        except Exception as exc:
            _LOG.warning("Context lookback inference failed: %s", exc)
            return LookbackResult(
                text=text,
                applied_edits=[],
                rejected_edits=[],
                elapsed_s=time.monotonic() - t0,
                used_llm=False,
            )


class IncrementalLookbackSession:
    """Overlaps GPU context lookback work in the background while the user is still dictating."""

    def __init__(
        self,
        engine: ContextLookbackEngine,
        vocabulary: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self._engine = engine
        self._vocabulary = list(vocabulary or [])
        self._lock = threading.Lock()
        self._queue: list[str] = []
        self._results: dict[str, str] = {}
        self._prior_context: str = ""
        self._stop = False
        self._worker: threading.Thread | None = None

    def submit_chunk(self, clean_chunk: str) -> None:
        if not clean_chunk or not clean_chunk.strip():
            return
        with self._lock:
            if clean_chunk in self._results or clean_chunk in self._queue:
                return
            self._queue.append(clean_chunk)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, name="PTaterLookbackWorker", daemon=True)
                self._worker.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stop or not self._queue:
                    return
                chunk = self._queue.pop(0)
                ctx = self._prior_context
            res = self._engine.refine(chunk, prior_context=ctx, vocabulary=self._vocabulary, timeout_s=1.8)
            with self._lock:
                self._results[chunk] = res.text
                self._prior_context = (ctx + " " + res.text).strip()[-400:]

    def finalize_text(self, cleaned_full_text: str) -> LookbackResult:
        with self._lock:
            self._stop = True
            worker = self._worker
        if worker and worker.is_alive():
            worker.join(timeout=1.0)
        return self._engine.refine(cleaned_full_text, vocabulary=self._vocabulary, timeout_s=2.5)
