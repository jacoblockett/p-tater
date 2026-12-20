"""Unified GPU full-context cleanup pipeline and low-latency rolling session."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable

from ptater.cleaner import CleanResult, PurposeBuiltCleaner
from ptater.cleanup.llama_server import (
    DEFAULT_LOOKBACK_GGUF,
    DEFAULT_LOOKBACK_REPO,
    DEFAULT_SPEC_TYPE,
    LlamaCompletionStats,
    _LlamaBackedEngine,
    ensure_local_gguf_model,
    ensure_local_llama_server,
    get_llm_bin_dir,
)
from ptater.cleanup.prompts import (
    CLEANUP_SYSTEM_PROMPT,
    GLOSSARY_EXTRACT_SYSTEM_PROMPT,
    RECONCILE_SYSTEM_PROMPT,
    _EXPLICIT_SPELLING_RE,
    _FAST_PATH_CUE_RE,
    _GLOSSARY_EXTRACT_SCHEMA,
    _GLOSSARY_LEARN_CUE_RE,
    _RECONCILE_FEWSHOT_A1,
    _RECONCILE_FEWSHOT_A2,
    _RECONCILE_FEWSHOT_U1,
    _RECONCILE_FEWSHOT_U2,
    _RECONCILE_SCHEMA,
    _RETRACTION_CUE_RE,
    build_annotated_transcript,
    chunk_text_for_full_context,
    format_cleanup_user_message,
)
from ptater.cleanup.verifier import (
    LookbackResult,
    VerificationResult,
    _GLUE_WORDS,
    _LEAKED_PAUSE_RE,
    _NON_ALNUM_RE,
    _PROFANITY_ROOTS,
    _THINK_BLOCK_RE,
    _extract_session_proper_terms,
    _is_tech_style_term,
    _parse_reconcile_edits_json,
    is_soft_boundary_only,
    validate_and_apply_reconcile_patches,
    verify_cleaned_transcript,
)
from ptater.phonetic import retrieve_phonetic_candidates
from ptater.transcriber import words_to_plain_text
from ptater.vram_guard import GpuCleanupTier, detect_gpu_cleanup_tier

_LOG = logging.getLogger("ptater")
_SEAM_PUNCT_STRIP = ".,;:!?\"'()"
_ABBREV_ENDS: frozenset[str] = frozenset(
    {"etc.", "e.g.", "i.e.", "vs.", "mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "st.", "prof."}
)
# WHY: Words that cannot cleanly end a rolling cleanup block without severing a
# clause or noun phrase mid-thought (seen in ID 116: "access to. Some..." and
# "able to. do that...").
_HANGING_END_WORDS: frozenset[str] = frozenset(
    {
        "to", "be", "of", "in", "for", "with", "on", "at", "by", "from", "into",
        "that", "which", "who", "whom", "whose", "where", "when",
        "and", "or", "but", "so", "if", "as", "than",
        "the", "a", "an", "my", "your", "our", "their", "this", "these", "those",
        "is", "are", "was", "were", "have", "has", "had",
        "will", "would", "can", "could", "should", "not", "just", "very",
    }
)


@dataclass
class CleanupTelemetry:
    """Per-dictation timing and llama-server token statistics."""

    llama_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    predicted_tokens: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    retries: int = 0
    rolling_blocks: int = 0
    rolling_join_ms: float = 0.0
    tail_words: int = 0
    cleanup_tail_ms: float = 0.0
    reconcile_ran: bool = False
    reconcile_reason: str = ""
    reconcile_ms: float = 0.0
    total_ms: float = 0.0
    fast_flags: bool = False

    def add_stats(self, stats: LlamaCompletionStats) -> None:
        self.llama_calls += 1
        self.prompt_tokens += int(stats.prompt_n)
        self.cached_tokens += int(stats.cache_n)
        self.predicted_tokens += int(stats.predicted_n)
        self.prompt_ms += float(stats.prompt_ms)
        self.predicted_ms += float(stats.predicted_ms)

    @property
    def tok_per_s(self) -> float:
        if self.predicted_tokens <= 0 or self.predicted_ms <= 0.0:
            return 0.0
        return self.predicted_tokens / (self.predicted_ms / 1000.0)


def _norm_word_token(w: Any) -> str:
    return re.sub(r"\s+", "", str(getattr(w, "text", "") or "").strip().lower())


def _join_cleaned_blocks(chunks: list[str]) -> str:
    """Join adjacent cleaned blocks while collapsing an identical single-word seam duplicate."""
    cleaned = [c.strip() for c in chunks if c and c.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    out_parts = [cleaned[0]]
    for part in cleaned[1:]:
        prev_words = out_parts[-1].split()
        next_words = part.split()
        if prev_words and next_words:
            last_norm = _NON_ALNUM_RE.sub("", prev_words[-1].strip(_SEAM_PUNCT_STRIP).lower())
            first_norm = _NON_ALNUM_RE.sub("", next_words[0].strip(_SEAM_PUNCT_STRIP).lower())
            if last_norm and last_norm == first_norm and len(next_words) > 1:
                next_rest = " ".join(next_words[1:])
                if prev_words[-1].endswith((".", "?", "!")) and next_rest[:1].islower():
                    next_rest = next_rest[0].upper() + next_rest[1:]
                part = next_rest
        out_parts.append(part)
    return " ".join(out_parts).strip()


def _sync_cross_block_terms(
    chunks: list[str],
    session_terms: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Deterministically propagate canonical tech-style term casing into earlier blocks."""
    if len(chunks) < 2 or not session_terms:
        return chunks
    canon_terms: list[str] = []
    seen: set[str] = set()
    for raw_term in session_terms:
        term = str(raw_term or "").strip()
        if not term or len(term) < 3 or not _is_tech_style_term(term):
            continue
        key = term.lower()
        if key not in seen:
            seen.add(key)
            canon_terms.append(term)
    if not canon_terms:
        return chunks

    patterns = [
        (re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE), term)
        for term in canon_terms
    ]
    out: list[str] = []
    for ch in chunks[:-1]:
        updated = ch
        for pat, canonical in patterns:
            updated = pat.sub(canonical, updated)
        out.append(updated)
    out.append(chunks[-1])
    return out


def _has_broken_seam(chunks: list[str]) -> bool:
    """Detect severed mid-sentence seams across adjacent rolling cleanup blocks."""
    for i in range(len(chunks) - 1):
        left = (chunks[i] or "").strip()
        right = (chunks[i + 1] or "").strip()
        if not left or not right:
            continue
        left_tok = left.split()[-1]
        left_core = _NON_ALNUM_RE.sub("", left_tok.lower())
        if left_tok.endswith(".") and left_core in _HANGING_END_WORDS:
            return True
        if right[0].islower():
            return True
    return False


def _reconcile_reason(
    raw_text: str,
    cleaned_chunks: list[str],
    phonetic_candidates: list[Any] | tuple[Any, ...] | None,
    session_terms: list[str] | tuple[str, ...] | None,
) -> str:
    """Decide whether a full-document LLM reconcile pass is warranted.

    WHY: Skipping global reconcile on clean multi-block transcripts saves ~3.5s on Stop
    without losing quality. We still run it whenever a real cross-block signal exists:
    explicit letter-by-letter spelling, a retraction near the start of a later block,
    or a severed mid-sentence seam detected across adjacent blocks.
    """
    del phonetic_candidates, session_terms
    if len(cleaned_chunks) < 2:
        return ""
    if _EXPLICIT_SPELLING_RE.search(raw_text or ""):
        return "spelling_cue"
    for ch in cleaned_chunks[1:]:
        head = " ".join(ch.split()[:25])
        if _RETRACTION_CUE_RE.search(head):
            return "cross_block_retraction"
    if _has_broken_seam(cleaned_chunks):
        return "broken_seam"
    return ""


class FullContextCleanerEngine(_LlamaBackedEngine):
    """Single-brain full-context cleanup engine running over llama-server."""

    def __init__(
        self,
        repo_id: str = DEFAULT_LOOKBACK_REPO,
        filename: str = DEFAULT_LOOKBACK_GGUF,
        *,
        ctx_size: int = 4096,
        backend: str = "cuda",
        spec_type: str = DEFAULT_SPEC_TYPE,
    ) -> None:
        super().__init__(
            repo_id,
            filename,
            ctx_size=ctx_size,
            backend=backend,
            spec_type=spec_type,
        )

    @classmethod
    def from_tier(cls, tier: GpuCleanupTier) -> FullContextCleanerEngine:
        return cls(
            repo_id=tier.repo_id or DEFAULT_LOOKBACK_REPO,
            filename=tier.filename or DEFAULT_LOOKBACK_GGUF,
            ctx_size=tier.ctx_size or 4096,
            backend=tier.backend if tier.backend in ("cuda", "vulkan") else "cuda",
        )

    def _assistant_prefix(self) -> str:
        return "<think>\n\n</think>\n\n" if "qwen3" in (self.filename or "").lower() else ""

    def _build_prompt(self, user_msg: str, *, extra_instruction: str = "") -> str:
        sys_prompt = CLEANUP_SYSTEM_PROMPT
        if extra_instruction and extra_instruction.strip():
            sys_prompt = f"{CLEANUP_SYSTEM_PROMPT}\n\n{extra_instruction.strip()}"
        return (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{self._assistant_prefix()}"
        )

    def _build_reconcile_prompt(self, user_msg: str) -> str:
        ap = self._assistant_prefix()
        return (
            f"<|im_start|>system\n{RECONCILE_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{_RECONCILE_FEWSHOT_U1}<|im_end|>\n"
            f"<|im_start|>assistant\n{ap}{_RECONCILE_FEWSHOT_A1}<|im_end|>\n"
            f"<|im_start|>user\n{_RECONCILE_FEWSHOT_U2}<|im_end|>\n"
            f"<|im_start|>assistant\n{ap}{_RECONCILE_FEWSHOT_A2}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{ap}"
        )

    def extract_glossary_candidates(
        self,
        raw_text: str,
        cleaned_text: str,
        *,
        context: Any | None = None,
        timeout_s: float = 10.0,
    ) -> list[tuple[str, str]]:
        """Extract newly spelled or explicitly clarified niche proper terms with short context hints."""
        if not raw_text or not _GLOSSARY_LEARN_CUE_RE.search(raw_text) or not self.is_loaded:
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
        prompt = (
            f"<|im_start|>system\n{GLOSSARY_EXTRACT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{self._assistant_prefix()}"
        )
        payload = {
            "prompt": prompt,
            "temperature": 0.0,
            "repeat_penalty": 1.08,
            "n_predict": 200,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "cache_prompt": True,
            "json_schema": _GLOSSARY_EXTRACT_SCHEMA,
        }
        try:
            res = self._server.post_completion(payload, timeout_s=timeout_s)
            content = _THINK_BLOCK_RE.sub("", res.content).strip()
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

    def _clean_chunk(
        self,
        annotated_chunk: str,
        *,
        context: Any | None = None,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 25.0,
        extra_instruction: str = "",
        domain_topic: str = "",
        domain_terms: list[str] | tuple[str, ...] | None = None,
        phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
        telemetry: CleanupTelemetry | None = None,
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
        payload = {
            "prompt": prompt,
            "temperature": 0.0,
            "n_predict": min(2200, max(96, int(in_words * 1.45) + 48)),
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "cache_prompt": True,
        }
        res = self._server.post_completion(payload, timeout_s=timeout_s)
        if telemetry is not None:
            telemetry.add_stats(res.stats)
        return _THINK_BLOCK_RE.sub("", res.content).strip()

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
        telemetry: CleanupTelemetry | None = None,
    ) -> LookbackResult:
        """Run one targeted JSON-patch reconciliation pass over an assembled transcript."""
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

        user_msg = format_cleanup_user_message(
            assembled_text,
            context=context,
            vocabulary=vocabulary,
            domain_topic=domain_topic,
            domain_terms=domain_terms,
            phonetic_candidates=phonetic_candidates,
        )
        prompt = self._build_reconcile_prompt(user_msg)
        payload = {
            "prompt": prompt,
            "temperature": 0.0,
            "repeat_penalty": 1.12,
            "n_predict": 256,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "cache_prompt": True,
            "json_schema": _RECONCILE_SCHEMA,
        }
        try:
            res = self._server.post_completion(payload, timeout_s=timeout_s)
            if telemetry is not None:
                telemetry.add_stats(res.stats)
            content = _THINK_BLOCK_RE.sub("", res.content).strip()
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

    def clean(
        self,
        annotated_text: str,
        *,
        context: Any | None = None,
        prior_context: str = "",
        vocabulary: list[str] | tuple[str, ...] | None = None,
        timeout_s: float = 25.0,
        extra_instruction: str = "",
        domain_topic: str = "",
        domain_terms: list[str] | tuple[str, ...] | None = None,
        phonetic_candidates: list[Any] | tuple[Any, ...] | None = None,
        telemetry: CleanupTelemetry | None = None,
    ) -> str:
        """Clean a pause-annotated transcript, chunking only above ~240 to 280 words."""
        if not annotated_text or not annotated_text.strip():
            return ""
        if not self.is_loaded and not self.load():
            raise RuntimeError(self.last_error or "Cleanup LLM unavailable")

        target_words = 240 if self._server.ctx_size <= 3072 else 280
        chunks = chunk_text_for_full_context(annotated_text, target_words=target_words)
        if not chunks:
            return ""
        out_parts: list[str] = []
        prior_ctx = prior_context
        for ch in chunks:
            cleaned_ch = self._clean_chunk(
                ch,
                context=context,
                prior_context=prior_ctx,
                vocabulary=vocabulary,
                timeout_s=timeout_s,
                extra_instruction=extra_instruction,
                domain_topic=domain_topic,
                domain_terms=domain_terms,
                phonetic_candidates=phonetic_candidates,
                telemetry=telemetry,
            )
            if cleaned_ch:
                out_parts.append(cleaned_ch)
                prior_ctx = cleaned_ch[-250:]
        return " ".join(out_parts).strip()


def _retry_instruction_for_notes(notes: list[str], *, strict_full: bool) -> str:
    if "punctuation_collapse" in notes:
        return "IMPORTANT: Restore full natural commas, periods, and question marks throughout."
    if "dropped_clause" in notes:
        return "IMPORTANT: Do not drop any distinct point, clause, or side remark unless explicitly retracted."
    if "profanity_censored" in notes:
        return "IMPORTANT: Keep every original word, detail, and profanity intact while restoring full punctuation."
    if any(n.startswith("ungrounded_term:") for n in notes):
        return "IMPORTANT: Do not introduce ungrounded acronyms or words that do not sound like the spoken input."
    frag_note = next((n for n in notes if n.startswith("broken_fragment:")), None)
    if frag_note is not None:
        excerpt = frag_note.split(":", 1)[1].strip()
        return (
            f"IMPORTANT: Fix the sentence fragment near '{excerpt}' by merging it with its neighboring "
            "sentence using commas instead of a period. Every sentence must be a complete grammatical thought."
        )
    run_on_note = next((n for n in notes if n.startswith("run_on_clause:")), None)
    if run_on_note is not None:
        excerpt = run_on_note.split(":", 1)[1].strip()
        return (
            f"IMPORTANT: Split distinct independent sentences with periods or add proper punctuation "
            f"to fix the run-on near '{excerpt}' while keeping every original word."
        )
    if strict_full:
        return "IMPORTANT: Keep every original word, detail, and profanity intact while restoring full punctuation."
    return ""


def clean_and_verify_transcript(
    engine: FullContextCleanerEngine,
    raw_text: str,
    *,
    words: list[Any] | None = None,
    context: Any | None = None,
    prior_context: str = "",
    vocabulary: list[str] | tuple[str, ...] | None = None,
    extra_terms: list[str] | tuple[str, ...] | None = None,
    retry_all_failures: bool = False,
    telemetry: CleanupTelemetry | None = None,
    audio_slice_fn: Callable[[float, float], Any] | None = None,
    nlp: Any | None = None,
) -> VerificationResult | None:
    """Shared LLM clean, verify, and single-retry helper for both final and rolling paths."""
    raw_clean = (raw_text or "").strip()
    if not raw_clean:
        return VerificationResult(ok=True, text="", notes=[], drift_ratio=0.0)

    annotated = build_annotated_transcript(raw_clean, words=words, audio_slice_fn=audio_slice_fn)
    phonetic_cands = retrieve_phonetic_candidates(
        raw_clean,
        words=words,
        vocabulary=vocabulary,
        context=context,
        extra_terms=extra_terms,
    )

    def _call_engine(extra_inst: str = "") -> str:
        kw: dict[str, Any] = {
            "context": context,
            "vocabulary": vocabulary,
        }
        if prior_context:
            kw["prior_context"] = prior_context
        if extra_inst:
            kw["extra_instruction"] = extra_inst
        if phonetic_cands:
            kw["phonetic_candidates"] = phonetic_cands
        if telemetry is not None:
            kw["telemetry"] = telemetry
        try:
            return engine.clean(annotated, **kw)
        except TypeError:
            # Support minimal fakes in unit tests that omit optional kwargs.
            minimal_kw: dict[str, Any] = {"context": context, "vocabulary": vocabulary}
            if prior_context:
                minimal_kw["prior_context"] = prior_context
            return engine.clean(annotated, **minimal_kw)

    try:
        llm_out = _call_engine()
    except Exception as exc:
        _LOG.warning("Cleanup LLM call failed: %s", exc)
        return None

    ver = verify_cleaned_transcript(
        raw_clean,
        llm_out,
        context=context,
        vocabulary=vocabulary,
        phonetic_candidates=phonetic_cands,
        nlp=nlp,
    )
    if not ver.ok:
        soft_pass1 = ver if is_soft_boundary_only(ver.notes) else None
        should_retry = retry_all_failures or any(
            n in ("punctuation_collapse", "dropped_clause", "profanity_censored")
            or n.startswith("ungrounded_term:")
            or n.startswith("broken_fragment:")
            or n.startswith("run_on_clause:")
            for n in ver.notes
        )
        extra_msg = _retry_instruction_for_notes(ver.notes, strict_full=retry_all_failures) if should_retry else ""
        if should_retry and extra_msg:
            _LOG.info("Retrying cleanup once after %s", ";".join(ver.notes))
            if telemetry is not None:
                telemetry.retries += 1
            try:
                retry_out = _call_engine(extra_inst=extra_msg)
                ver = verify_cleaned_transcript(
                    raw_clean,
                    retry_out,
                    context=context,
                    vocabulary=vocabulary,
                    phonetic_candidates=phonetic_cands,
                    nlp=nlp,
                )
            except Exception as exc:
                _LOG.warning("Cleanup retry failed: %s", exc)
        if not ver.ok and is_soft_boundary_only(ver.notes):
            if soft_pass1 is not None:
                chosen = ver if len(ver.notes) <= len(soft_pass1.notes) else soft_pass1
                return VerificationResult(ok=True, text=chosen.text, notes=[], drift_ratio=chosen.drift_ratio)
            return VerificationResult(ok=True, text=ver.text, notes=[], drift_ratio=ver.drift_ratio)
        if not ver.ok and soft_pass1 is not None:
            return VerificationResult(ok=True, text=soft_pass1.text, notes=[], drift_ratio=soft_pass1.drift_ratio)
    return ver


class CleanupPipeline:
    """Unified tiered full-context LLM cleanup pipeline with verification and spaCy fallback."""

    def __init__(
        self,
        spacy_cleaner: PurposeBuiltCleaner,
        *,
        engine: FullContextCleanerEngine | None = None,
        tier: GpuCleanupTier | None = None,
    ) -> None:
        self._spacy = spacy_cleaner
        self._tier: GpuCleanupTier = tier if tier is not None else detect_gpu_cleanup_tier()
        if engine is not None:
            self._engine: FullContextCleanerEngine | None = engine
        elif self._tier.tier != "cpu":
            self._engine = FullContextCleanerEngine.from_tier(self._tier)
        else:
            self._engine = None

        self._lock = threading.Lock()
        self._gen = 0
        self._engine_thread: threading.Thread | None = None
        self._hw_eligible: bool | None = None
        self._last_used_ts = 0.0
        self.last_telemetry: CleanupTelemetry | None = None

    @property
    def tier_info(self) -> GpuCleanupTier:
        return self._tier

    @property
    def last_used_ts(self) -> float:
        vals = [self._last_used_ts]
        if self._engine is not None:
            vals.append(float(getattr(self._engine, "last_used_ts", 0.0) or 0.0))
        return max(vals)

    @property
    def is_loaded(self) -> bool:
        return bool(self._engine is not None and self._engine.is_loaded)

    def is_hardware_eligible(self) -> bool:
        if self._hw_eligible is not None:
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
        if self._engine is not None:
            self._engine.unload()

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
        audio_slice_fn: Callable[[float, float], Any] | None = None,
    ) -> CleanResult:
        t0 = time.monotonic()
        telemetry = CleanupTelemetry(
            tail_words=len(raw_text.split()) if raw_text else 0,
            fast_flags=bool(getattr(self._engine, "fast_flags_active", False)),
        )
        self.last_telemetry = telemetry

        if not raw_text or not raw_text.strip():
            return CleanResult(text="", guardrail_intervened=False, guardrail_notes="", elapsed_s=0.0)

        if not use_gpu or self._engine is None:
            res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            telemetry.total_ms = (time.monotonic() - t0) * 1000.0
            return res

        if self.is_short_fast_path(raw_text) and not self._engine.is_loaded:
            res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            self._last_used_ts = time.monotonic()
            telemetry.total_ms = (time.monotonic() - t0) * 1000.0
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
            telemetry.total_ms = (time.monotonic() - t0) * 1000.0
            return CleanResult(
                text=spacy_res.text,
                guardrail_intervened=True,
                guardrail_notes="llm_unavailable_spacy",
                elapsed_s=time.monotonic() - t0,
            )

        telemetry.fast_flags = bool(getattr(self._engine, "fast_flags_active", False))
        t_clean = time.monotonic()
        ver = clean_and_verify_transcript(
            self._engine,
            raw_text,
            words=words,
            context=context,
            vocabulary=vocabulary,
            retry_all_failures=False,
            telemetry=telemetry,
            audio_slice_fn=audio_slice_fn,
            nlp=getattr(self._spacy, "_nlp", None),
        )
        telemetry.cleanup_tail_ms = (time.monotonic() - t_clean) * 1000.0
        self._last_used_ts = time.monotonic()

        if ver is None:
            spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            telemetry.total_ms = (time.monotonic() - t0) * 1000.0
            return CleanResult(
                text=spacy_res.text,
                guardrail_intervened=True,
                guardrail_notes="llm_error_spacy",
                elapsed_s=time.monotonic() - t0,
            )

        if not ver.ok:
            _LOG.warning("Cleanup verifier rejected LLM output (%s); falling back to spaCy", ";".join(ver.notes))
            spacy_res = self._spacy.clean(raw_text, words=words, pause_s=pause_s, long_pause_s=long_pause_s)
            telemetry.total_ms = (time.monotonic() - t0) * 1000.0
            return CleanResult(
                text=spacy_res.text,
                guardrail_intervened=True,
                guardrail_notes=";".join(ver.notes),
                elapsed_s=time.monotonic() - t0,
            )

        telemetry.total_ms = (time.monotonic() - t0) * 1000.0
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
        if self._engine is None or not self._engine.is_loaded:
            return []
        extractor = getattr(self._engine, "extract_glossary_candidates", None)
        if not callable(extractor):
            return []
        try:
            return list(extractor(raw_text, cleaned_text, context=context))
        except Exception as exc:
            _LOG.warning("Glossary learning skipped: %s", exc)
            return []


def _is_sentence_end_token(text: str) -> bool:
    stripped = (text or "").strip().rstrip("\"'”’)")
    if not stripped or not stripped.endswith((".", "?", "!")):
        return False
    return stripped.lower() not in _ABBREV_ENDS


def _choose_block_end(
    words: list[Any],
    start_idx: int,
    settled_end_idx: int,
    min_words: int,
    max_words: int,
) -> int | None:
    """Pick a cohesive rolling block end that avoids mid-sentence cuts.

    WHY: Shrinking blocks or cutting on a 0.55s thinking pause severed sentences across
    seams (e.g., "access to. Some..." and "able to. do that...") and starved the LLM of
    surrounding context. Priority order:
      1. Completed sentence ending in ./?//! (non-abbreviation) WITH pause >= 0.45s.
      2. Completed sentence ending in ./?//! (non-abbreviation) regardless of pause.
      3. Only when no sentence punctuation exists in window: long pause >= 1.2s NOT
         ending on a hanging preposition, conjunction, article, or auxiliary.
      4. Hard safety cap at max_words + 40, nudged back up to 15 words to avoid
         ending on a hanging word. Otherwise wait for a clean sentence boundary.
    """
    available = settled_end_idx - start_idx
    if available < min_words:
        return None
    low = start_idx + min_words
    high = min(settled_end_idx, start_idx + max_words)

    for k in range(high, low - 1, -1):
        if k <= 0 or k >= len(words):
            continue
        prev_txt = str(getattr(words[k - 1], "text", "") or "")
        if not _is_sentence_end_token(prev_txt):
            continue
        prev_end = float(getattr(words[k - 1], "end_s", 0.0) or 0.0)
        cur_start = float(getattr(words[k], "start_s", prev_end) or prev_end)
        if (cur_start - prev_end) >= 0.45:
            return k

    for k in range(high, low - 1, -1):
        if k <= 0 or k > len(words):
            continue
        prev_txt = str(getattr(words[k - 1], "text", "") or "")
        if _is_sentence_end_token(prev_txt):
            return k

    for k in range(high, low - 1, -1):
        if k <= 0 or k >= len(words):
            continue
        prev_txt = str(getattr(words[k - 1], "text", "") or "").rstrip()
        prev_core = _NON_ALNUM_RE.sub("", prev_txt.lower())
        if prev_core in _HANGING_END_WORDS:
            continue
        prev_end = float(getattr(words[k - 1], "end_s", 0.0) or 0.0)
        cur_start = float(getattr(words[k], "start_s", prev_end) or prev_end)
        if (cur_start - prev_end) >= 1.2:
            return k

    if available >= max_words + 40:
        cut = high
        floor = max(low, cut - 15)
        for k in range(cut, floor - 1, -1):
            prev_txt = str(getattr(words[k - 1], "text", "") or "").rstrip()
            prev_core = _NON_ALNUM_RE.sub("", prev_txt.lower())
            if prev_core not in _HANGING_END_WORDS:
                return k
        return cut
    return None


class RollingCleanupSession:
    """Cleans settled transcript blocks in background behind an 18s trail, with conditional reconcile on stop."""

    # WHY: 18s trail absorbs ASR overlap stitching and immediate self-corrections while
    # keeping the final Stop tail much smaller than v1.3.1's 45s trail.
    SETTLED_TRAIL_S = 18.0
    # WHY: Restored near v1.3.1's 200-280 words. 75-135 word blocks fragmented 90s-5m
    # recordings into 3x-5x more tiny chunks, losing topic thread, dropping clauses, and
    # multiplying seams. Dictations under ~200 words now stay single-pass with zero seams.
    MIN_BLOCK_WORDS = 180
    MAX_BLOCK_WORDS = 260

    def __init__(
        self,
        pipeline: CleanupPipeline,
        *,
        context: Any | None = None,
        vocabulary: list[str] | tuple[str, ...] | None = None,
        use_gpu: bool = True,
        audio_slice_fn: Callable[[float, float], Any] | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._context = context
        self._vocabulary = vocabulary
        self._use_gpu = bool(use_gpu)
        self._audio_slice_fn = audio_slice_fn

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
        self._telemetry = CleanupTelemetry()
        self.last_telemetry: CleanupTelemetry | None = None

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
        if self._cancel_event.is_set() or not self._use_gpu or self._pipeline._engine is None:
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
        telemetry: CleanupTelemetry | None = None,
        audio_slice_fn: Callable[[float, float], Any] | None = None,
    ) -> VerificationResult | None:
        engine = self._pipeline._engine
        if engine is None:
            return None
        raw_slice = words_to_plain_text(slice_words)
        if not raw_slice.strip():
            return VerificationResult(ok=True, text="", notes=[], drift_ratio=0.0)
        return clean_and_verify_transcript(
            engine,
            raw_slice,
            words=slice_words,
            context=context,
            prior_context=prior_context,
            vocabulary=vocabulary,
            extra_terms=extra_terms,
            retry_all_failures=True,
            telemetry=telemetry,
            audio_slice_fn=audio_slice_fn if audio_slice_fn is not None else self._audio_slice_fn,
            nlp=getattr(self._pipeline._spacy, "_nlp", None),
        )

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
                    telemetry=self._telemetry,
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
                    raw_slice = words_to_plain_text(slice_words)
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
        force_reconcile: bool | None = None,
        audio_slice_fn: Callable[[float, float], Any] | None = None,
    ) -> CleanResult:
        t0 = time.monotonic()
        with self._lock:
            self._finalized = True
            worker = self._worker
            eff_ctx = context if context is not None else self._context
            eff_vocab = vocabulary if vocabulary is not None else self._vocabulary

        t_join = time.monotonic()
        if worker is not None and worker.is_alive():
            worker.join(timeout=30.0)
        rolling_join_ms = (time.monotonic() - t_join) * 1000.0

        with self._lock:
            aborted = self._aborted
            prefix_tokens = list(self._cleaned_prefix_tokens)
            cleaned_chunks = list(self._cleaned_chunks)
            spacy_block_fallbacks = self._spacy_block_fallbacks
            d_topic = self._domain_topic
            d_terms = list(self._domain_terms)
            telemetry = self._telemetry

        telemetry.rolling_join_ms = rolling_join_ms
        telemetry.rolling_blocks = len(cleaned_chunks)
        engine = self._pipeline._engine
        telemetry.fast_flags = bool(getattr(engine, "fast_flags_active", False))

        can_use_rolling = (
            bool(use_gpu)
            and self._use_gpu
            and not self._cancel_event.is_set()
            and not aborted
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
            res = self._pipeline.clean_final(
                raw_text,
                words=words,
                pause_s=pause_s,
                long_pause_s=long_pause_s,
                use_gpu=use_gpu,
                context=eff_ctx,
                vocabulary=eff_vocab,
                audio_slice_fn=audio_slice_fn if audio_slice_fn is not None else self._audio_slice_fn,
            )
            self.last_telemetry = self._pipeline.last_telemetry
            return res

        notes: list[str] = [f"tier:{self._pipeline.tier_info.tier}", f"rolling:{len(cleaned_chunks)}"]
        if spacy_block_fallbacks > 0:
            notes.append(f"rolling_block_spacy:{spacy_block_fallbacks}")

        tail_words = words[len(prefix_tokens) :]
        telemetry.tail_words = len(tail_words)
        t_tail = time.monotonic()
        if tail_words:
            prior_ctx = cleaned_chunks[-1][-250:] if cleaned_chunks else ""
            tail_ver = self._clean_verified_slice(
                tail_words,
                context=eff_ctx,
                prior_context=prior_ctx,
                vocabulary=eff_vocab,
                extra_terms=d_terms,
                telemetry=telemetry,
                audio_slice_fn=audio_slice_fn,
            )
            if tail_ver is not None and tail_ver.ok:
                tail_clean = tail_ver.text.strip()
                if tail_clean:
                    cleaned_chunks.append(tail_clean)
                    seen_t = {t.lower() for t in d_terms}
                    for t in _extract_session_proper_terms(tail_clean):
                        if t.lower() not in seen_t and len(d_terms) < 35:
                            seen_t.add(t.lower())
                            d_terms.append(t)
            else:
                tail_raw = words_to_plain_text(tail_words)
                spacy_tail = self._pipeline._spacy.clean(
                    tail_raw, words=tail_words, pause_s=pause_s, long_pause_s=long_pause_s
                )
                if spacy_tail.text.strip():
                    cleaned_chunks.append(spacy_tail.text.strip())
                notes.append("rolling_tail_spacy")
        telemetry.cleanup_tail_ms = (time.monotonic() - t_tail) * 1000.0

        cleaned_chunks = _sync_cross_block_terms(cleaned_chunks, d_terms)
        assembled = _join_cleaned_blocks(cleaned_chunks)
        rec_cands = retrieve_phonetic_candidates(
            raw_text,
            words=words,
            vocabulary=eff_vocab,
            context=eff_ctx,
            extra_terms=d_terms,
            max_candidates=8,
        )

        if force_reconcile is True:
            rec_reason = "forced"
        elif force_reconcile is False:
            rec_reason = ""
        else:
            rec_reason = _reconcile_reason(raw_text, cleaned_chunks, rec_cands, d_terms)

        guardrail_hit = spacy_block_fallbacks > 0 or ("rolling_tail_spacy" in notes)
        final_text = assembled
        if rec_reason:
            telemetry.reconcile_ran = True
            telemetry.reconcile_reason = rec_reason
            t_rec = time.monotonic()
            try:
                reconcile_res = engine.reconcile(
                    assembled,
                    context=eff_ctx,
                    vocabulary=eff_vocab,
                    domain_topic=d_topic,
                    domain_terms=d_terms,
                    phonetic_candidates=rec_cands,
                    telemetry=telemetry,
                )
            except TypeError:
                reconcile_res = engine.reconcile(
                    assembled,
                    context=eff_ctx,
                    vocabulary=eff_vocab,
                )
            telemetry.reconcile_ms = (time.monotonic() - t_rec) * 1000.0
            final_text = reconcile_res.text
            if reconcile_res.applied_edits:
                notes.append(f"reconcile:{len(reconcile_res.applied_edits)}")
            if reconcile_res.rejected_edits:
                guardrail_hit = True
                notes.append(f"reconcile_rejected:{len(reconcile_res.rejected_edits)}")
        else:
            telemetry.reconcile_ran = False
            telemetry.reconcile_reason = ""
            notes.append("reconcile:skip")

        telemetry.total_ms = (time.monotonic() - t0) * 1000.0
        self.last_telemetry = telemetry
        self._pipeline.last_telemetry = telemetry
        self._pipeline._last_used_ts = time.monotonic()
        return CleanResult(
            text=final_text,
            guardrail_intervened=guardrail_hit,
            guardrail_notes=";".join(notes),
            elapsed_s=time.monotonic() - t0,
        )


TwoStageCleanupPipeline = CleanupPipeline
ContextCleanupPipeline = CleanupPipeline
