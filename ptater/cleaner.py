"""Local Qwen3 Stage 2 verbatim-preserving cleaner with word-diff guardrail."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import re
import threading
import time

from ptater.guardrail import enforce_verbatim_guardrail
from ptater.transcriber import WordSpan, format_pause_annotated_text, split_annotated_chunks

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MARKER_RE = re.compile(r"\[(?:LONG_)?PAUSE\]")

SYSTEM_PROMPT = """You are a strict verbatim transcript copy-editor. Clean the user's dictated text according to these exact rules.

ALLOWED EDITS ONLY:
1. Delete pure verbal fillers: "um", "uh", "uhh", "erm", filler "you know", filler "I mean", and filler "like" ONLY when "like" is empty hesitation filler. NEVER delete "like" when it is a simile, comparison, or verb (such as "acts like", "feels like", "looks like", "something like").
2. Delete accidental immediate word stutters or false-start repeats (such as "I I think", "the the config", "it was it was broken").
3. Restore capitalization, commas, periods, question marks, exclamation marks, and paragraph breaks using [PAUSE] and [LONG_PAUSE] markers as cues.
4. Normal completed sentences MUST end with a period (.), question mark (?), or exclamation mark (!). NEVER end a finished sentence with an ellipsis ("...").
5. A [PAUSE] between two complete sentences becomes a normal period (.) or comma (,), NOT "...".
6. On [LONG_PAUSE], start a new sentence or paragraph break if the thought shifts, and remove ALL [PAUSE] and [LONG_PAUSE] tags from your output.
7. Use "..." ONLY when the speaker trails off mid-thought without finishing the clause before starting something else.
8. Use "—" ONLY when the speaker abruptly cuts themselves off mid-sentence to pivot to a sharp new thought.

STRICTLY FORBIDDEN:
- NEVER summarize, condense, or collapse multiple sentences into fewer sentences.
- NEVER delete intentional reiterations or repeated points made for emphasis.
- NEVER swap words for synonyms, improve vocabulary, or soften tone, anger, or profanity.
- NEVER add words, explanations, greetings, or surrounding quotation marks.
- Output ONLY the cleaned transcript text.

EXAMPLES:
Input: um so it feels like a brick [PAUSE] like uh you know it just freezes the the whole app
Output: It feels like a brick. It just freezes the whole app.

Input: I am furious about this bug [PAUSE] it wastes my time every day [LONG_PAUSE] it completely breaks my workflow
Output: I am furious about this bug. It wastes my time every day.

It completely breaks my workflow.

Input: I was going to check the [PAUSE] actually never mind [PAUSE] open the config file
Output: I was going to check the— actually never mind. Open the config file."""


@dataclass(frozen=True)
class CleanResult:
    text: str
    guardrail_intervened: bool
    guardrail_notes: str
    elapsed_s: float


class Stage2Cleaner:
    """Runs Qwen3-4B-Instruct natively on CUDA bfloat16 with programmatic guardrail protection."""

    def __init__(self, model_name: str = "Qwen/Qwen3-4B-Instruct-2507") -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self.last_used_ts = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                    local_files_only=True,
                ).to(device)
            except Exception:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                ).to(device)
            self._model.eval()

            # Warm CUDA kernels and allocator so the first real dictation has zero cold-start spike.
            try:
                warm_inputs = self._tokenizer(["warmup"], return_tensors="pt").to(self._model.device)
                with torch.inference_mode():
                    self._model.generate(**warm_inputs, max_new_tokens=2, do_sample=False)
            except Exception:
                pass
            self.last_used_ts = time.monotonic()

    def unload(self) -> None:
        with self._lock:
            if self._model is None and self._tokenizer is None:
                return
            self._model = None
            self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _clean_chunk(self, raw_chunk_plain: str, annotated_chunk: str) -> tuple[str, bool, str]:
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": annotated_chunk},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self._model.device)
        input_len = int(inputs["input_ids"].shape[1])
        max_new = max(48, int(len(raw_chunk_plain.split()) * 1.8) + 48)

        with torch.inference_mode():
            try:
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    prompt_lookup_num_tokens=8,
                )
            except TypeError:
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                )

        out_ids = generated[0][input_len:]
        decoded = self._tokenizer.decode(out_ids, skip_special_tokens=True)
        decoded = _THINK_TAG_RE.sub("", decoded)
        decoded = _MARKER_RE.sub("", decoded).strip()

        guarded = enforce_verbatim_guardrail(raw_chunk_plain, decoded)
        return guarded.text, guarded.intervened, guarded.notes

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

        if words:
            annotated = format_pause_annotated_text(words, pause_s=pause_s, long_pause_s=long_pause_s)
        else:
            annotated = raw_text.strip()

        chunks = split_annotated_chunks(annotated, max_words=420)
        if not chunks:
            chunks = [annotated]

        if self._model is None:
            self.load()

        cleaned_parts: list[str] = []
        any_intervened = False
        all_notes: list[str] = []

        with self._lock:
            self.last_used_ts = time.monotonic()
            for annotated_chunk in chunks:
                raw_plain = _MARKER_RE.sub("", annotated_chunk)
                raw_plain = re.sub(r"\s+", " ", raw_plain).strip()
                cleaned_chunk, intervened, notes = self._clean_chunk(raw_plain, annotated_chunk)
                cleaned_parts.append(cleaned_chunk)
                if intervened:
                    any_intervened = True
                if notes:
                    all_notes.append(notes)
            self.last_used_ts = time.monotonic()

        final_text = "\n\n".join(part for part in cleaned_parts if part)
        return CleanResult(
            text=final_text,
            guardrail_intervened=any_intervened,
            guardrail_notes="; ".join(all_notes),
            elapsed_s=time.monotonic() - t0,
        )
