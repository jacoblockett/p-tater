"""Streaming faster-whisper transcription engine and pause annotator."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import gc
import logging
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Callable

import numpy as np

from ptater.audio import AudioRecorder, SAMPLE_RATE
from ptater.config import get_app_data_dir
from ptater.cuda_env import configure_cuda_dlls, ensure_cuda_runtime

_LOG = logging.getLogger("ptater")
_REQUIRED_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")
_ALLOW_MODEL_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]
_PARAKEET_MODEL_FILES = (
    "encoder-model.int8.onnx",
    "decoder_joint-model.int8.onnx",
    "nemo128.onnx",
    "vocab.txt",
    "config.json",
)
_PARAKEET_ALLOW_PATTERNS = ["*.json", "*.txt", "*int8*", "nemo128.onnx"]
_PARAKEET_FP16_MODEL_FILES = (
    "encoder-model.fp16.onnx",
    "decoder_joint-model.fp16.onnx",
    "nemo128.onnx",
    "vocab.txt",
    "config.json",
)
_PARAKEET_FP16_ALLOW_PATTERNS = ["*.json", "*.txt", "*fp16*", "nemo128.onnx"]


@dataclass(frozen=True)
class WordSpan:
    text: str
    start_s: float
    end_s: float
    attach_prev: bool = False


def format_pause_annotated_text(
    words: list[WordSpan],
    pause_s: float = 0.85,
    long_pause_s: float = 1.8,
) -> str:
    """Join words while inserting [PAUSE] and [LONG_PAUSE] markers from word timestamps."""
    parts: list[str] = []
    prev_end: float | None = None

    for w in words:
        token = w.text.strip()
        if not token:
            continue
        if prev_end is not None:
            gap = w.start_s - prev_end
            if gap >= long_pause_s:
                parts.append("[LONG_PAUSE]")
            elif gap >= pause_s:
                parts.append("[PAUSE]")
        parts.append(token)
        prev_end = max(prev_end or 0.0, w.end_s)

    return " ".join(parts)


def words_to_plain_text(words: list[WordSpan]) -> str:
    parts: list[str] = []
    for w in words:
        tok = w.text.strip()
        if not tok:
            continue
        if w.attach_prev and parts:
            parts[-1] = parts[-1] + tok
        else:
            parts.append(tok)
    return " ".join(parts)


def split_annotated_chunks(annotated_text: str, max_words: int = 420) -> list[str]:
    """Split pause-annotated text into chunks at pause boundaries without truncating."""
    tokens = annotated_text.split()
    if not tokens:
        return []

    def word_count(tok_list: list[str]) -> int:
        return sum(1 for t in tok_list if t not in ("[PAUSE]", "[LONG_PAUSE]"))

    chunks: list[str] = []
    current: list[str] = []
    last_long_break_idx: int | None = None
    last_pause_break_idx: int | None = None

    for tok in tokens:
        current.append(tok)
        if tok == "[LONG_PAUSE]":
            last_long_break_idx = len(current)
        elif tok == "[PAUSE]":
            last_pause_break_idx = len(current)

        if word_count(current) >= max_words:
            split_idx = last_long_break_idx or last_pause_break_idx
            if split_idx is not None and split_idx < len(current):
                chunk_toks = current[:split_idx]
                remainder = current[split_idx:]
            else:
                chunk_toks = current
                remainder = []

            cleaned_chunk = " ".join(
                t for i, t in enumerate(chunk_toks)
                if not (i == len(chunk_toks) - 1 and t in ("[PAUSE]", "[LONG_PAUSE]"))
            ).strip()
            if cleaned_chunk:
                chunks.append(cleaned_chunk)
            current = remainder
            last_long_break_idx = None
            last_pause_break_idx = None
            for i, rem_tok in enumerate(current):
                if rem_tok == "[LONG_PAUSE]":
                    last_long_break_idx = i + 1
                elif rem_tok == "[PAUSE]":
                    last_pause_break_idx = i + 1

    if current:
        tail = " ".join(current).strip()
        if tail:
            chunks.append(tail)
    return chunks


def get_models_dir() -> Path:
    """Return local non-symlinked directory for cached Whisper models."""
    models_dir = get_app_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def _resolve_repo_id(model_name: str) -> str:
    if re.match(r".*/.*", model_name):
        return model_name
    try:
        from faster_whisper.utils import _MODELS

        if model_name in _MODELS:
            return _MODELS[model_name]
    except Exception:
        pass
    if model_name == "large-v3-turbo":
        return "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    return model_name


def _is_valid_local_model_dir(model_dir: Path, *, min_model_bytes: int = 1_000_000) -> bool:
    if not model_dir.is_dir():
        return False
    for fname in _REQUIRED_MODEL_FILES:
        fpath = model_dir / fname
        if fpath.is_symlink() or not fpath.is_file():
            return False
        try:
            if fname == "model.bin" and fpath.stat().st_size < min_model_bytes:
                return False
            with fpath.open("rb") as fh:
                if not fh.read(1):
                    return False
        except OSError:
            return False
    return True


def _copy_file_plain(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".tmp_{dst.name}"
    with src.open("rb") as fin, tmp_dst.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)
    if dst.is_symlink() or dst.exists():
        dst.unlink(missing_ok=True)
    os.replace(tmp_dst, dst)


def _try_materialize_from_hf_cache(
    repo_id: str,
    target_dir: Path,
    *,
    min_model_bytes: int = 1_000_000,
) -> bool:
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    snapshots_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots_dir.is_dir():
        return False

    try:
        snaps = sorted((p for p in snapshots_dir.iterdir() if p.is_dir()), reverse=True)
    except OSError:
        return False

    for snap in snaps:
        try:
            candidates = list(_REQUIRED_MODEL_FILES) + [
                p.name for p in snap.glob("vocabulary.*") if p.name not in _REQUIRED_MODEL_FILES
            ]
            if not all((snap / req).exists() for req in _REQUIRED_MODEL_FILES):
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in candidates:
                src = snap / fname
                if src.exists():
                    resolved_src = src.resolve()
                    if fname == "model.bin" and resolved_src.stat().st_size < min_model_bytes:
                        raise OSError("Incomplete cached model.bin")
                    _copy_file_plain(resolved_src, target_dir / fname)
            if _is_valid_local_model_dir(target_dir, min_model_bytes=min_model_bytes):
                return True
        except OSError:
            for tmp in target_dir.glob(".tmp_*"):
                tmp.unlink(missing_ok=True)
            continue
    return False


def _materialize_any_symlinks(target_dir: Path) -> None:
    for item in list(target_dir.iterdir()):
        if item.is_symlink():
            resolved = item.resolve()
            if resolved.is_file():
                _copy_file_plain(resolved, item)


def ensure_local_whisper_model(
    model_name: str,
    *,
    on_status: Callable[[str], None] | None = None,
    max_attempts: int = 3,
    retry_delays: tuple[float, ...] = (1.5, 3.0),
    download_fn: Callable[[str, Path], None] | None = None,
    models_root: Path | None = None,
    min_model_bytes: int = 1_000_000,
) -> Path:
    """Ensure a self-contained non-symlinked Whisper model directory is ready on disk."""
    direct_path = Path(model_name)
    if direct_path.is_dir() and _is_valid_local_model_dir(direct_path, min_model_bytes=min_model_bytes):
        return direct_path

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip()) or "large-v3-turbo"
    target_dir = (models_root or get_models_dir()) / safe_name
    if _is_valid_local_model_dir(target_dir, min_model_bytes=min_model_bytes):
        return target_dir

    repo_id = _resolve_repo_id(model_name)
    if download_fn is None and _try_materialize_from_hf_cache(
        repo_id, target_dir, min_model_bytes=min_model_bytes
    ):
        _LOG.info("Materialized cached Whisper model into %s", target_dir)
        return target_dir

    def _default_download(r_id: str, dest: Path) -> None:
        import huggingface_hub

        huggingface_hub.snapshot_download(
            r_id,
            local_dir=str(dest),
            allow_patterns=_ALLOW_MODEL_PATTERNS,
        )

    downloader = download_fn or _default_download
    last_exc: Exception | None = None

    for attempt in range(1, max(1, max_attempts) + 1):
        if on_status:
            if attempt == 1:
                on_status(f"Downloading Whisper {model_name} (one-time)...")
            else:
                on_status(f"Retrying Whisper {model_name} download ({attempt}/{max_attempts})...")
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            downloader(repo_id, target_dir)
            _materialize_any_symlinks(target_dir)
            if _is_valid_local_model_dir(target_dir, min_model_bytes=min_model_bytes):
                return target_dir
            raise RuntimeError(f"Downloaded model directory failed integrity check: {target_dir}")
        except Exception as exc:
            last_exc = exc
            _LOG.warning("Whisper model download attempt %d/%d failed: %s", attempt, max_attempts, exc)
            for fname in _REQUIRED_MODEL_FILES:
                fpath = target_dir / fname
                if fpath.is_symlink() or (fpath.is_file() and fpath.stat().st_size == 0):
                    fpath.unlink(missing_ok=True)
            if attempt < max_attempts:
                delay = retry_delays[min(attempt - 1, len(retry_delays) - 1)] if retry_delays else 0.0
                if delay > 0.0:
                    time.sleep(delay)

    raise RuntimeError(f"Failed to prepare Whisper model {model_name!r}: {last_exc}")


def _parakeet_required_files(quantization: str | None) -> tuple[tuple[str, ...], str, list[str]]:
    if quantization == "fp16":
        return _PARAKEET_FP16_MODEL_FILES, "encoder-model.fp16.onnx", _PARAKEET_FP16_ALLOW_PATTERNS
    return _PARAKEET_MODEL_FILES, "encoder-model.int8.onnx", _PARAKEET_ALLOW_PATTERNS


def _is_valid_parakeet_model_dir(
    model_dir: Path,
    *,
    quantization: str | None = "int8",
    min_encoder_bytes: int = 50_000_000,
) -> bool:
    if not model_dir.is_dir():
        return False
    required_files, enc_name, _ = _parakeet_required_files(quantization)
    for fname in required_files:
        fpath = model_dir / fname
        if fpath.is_symlink() or not fpath.is_file():
            return False
        try:
            if fname == enc_name and fpath.stat().st_size < min_encoder_bytes:
                return False
            with fpath.open("rb") as fh:
                if not fh.read(1):
                    return False
        except OSError:
            return False
    return True


def ensure_local_parakeet_model(
    model_name: str = "nemo-parakeet-tdt-0.6b-v2",
    *,
    quantization: str | None = "int8",
    on_status: Callable[[str], None] | None = None,
    max_attempts: int = 3,
    retry_delays: tuple[float, ...] = (1.5, 3.0),
    download_fn: Callable[[str, Path], None] | None = None,
    models_root: Path | None = None,
    min_encoder_bytes: int = 50_000_000,
) -> Path:
    """Ensure a self-contained non-symlinked Parakeet TDT ONNX model directory is ready."""
    direct_path = Path(model_name)
    if direct_path.is_dir() and _is_valid_parakeet_model_dir(
        direct_path, quantization=quantization, min_encoder_bytes=min_encoder_bytes
    ):
        return direct_path

    folder_name = "parakeet-tdt-0.6b-v2"
    if model_name == "nemo-parakeet-tdt-0.6b-v3":
        folder_name = "parakeet-tdt-0.6b-v3"
    elif "/" in model_name:
        folder_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip()) or folder_name
    if quantization == "fp16":
        folder_name = f"{folder_name}-fp16"

    target_dir = (models_root or get_models_dir()) / folder_name
    if _is_valid_parakeet_model_dir(target_dir, quantization=quantization, min_encoder_bytes=min_encoder_bytes):
        return target_dir

    repo_id = (
        "istupakov/parakeet-tdt-0.6b-v3-onnx"
        if model_name == "nemo-parakeet-tdt-0.6b-v3"
        else "istupakov/parakeet-tdt-0.6b-v2-onnx"
    )
    _, _, allow_patterns = _parakeet_required_files(quantization)

    def _default_download(r_id: str, dest: Path) -> None:
        import huggingface_hub

        huggingface_hub.snapshot_download(
            r_id,
            local_dir=str(dest),
            allow_patterns=allow_patterns,
        )

    downloader = download_fn or _default_download
    last_exc: Exception | None = None

    for attempt in range(1, max(1, max_attempts) + 1):
        if on_status:
            if attempt == 1:
                on_status("Downloading Parakeet TDT model (one-time)...")
            else:
                on_status(f"Retrying Parakeet download ({attempt}/{max_attempts})...")
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            downloader(repo_id, target_dir)
            _materialize_any_symlinks(target_dir)
            if _is_valid_parakeet_model_dir(
                target_dir, quantization=quantization, min_encoder_bytes=min_encoder_bytes
            ):
                return target_dir
            raise RuntimeError(f"Downloaded Parakeet model failed integrity check: {target_dir}")
        except Exception as exc:
            last_exc = exc
            _LOG.warning("Parakeet model download attempt %d/%d failed: %s", attempt, max_attempts, exc)
            if attempt < max_attempts:
                delay = retry_delays[min(attempt - 1, len(retry_delays) - 1)] if retry_delays else 0.0
                if delay > 0.0:
                    time.sleep(delay)

    raise RuntimeError(f"Failed to prepare Parakeet model {model_name!r}: {last_exc}")


def merge_parakeet_tokens(
    tokens: list[str],
    timestamps: list[float],
    end_timestamps: list[float] | None = None,
    *,
    time_offset_s: float = 0.0,
) -> list[WordSpan]:
    """Merge SentencePiece subword tokens from onnx-asr into word-level WordSpan entries."""
    words: list[WordSpan] = []
    cur_text = ""
    cur_start = time_offset_s
    cur_end = time_offset_s
    force_new = False

    for idx, raw_tok in enumerate(tokens):
        if not raw_tok:
            continue
        t_start = time_offset_s + float(timestamps[idx]) if idx < len(timestamps) else cur_end
        if end_timestamps is not None and idx < len(end_timestamps):
            t_end = time_offset_s + float(end_timestamps[idx])
        else:
            t_end = t_start

        if raw_tok.strip() == "":
            if cur_text:
                words.append(WordSpan(text=cur_text, start_s=cur_start, end_s=max(cur_start, cur_end)))
                cur_text = ""
            force_new = True
            continue

        starts_new = force_new or raw_tok[0].isspace() or not cur_text
        if starts_new:
            if cur_text:
                words.append(WordSpan(text=cur_text, start_s=cur_start, end_s=max(cur_start, cur_end)))
            cur_text = raw_tok.lstrip()
            cur_start = t_start
            cur_end = max(t_start, t_end)
            force_new = False
        else:
            cur_text += raw_tok
            cur_end = max(cur_end, t_end)

    if cur_text:
        words.append(WordSpan(text=cur_text, start_s=cur_start, end_s=max(cur_start, cur_end)))

    return words


def _norm_stitch_word(text: str) -> str:
    return re.sub(r"[^\w']", "", text.lower())


def stitch_overlapping_words(
    committed: list[WordSpan],
    new_words: list[WordSpan],
    overlap_start_s: float,
) -> list[WordSpan]:
    """Splice newly decoded overlapping window words onto committed words without duplicating seams."""
    if not committed:
        return list(new_words)
    if not new_words:
        return list(committed)

    prefix_end = 0
    for idx, w in enumerate(committed):
        if w.end_s <= overlap_start_s + 0.05:
            prefix_end = idx + 1
        else:
            break

    committed_tail = committed[prefix_end:]
    if not committed_tail:
        last_t = committed[-1].end_s
        return list(committed) + [w for w in new_words if w.start_s >= last_t - 0.05]

    c_norm = [_norm_stitch_word(w.text) for w in committed_tail]
    n_norm = [_norm_stitch_word(w.text) for w in new_words]

    sm = difflib.SequenceMatcher(None, c_norm, n_norm, autojunk=False)
    best_match = None
    best_size = 0
    for block in sm.get_matching_blocks():
        if block.size >= best_size and block.size > 0:
            non_empty = sum(1 for k in range(block.size) if c_norm[block.a + k])
            if non_empty > 0:
                best_match = block
                best_size = block.size

    if best_match is not None and (best_size >= 2 or (best_size == 1 and len(committed_tail) <= 2)):
        c_mid = best_match.a + (best_match.size // 2)
        n_mid = best_match.b + (best_match.size // 2)
        return list(committed[: prefix_end + c_mid]) + list(new_words[n_mid:])

    overlap_mid_s = overlap_start_s + max(0.3, (committed[-1].end_s - overlap_start_s) / 2.0)
    kept_prev = [w for w in committed if w.end_s <= overlap_mid_s]
    kept_new = [w for w in new_words if w.start_s >= overlap_mid_s]
    return kept_prev + kept_new


def _session_uses_cuda(obj, depth: int = 0) -> bool:
    if obj is None or depth > 4:
        return False
    get_provs = getattr(obj, "get_providers", None)
    if callable(get_provs):
        try:
            return "CUDAExecutionProvider" in list(get_provs())
        except Exception:
            return False
    for attr in ("_encoder", "encoder", "_model", "model", "asr"):
        sub = getattr(obj, attr, None)
        if sub is not None and sub is not obj and _session_uses_cuda(sub, depth + 1):
            return True
    return False


class ParakeetEngine:
    """Thread-safe local NVIDIA Parakeet TDT 0.6B ONNX ASR engine preferring CUDA FP16 with CPU INT8 fallback."""

    def __init__(self, model_name: str = "nemo-parakeet-tdt-0.6b-v2") -> None:
        self.model_name = model_name or "nemo-parakeet-tdt-0.6b-v2"
        self._model = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._load_gen = 0
        self.last_used_ts = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    def ensure_model_files_on_disk(self, on_status: Callable[[str], None] | None = None) -> Path:
        """Verify or download Parakeet ONNX files on disk without loading into VRAM."""
        configure_cuda_dlls()
        import onnxruntime as ort

        cuda_ready = (
            "CUDAExecutionProvider" in ort.get_available_providers()
            and ensure_cuda_runtime(include_cudnn=True, on_status=on_status)
        )
        quant = "fp16" if cuda_ready else "int8"
        return ensure_local_parakeet_model(self.model_name, quantization=quant, on_status=on_status)

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._gen_lock:
            gen = self._load_gen
        with self._lock:
            if self._model is not None:
                return
            with self._gen_lock:
                if gen != self._load_gen:
                    return
            configure_cuda_dlls()
            import onnx_asr
            import onnxruntime as ort

            onnx_id = (
                "nemo-parakeet-tdt-0.6b-v3"
                if self.model_name == "nemo-parakeet-tdt-0.6b-v3"
                else "nemo-parakeet-tdt-0.6b-v2"
            )
            cuda_ready = (
                "CUDAExecutionProvider" in ort.get_available_providers()
                and ensure_cuda_runtime(include_cudnn=True, on_status=on_status)
            )
            if cuda_ready:
                try:
                    fp16_dir = ensure_local_parakeet_model(
                        self.model_name, quantization="fp16", on_status=on_status
                    )
                    if on_status:
                        on_status("Loading Parakeet TDT on GPU...")
                    base = onnx_asr.load_model(
                        onnx_id,
                        path=str(fp16_dir),
                        quantization="fp16",
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    if _session_uses_cuda(base):
                        with self._gen_lock:
                            if gen != self._load_gen:
                                return
                        self._model = base.with_timestamps()
                        self._device = "cuda"
                        self.last_used_ts = time.monotonic()
                        return
                    _LOG.warning("CUDAExecutionProvider did not bind for Parakeet FP16; falling back to CPU INT8.")
                except Exception as exc:
                    _LOG.warning("CUDA Parakeet load error; falling back to CPU INT8: %s", exc)

            int8_dir = ensure_local_parakeet_model(
                self.model_name, quantization="int8", on_status=on_status
            )
            if on_status:
                on_status("Loading Parakeet TDT model...")
            base = onnx_asr.load_model(
                onnx_id,
                path=str(int8_dir),
                quantization="int8",
                providers=["CPUExecutionProvider"],
            )
            with self._gen_lock:
                if gen != self._load_gen:
                    return
            self._model = base.with_timestamps()
            self._device = "cpu"
            self.last_used_ts = time.monotonic()

    def unload(self) -> None:
        with self._gen_lock:
            self._load_gen += 1
        with self._lock:
            if self._model is None:
                return
            self._model = None
        gc.collect()

    def transcribe_segment(
        self,
        audio_np: np.ndarray,
        time_offset_s: float = 0.0,
        initial_prompt: str | None = None,
        fast_partial: bool = False,
    ) -> list[WordSpan]:
        del initial_prompt, fast_partial
        if audio_np.size < int(SAMPLE_RATE * 0.12):
            return []
        if self._model is None:
            self.load()
        mono = np.asarray(audio_np, dtype=np.float32).reshape(-1)
        with self._lock:
            if self._model is None:
                return []
            self.last_used_ts = time.monotonic()
            res = self._model.recognize(mono, sample_rate=SAMPLE_RATE)

        tokens = list(getattr(res, "tokens", None) or [])
        timestamps = list(getattr(res, "timestamps", None) or [])
        end_timestamps = list(getattr(res, "end_timestamps", None) or [])
        if tokens and timestamps:
            return merge_parakeet_tokens(
                tokens,
                timestamps,
                end_timestamps if end_timestamps else None,
                time_offset_s=time_offset_s,
            )

        text = str(getattr(res, "text", res) or "").strip()
        if not text:
            return []
        dur_s = mono.size / float(SAMPLE_RATE)
        raw_words = text.split()
        step = dur_s / max(1, len(raw_words))
        return [
            WordSpan(
                text=tok,
                start_s=time_offset_s + i * step,
                end_s=time_offset_s + (i + 1) * step,
            )
            for i, tok in enumerate(raw_words)
        ]

    def transcribe_full_audio(self, full_audio: np.ndarray) -> list[WordSpan]:
        """Transcribe an entire recording cleanly without mid-sentence chunk cuts."""
        mono = np.asarray(full_audio, dtype=np.float32).reshape(-1)
        if mono.size < int(SAMPLE_RATE * 0.12):
            return []
        single_pass_samples = int(SAMPLE_RATE * 65.0)
        if mono.size <= single_pass_samples:
            return self.transcribe_segment(mono, time_offset_s=0.0)

        window_samples = int(SAMPLE_RATE * 45.0)
        overlap_samples = int(SAMPLE_RATE * 3.0)
        stride_samples = window_samples - overlap_samples

        stitched: list[WordSpan] = []
        pos = 0
        while pos < mono.size:
            end = min(mono.size, pos + window_samples)
            chunk = mono[pos:end]
            chunk_words = self.transcribe_segment(chunk, time_offset_s=pos / float(SAMPLE_RATE))
            if not stitched:
                stitched = chunk_words
            else:
                stitched = stitch_overlapping_words(stitched, chunk_words, pos / float(SAMPLE_RATE))
            if end >= mono.size:
                break
            pos += stride_samples
        return stitched


class WhisperEngine:
    """Thread-safe local faster-whisper engine running on CUDA float16."""

    def __init__(self, model_name: str = "large-v3-turbo") -> None:
        self.model_name = model_name
        self._model = None
        self._device = "cuda"
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._load_gen = 0
        self.last_used_ts = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    def ensure_model_files_on_disk(self, on_status: Callable[[str], None] | None = None) -> Path:
        """Verify or download Whisper files on disk without loading into VRAM."""
        return ensure_local_whisper_model(self.model_name, on_status=on_status)

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._gen_lock:
            gen = self._load_gen
        with self._lock:
            if self._model is not None:
                return
            with self._gen_lock:
                if gen != self._load_gen:
                    return
            configure_cuda_dlls()
            from faster_whisper import WhisperModel

            cuda_ready = ensure_cuda_runtime(on_status=on_status)
            model_dir = ensure_local_whisper_model(self.model_name, on_status=on_status)
            if on_status:
                on_status("Loading Whisper model...")

            if cuda_ready:
                try:
                    loaded = WhisperModel(
                        str(model_dir),
                        device="cuda",
                        compute_type="float16",
                        local_files_only=True,
                    )
                    with self._gen_lock:
                        if gen != self._load_gen:
                            return
                    self._model = loaded
                    self._device = "cuda"
                    self.last_used_ts = time.monotonic()
                    return
                except Exception as exc:
                    _LOG.warning("CUDA Whisper load error: %s", exc)
                    if "cudnn" in str(exc).lower() and ensure_cuda_runtime(
                        include_cudnn=True, on_status=on_status
                    ):
                        try:
                            loaded = WhisperModel(
                                str(model_dir),
                                device="cuda",
                                compute_type="float16",
                                local_files_only=True,
                            )
                            with self._gen_lock:
                                if gen != self._load_gen:
                                    return
                            self._model = loaded
                            self._device = "cuda"
                            self.last_used_ts = time.monotonic()
                            return
                        except Exception as retry_exc:
                            _LOG.warning("CUDA Whisper retry with cuDNN failed: %s", retry_exc)

            _LOG.warning("Loading Whisper on CPU fallback.")
            loaded = WhisperModel(
                str(model_dir),
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
            with self._gen_lock:
                if gen != self._load_gen:
                    return
            self._model = loaded
            self._device = "cpu"
            self.last_used_ts = time.monotonic()

    def unload(self) -> None:
        with self._gen_lock:
            self._load_gen += 1
        with self._lock:
            if self._model is None:
                return
            self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def transcribe_segment(
        self,
        audio_np: np.ndarray,
        time_offset_s: float = 0.0,
        initial_prompt: str | None = None,
        fast_partial: bool = False,
    ) -> list[WordSpan]:
        if audio_np.size < int(SAMPLE_RATE * 0.12):
            return []

        if self._model is None:
            self.load()

        with self._lock:
            if self._model is None:
                return []
            self.last_used_ts = time.monotonic()
            segments, _info = self._model.transcribe(
                audio_np,
                language="en",
                beam_size=1 if fast_partial else 5,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350 if fast_partial else 450},
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
            )

            words: list[WordSpan] = []
            for seg in segments:
                seg_text = str(getattr(seg, "text", "") or "")
                no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
                compression_ratio = float(getattr(seg, "compression_ratio", 0.0) or 0.0)
                if is_silence_hallucination(
                    seg_text,
                    no_speech_prob=no_speech,
                    avg_logprob=avg_logprob,
                    compression_ratio=compression_ratio,
                ):
                    continue
                seg_words = getattr(seg, "words", None)
                if seg_words:
                    for idx_w, w in enumerate(seg_words):
                        raw_word = str(w.word)
                        text = raw_word.strip()
                        if text:
                            attach_prev = len(words) > 0 and idx_w > 0 and not raw_word[0].isspace()
                            words.append(
                                WordSpan(
                                    text=text,
                                    start_s=time_offset_s + float(w.start),
                                    end_s=time_offset_s + float(w.end),
                                    attach_prev=attach_prev,
                                )
                            )
                else:
                    text = str(seg.text).strip()
                    if text:
                        words.append(
                            WordSpan(
                                text=text,
                                start_s=time_offset_s + float(seg.start),
                                end_s=time_offset_s + float(seg.end),
                            )
                        )
            return words


_SILENCE_HALLUCINATIONS = frozenset(
    {
        "thank you",
        "thank you very much",
        "thanks",
        "thanks for watching",
        "thank you for watching",
        "thanks for listening",
        "thank you for listening",
        "see you next time",
        "see you in the next video",
        "bye",
        "bye bye",
        "goodbye",
        "you",
        "the end",
        "subtitles by the amara org community",
        "amara org",
        "blank_audio",
        "silence",
    }
)


def is_silence_hallucination(
    text: str,
    *,
    no_speech_prob: float = 0.0,
    avg_logprob: float = 0.0,
    compression_ratio: float = 0.0,
) -> bool:
    """Return True when a Whisper segment looks like a silence or low-confidence hallucination."""
    norm = " ".join((text or "").split()).lower().strip(".,!?;:\"'()[]…- ")
    if not norm:
        return True
    if no_speech_prob > 0.65:
        return True
    if no_speech_prob > 0.45 and avg_logprob < -0.75:
        return True
    if compression_ratio > 2.4:
        return True
    if norm in _SILENCE_HALLUCINATIONS and (no_speech_prob > 0.35 or avg_logprob < -0.75):
        return True
    return False


def create_asr_engine(config) -> ParakeetEngine | WhisperEngine:
    """Instantiate the configured speech recognition engine cleanly."""
    engine_kind = str(getattr(config, "asr_engine", "parakeet") or "parakeet").strip().lower()
    if engine_kind == "whisper":
        return WhisperEngine(getattr(config, "whisper_model", "large-v3-turbo"))
    return ParakeetEngine(getattr(config, "parakeet_model", "nemo-parakeet-tdt-0.6b-v2"))


class StreamingSession:
    """Chunks an open recording stream with overlap stitching so recordings have no duration limit."""

    SILENCE_RMS_THRESHOLD = 0.003
    SEAL_AFTER_SILENCE_S = 2.5
    MAX_ACTIVE_CHUNK_S = 22.0
    CHUNK_OVERLAP_S = 2.5
    PARTIAL_INTERVAL_S = 0.55

    def __init__(
        self,
        recorder: AudioRecorder,
        engine: ParakeetEngine | WhisperEngine,
        on_partial: Callable[[str, str], None] | None = None,
        on_committed_words: Callable[[list[WordSpan]], None] | None = None,
        live_preview_enabled: bool = True,
    ) -> None:
        self._recorder = recorder
        self._engine = engine
        self._on_partial = on_partial
        self._on_committed_words = on_committed_words

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._live_lock = threading.Lock()
        self._live_preview_enabled = bool(live_preview_enabled)

        self._committed_words: list[WordSpan] = []
        self._active_start_sample = 0
        self._speech_detected_in_active = False
        self._active_has_words = False
        self._last_speech_ts = 0.0
        self._last_partial_ts = 0.0

    def is_live_preview_enabled(self) -> bool:
        with self._live_lock:
            return self._live_preview_enabled

    def set_live_preview_enabled(self, enabled: bool) -> None:
        """Toggle live partial preview emissions; turning ON catches up from buffered audio."""
        val = bool(enabled)
        with self._live_lock:
            was = self._live_preview_enabled
            self._live_preview_enabled = val
            if val and not was:
                self._last_partial_ts = 0.0
                if not self._committed_words and self._recorder.total_samples > 0:
                    self._speech_detected_in_active = True

    def start(self) -> None:
        self._stop_event.clear()
        self._committed_words.clear()
        self._active_start_sample = 0
        self._speech_detected_in_active = False
        self._active_has_words = False
        now = time.monotonic()
        self._last_speech_ts = now
        self._last_partial_ts = now
        self._thread = threading.Thread(target=self._loop, name="PTaterStreamWorker", daemon=True)
        self._thread.start()

    def _recent_prompt(self) -> str | None:
        if not self._committed_words:
            return None
        tail = [w.text for w in self._committed_words[-32:]]
        return " ".join(tail)

    @staticmethod
    def _tail_ticker(full_text: str, max_words: int = 11) -> str:
        toks = full_text.split()
        if len(toks) <= max_words:
            return full_text
        return "... " + " ".join(toks[-max_words:])

    def _emit_preview(self, partial_words: list[WordSpan]) -> None:
        if self._on_partial is None or not self.is_live_preview_enabled():
            return
        all_words = self._committed_words + partial_words
        full_raw = words_to_plain_text(all_words)
        ticker = self._tail_ticker(full_raw)
        try:
            self._on_partial(full_raw, ticker)
        except Exception:
            pass

    def _commit_slice(self, end_sample: int, *, overlap_tail: bool = False) -> None:
        audio_slice, actual_end = self._recorder.get_audio_slice(self._active_start_sample, end_sample)
        offset_s = self._active_start_sample / float(SAMPLE_RATE)
        before_len = len(self._committed_words)
        if audio_slice.size >= int(SAMPLE_RATE * 0.15):
            words = self._engine.transcribe_segment(
                audio_slice,
                time_offset_s=offset_s,
                initial_prompt=self._recent_prompt(),
                fast_partial=False,
            )
            if self._committed_words and words and offset_s < self._committed_words[-1].end_s:
                self._committed_words = stitch_overlapping_words(self._committed_words, words, offset_s)
            else:
                self._committed_words.extend(words)
        if overlap_tail and actual_end > int(SAMPLE_RATE * self.CHUNK_OVERLAP_S):
            self._active_start_sample = max(
                self._active_start_sample, actual_end - int(SAMPLE_RATE * self.CHUNK_OVERLAP_S)
            )
            self._speech_detected_in_active = True
            self._last_speech_ts = time.monotonic()
        else:
            self._active_start_sample = actual_end
            self._speech_detected_in_active = False
        self._active_has_words = False
        self._emit_preview([])
        if len(self._committed_words) > before_len and self._on_committed_words is not None:
            newly_added = self._committed_words[before_len:]
            try:
                self._on_committed_words(newly_added)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(0.08)
            if self._stop_event.is_set():
                break

            now = time.monotonic()
            rms = self._recorder.get_recent_rms(int(SAMPLE_RATE * 0.16))
            if rms >= self.SILENCE_RMS_THRESHOLD:
                self._speech_detected_in_active = True
                self._last_speech_ts = now

            if not getattr(self._engine, "is_loaded", True):
                # Keep sample 0 intact while cold ASR load warms in background so zero speech is dropped.
                self._last_partial_ts = 0.0
                continue

            total = self._recorder.total_samples
            active_samples = total - self._active_start_sample
            active_s = active_samples / float(SAMPLE_RATE)
            silence_s = now - self._last_speech_ts
            live_on = self.is_live_preview_enabled()

            if not live_on:
                if hasattr(self._engine, "transcribe_full_audio"):
                    continue
                if self._speech_detected_in_active and active_s >= self.MAX_ACTIVE_CHUNK_S:
                    if self._stop_event.is_set():
                        break
                    self._commit_slice(total, overlap_tail=True)
                continue

            if not self._speech_detected_in_active:
                # Trim leading dead silence only once live transcription is actively catching up.
                keep_samples = int(SAMPLE_RATE * 0.4)
                if active_samples > keep_samples and self._committed_words:
                    self._active_start_sample = total - keep_samples
                continue

            if active_s >= self.MAX_ACTIVE_CHUNK_S:
                if self._stop_event.is_set():
                    break
                self._commit_slice(total, overlap_tail=True)
                self._last_partial_ts = time.monotonic()
                continue

            if silence_s >= self.SEAL_AFTER_SILENCE_S and active_s >= 0.45:
                if self._stop_event.is_set():
                    break
                self._commit_slice(total, overlap_tail=False)
                self._last_partial_ts = time.monotonic()
                continue

            if (now - self._last_partial_ts) >= self.PARTIAL_INTERVAL_S and active_s >= 0.45:
                if self._stop_event.is_set():
                    break
                self._last_partial_ts = now
                audio_slice, _ = self._recorder.get_audio_slice(self._active_start_sample, total)
                offset_s = self._active_start_sample / float(SAMPLE_RATE)
                partial_words = self._engine.transcribe_segment(
                    audio_slice,
                    time_offset_s=offset_s,
                    initial_prompt=self._recent_prompt(),
                    fast_partial=True,
                )
                if partial_words:
                    self._active_has_words = True
                elif not self._active_has_words and active_s > 3.5 and self._committed_words:
                    self._active_start_sample = max(
                        self._active_start_sample, total - int(SAMPLE_RATE * 1.2)
                    )
                self._emit_preview(partial_words)

    def finalize(self) -> tuple[str, list[WordSpan], float]:
        """Stop recording stream, wait for any in-flight engine load, and return raw words."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=8.0)

        full_audio = self._recorder.stop()
        total_samples = int(full_audio.shape[0])
        duration_s = total_samples / float(SAMPLE_RATE)

        if duration_s >= 0.12 and not getattr(self._engine, "is_loaded", True):
            self._engine.load()

        if hasattr(self._engine, "transcribe_full_audio") and duration_s >= 0.12:
            final_words = self._engine.transcribe_full_audio(full_audio)
            raw_text = words_to_plain_text(final_words)
            return raw_text, final_words, duration_s

        if total_samples > self._active_start_sample:
            tail = full_audio[self._active_start_sample:total_samples]
            if tail.size >= int(SAMPLE_RATE * 0.12):
                offset_s = self._active_start_sample / float(SAMPLE_RATE)
                tail_words = self._engine.transcribe_segment(
                    tail,
                    time_offset_s=offset_s,
                    initial_prompt=self._recent_prompt(),
                    fast_partial=False,
                )
                if self._committed_words and offset_s < self._committed_words[-1].end_s:
                    self._committed_words = stitch_overlapping_words(
                        self._committed_words, tail_words, offset_s
                    )
                else:
                    self._committed_words.extend(tail_words)

        raw_text = words_to_plain_text(self._committed_words)
        return raw_text, list(self._committed_words), duration_s

    def cancel(self) -> None:
        """Stop recording and worker thread immediately without loading or running ASR."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._recorder.stop()
