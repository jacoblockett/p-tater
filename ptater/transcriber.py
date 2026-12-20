"""Streaming faster-whisper transcription engine and pause annotator."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import gc
import logging
import math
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
from ptater.cuda_env import (
    configure_cuda_dlls,
    ensure_cuda_runtime,
    has_cuda_device,
    has_cuda_files_on_disk,
)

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
_PARAKEET_SPECIAL_TOKEN_RE = re.compile(r"<(?:unk|blk|blank|pad|sos|eos)>", re.IGNORECASE)
_VAD_LOCK = threading.Lock()
_VAD_FALLBACK_WARNED = False


def _trim_speech_with_vad(
    mono: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, float] | None:
    """Gate silence and trim leading/trailing silence using bundled Silero VAD."""
    global _VAD_FALLBACK_WARNED
    if mono.size < int(sample_rate * 0.12):
        return None
    if float(np.max(np.abs(mono))) < 0.0008:
        return None
    try:
        from faster_whisper import vad as fw_vad

        opts = fw_vad.VadOptions(
            threshold=0.45,
            min_speech_duration_ms=120,
            min_silence_duration_ms=350,
            speech_pad_ms=250,
        )
        with _VAD_LOCK:
            chunks = fw_vad.get_speech_timestamps(mono, vad_options=opts)
    except Exception as exc:
        if not _VAD_FALLBACK_WARNED:
            _LOG.warning("Silero VAD unavailable for Parakeet; using RMS silence gate: %s", exc)
            _VAD_FALLBACK_WARNED = True
        rms = float(np.sqrt(np.mean(mono * mono)))
        return None if rms < 0.0015 else (mono, 0.0)

    if not chunks:
        return None
    start_idx = max(0, int(chunks[0]["start"]))
    end_idx = min(mono.size, int(chunks[-1]["end"]))
    if end_idx - start_idx < int(sample_rate * 0.12):
        return None
    return mono[start_idx:end_idx], start_idx / float(sample_rate)


@dataclass(frozen=True)
class WordSpan:
    text: str
    start_s: float
    end_s: float
    attach_prev: bool = False
    confidence: float | None = None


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


def _ensure_local_model_dir(
    *,
    label: str,
    model_name: str,
    target_dir: Path,
    repo_id: str,
    allow_patterns: list[str],
    required_files: tuple[str, ...],
    validate_fn: Callable[[Path], bool],
    on_status: Callable[[str], None] | None,
    max_attempts: int,
    retry_delays: tuple[float, ...],
    download_fn: Callable[[str, Path], None] | None,
    pre_cache_fn: Callable[[str, Path], bool] | None = None,
) -> Path:
    direct_path = Path(model_name)
    if direct_path.is_dir() and validate_fn(direct_path):
        return direct_path

    if validate_fn(target_dir):
        return target_dir

    if download_fn is None and pre_cache_fn is not None and pre_cache_fn(repo_id, target_dir):
        _LOG.info("Materialized cached %s model into %s", label, target_dir)
        return target_dir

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
                on_status(f"Downloading {label} (one-time)...")
            else:
                on_status(f"Retrying {label} download ({attempt}/{max_attempts})...")
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            downloader(repo_id, target_dir)
            _materialize_any_symlinks(target_dir)
            if validate_fn(target_dir):
                return target_dir
            raise RuntimeError(f"Downloaded {label} model failed integrity check: {target_dir}")
        except Exception as exc:
            last_exc = exc
            _LOG.warning("%s model download attempt %d/%d failed: %s", label, attempt, max_attempts, exc)
            for fname in required_files:
                fpath = target_dir / fname
                try:
                    if fpath.is_symlink() or (fpath.is_file() and fpath.stat().st_size == 0):
                        fpath.unlink(missing_ok=True)
                except OSError:
                    pass
            if attempt < max_attempts:
                delay = retry_delays[min(attempt - 1, len(retry_delays) - 1)] if retry_delays else 0.0
                if delay > 0.0:
                    time.sleep(delay)

    engine_name = label.split(" ", 1)[0]
    raise RuntimeError(f"Failed to prepare {engine_name} model {model_name!r}: {last_exc}")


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
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip()) or "large-v3-turbo"
    target_dir = (models_root or get_models_dir()) / safe_name
    repo_id = _resolve_repo_id(model_name)
    return _ensure_local_model_dir(
        label=f"Whisper {model_name}",
        model_name=model_name,
        target_dir=target_dir,
        repo_id=repo_id,
        allow_patterns=_ALLOW_MODEL_PATTERNS,
        required_files=_REQUIRED_MODEL_FILES,
        validate_fn=lambda d: _is_valid_local_model_dir(d, min_model_bytes=min_model_bytes),
        on_status=on_status,
        max_attempts=max_attempts,
        retry_delays=retry_delays,
        download_fn=download_fn,
        pre_cache_fn=lambda r_id, dest: _try_materialize_from_hf_cache(
            r_id, dest, min_model_bytes=min_model_bytes
        ),
    )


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
    folder_name = "parakeet-tdt-0.6b-v2"
    if model_name == "nemo-parakeet-tdt-0.6b-v3":
        folder_name = "parakeet-tdt-0.6b-v3"
    elif "/" in model_name:
        folder_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip()) or folder_name
    if quantization == "fp16":
        folder_name = f"{folder_name}-fp16"

    target_dir = (models_root or get_models_dir()) / folder_name
    if "/" in model_name:
        repo_id = model_name.strip()
    elif model_name == "nemo-parakeet-tdt-0.6b-v3":
        repo_id = "istupakov/parakeet-tdt-0.6b-v3-onnx"
    else:
        repo_id = "istupakov/parakeet-tdt-0.6b-v2-onnx"
    required_files, _, allow_patterns = _parakeet_required_files(quantization)
    return _ensure_local_model_dir(
        label="Parakeet",
        model_name=model_name,
        target_dir=target_dir,
        repo_id=repo_id,
        allow_patterns=allow_patterns,
        required_files=required_files,
        validate_fn=lambda d: _is_valid_parakeet_model_dir(
            d, quantization=quantization, min_encoder_bytes=min_encoder_bytes
        ),
        on_status=on_status,
        max_attempts=max_attempts,
        retry_delays=retry_delays,
        download_fn=download_fn,
    )


def merge_parakeet_tokens(
    tokens: list[str],
    timestamps: list[float],
    end_timestamps: list[float] | None = None,
    *,
    logprobs: list[float] | None = None,
    time_offset_s: float = 0.0,
) -> list[WordSpan]:
    """Merge SentencePiece subword tokens from onnx-asr into word-level WordSpan entries."""
    words: list[WordSpan] = []
    cur_text = ""
    cur_start = time_offset_s
    cur_end = time_offset_s
    cur_lps: list[float] = []
    force_new = False

    def _flush() -> None:
        nonlocal cur_text, cur_lps
        if not cur_text:
            return
        conf: float | None = None
        if cur_lps:
            min_lp = max(-20.0, min(0.0, min(cur_lps)))
            conf = round(math.exp(min_lp), 4)
        words.append(
            WordSpan(
                text=cur_text,
                start_s=cur_start,
                end_s=max(cur_start, cur_end),
                confidence=conf,
            )
        )
        cur_text = ""
        cur_lps = []

    for idx, raw_tok in enumerate(tokens):
        if not raw_tok:
            continue
        cleaned_tok = _PARAKEET_SPECIAL_TOKEN_RE.sub("", raw_tok)
        if not cleaned_tok:
            continue
        t_start = time_offset_s + float(timestamps[idx]) if idx < len(timestamps) else cur_end
        if end_timestamps is not None and idx < len(end_timestamps):
            t_end = time_offset_s + float(end_timestamps[idx])
        else:
            t_end = t_start
        tok_lp: float | None = None
        if logprobs is not None and idx < len(logprobs):
            try:
                tok_lp = float(logprobs[idx])
                if not math.isfinite(tok_lp):
                    tok_lp = None
            except (TypeError, ValueError):
                tok_lp = None

        if cleaned_tok.strip() == "":
            _flush()
            force_new = True
            continue

        starts_new = force_new or cleaned_tok[0].isspace() or not cur_text
        if starts_new:
            _flush()
            cur_text = cleaned_tok.lstrip()
            cur_start = t_start
            cur_end = max(t_start, t_end)
            cur_lps = [tok_lp] if tok_lp is not None else []
            force_new = False
        else:
            cur_text += cleaned_tok
            cur_end = max(cur_end, t_end)
            if tok_lp is not None:
                cur_lps.append(tok_lp)

    _flush()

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


def _create_parakeet_cuda_session_options(ort):
    """Build ONNX Runtime SessionOptions avoiding CUDA FP16 L2 fusion corruption."""
    sess_opts_cls = getattr(ort, "SessionOptions", None)
    opt_level_enum = getattr(ort, "GraphOptimizationLevel", None)
    basic_level = getattr(opt_level_enum, "ORT_ENABLE_BASIC", None)
    if sess_opts_cls is None or basic_level is None:
        return None
    so = sess_opts_cls()
    so.graph_optimization_level = basic_level
    so.log_severity_level = 3
    return so


class ParakeetEngine:
    """Thread-safe local NVIDIA Parakeet TDT 0.6B ONNX ASR engine preferring CUDA FP16 with CPU INT8 fallback."""

    def __init__(self, model_name: str = "nemo-parakeet-tdt-0.6b-v2") -> None:
        self.model_name = model_name or "nemo-parakeet-tdt-0.6b-v2"
        self._model = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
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
        """Verify or download Parakeet ONNX files on disk without loading into VRAM or DLLs eagerly."""
        configure_cuda_dlls()
        import onnxruntime as ort

        cuda_ready = False
        if has_cuda_device() and "CUDAExecutionProvider" in ort.get_available_providers():
            if has_cuda_files_on_disk(include_cudnn=True):
                cuda_ready = True
            else:
                cuda_ready = ensure_cuda_runtime(include_cudnn=True, on_status=on_status)
        quant = "fp16" if cuda_ready else "int8"
        return ensure_local_parakeet_model(self.model_name, quantization=quant, on_status=on_status)

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._gen_lock:
            gen = self._load_gen
        with self._load_lock:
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
                    cuda_sess_opts = _create_parakeet_cuda_session_options(ort)
                    load_kwargs: dict[str, object] = {
                        "path": str(fp16_dir),
                        "quantization": "fp16",
                        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    }
                    if cuda_sess_opts is not None:
                        load_kwargs["sess_options"] = cuda_sess_opts
                    base = onnx_asr.load_model(onnx_id, **load_kwargs)
                    if _session_uses_cuda(base):
                        with self._lock, self._gen_lock:
                            if gen != self._load_gen:
                                del base
                                gc.collect()
                                return
                            self._model = base.with_timestamps()
                            self._device = "cuda"
                            self.last_used_ts = time.monotonic()
                        return
                    del base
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
            with self._lock, self._gen_lock:
                if gen != self._load_gen:
                    del base
                    gc.collect()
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
        mono = np.asarray(audio_np, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(mono)):
            mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
        trimmed = _trim_speech_with_vad(mono, SAMPLE_RATE)
        if trimmed is None:
            return []
        speech_mono, trim_offset_s = trimmed
        effective_offset = time_offset_s + trim_offset_s
        if self._model is None:
            self.load()
        with self._lock:
            if self._model is None:
                return []
            self.last_used_ts = time.monotonic()
            res = self._model.recognize(speech_mono, sample_rate=SAMPLE_RATE)

        tokens = list(getattr(res, "tokens", None) or [])
        timestamps = list(getattr(res, "timestamps", None) or [])
        end_timestamps = list(getattr(res, "end_timestamps", None) or [])
        logprobs = list(getattr(res, "logprobs", None) or [])
        if tokens and timestamps:
            return merge_parakeet_tokens(
                tokens,
                timestamps,
                end_timestamps if end_timestamps else None,
                logprobs=logprobs if logprobs else None,
                time_offset_s=effective_offset,
            )

        text = _PARAKEET_SPECIAL_TOKEN_RE.sub("", str(getattr(res, "text", res) or "")).strip()
        if not text:
            return []
        dur_s = speech_mono.size / float(SAMPLE_RATE)
        raw_words = text.split()
        step = dur_s / max(1, len(raw_words))
        return [
            WordSpan(
                text=tok,
                start_s=effective_offset + i * step,
                end_s=effective_offset + (i + 1) * step,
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
        overlap_samples = int(SAMPLE_RATE * 4.5)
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
        self._load_lock = threading.Lock()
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

    def _commit_loaded(self, loaded: object, device: str, gen: int) -> bool:
        with self._lock, self._gen_lock:
            if gen != self._load_gen:
                del loaded
                gc.collect()
                return False
            self._model = loaded
            self._device = device
            self.last_used_ts = time.monotonic()
            return True

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._gen_lock:
            gen = self._load_gen
        with self._load_lock:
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
                    self._commit_loaded(loaded, "cuda", gen)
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
                            self._commit_loaded(loaded, "cuda", gen)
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
            self._commit_loaded(loaded, "cpu", gen)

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
                            prob = getattr(w, "probability", None)
                            conf = (
                                round(max(0.0, min(1.0, float(prob))), 4)
                                if prob is not None
                                else None
                            )
                            words.append(
                                WordSpan(
                                    text=text,
                                    start_s=time_offset_s + float(w.start),
                                    end_s=time_offset_s + float(w.end),
                                    attach_prev=attach_prev,
                                    confidence=conf,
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


def create_asr_engine(config, *, isolated: bool = False):
    """Instantiate the configured speech recognition engine cleanly."""
    engine_kind = str(getattr(config, "asr_engine", "parakeet") or "parakeet").strip().lower()
    if engine_kind == "whisper":
        model_name = getattr(config, "whisper_model", "large-v3-turbo")
        if isolated:
            from ptater.asr_worker import SubprocessASREngine

            return SubprocessASREngine("whisper", model_name)
        return WhisperEngine(model_name)
    model_name = getattr(config, "parakeet_model", "nemo-parakeet-tdt-0.6b-v2")
    if isolated:
        from ptater.asr_worker import SubprocessParakeetEngine

        return SubprocessParakeetEngine(model_name)
    return ParakeetEngine(model_name)


class StreamingSession:
    """Chunks an open recording stream with overlap stitching so recordings have no duration limit."""

    SILENCE_RMS_THRESHOLD = 0.003
    SEAL_AFTER_SILENCE_S = 10.0
    MAX_ACTIVE_CHUNK_S = 24.0
    CHUNK_OVERLAP_S = 3.5
    # WHY: Keep hidden background ASR chunks wide enough to avoid multiplying overlap
    # stitch seams where individual words or spelled letters can drop or duplicate.
    # Parakeet CUDA transcribes 35s in ~150ms, so 10s-18s chunks saved negligible
    # latency while tripling seam risk compared to v1.3.1's 45s/4.5s cadence.
    HIDDEN_BG_CHUNK_S = 35.0
    HIDDEN_BG_OVERLAP_S = 4.5
    HIDDEN_PAUSE_COMMIT_MIN_S = 24.0
    HIDDEN_PAUSE_SILENCE_S = 1.4
    PAUSE_IDLE_AFTER_S = 1.2
    PARTIAL_INTERVAL_S = 0.55

    def __init__(
        self,
        recorder: AudioRecorder,
        engine: ParakeetEngine | WhisperEngine,
        on_partial: Callable[[str, str], None] | None = None,
        on_partial_styled: Callable[[str, str, int], None] | None = None,
        live_preview_enabled: bool = True,
        on_committed_words: Callable[[list[WordSpan]], None] | None = None,
    ) -> None:
        self._recorder = recorder
        self._engine = engine
        self._on_partial = on_partial
        self._on_partial_styled = on_partial_styled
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
        self._last_speech_sample = 0
        self._final_pause_partial_emitted = False
        self._last_partial_ts = 0.0
        self.last_finalize_stats: dict[str, object] = {}
        self.last_full_audio: np.ndarray | None = None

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
        now = time.monotonic()
        with self._live_lock:
            self._committed_words.clear()
            self._active_start_sample = 0
            self._speech_detected_in_active = False
            self._active_has_words = False
            self._last_speech_ts = now
            self._last_speech_sample = 0
            self._final_pause_partial_emitted = False
            self._last_partial_ts = now
        self.last_full_audio = None
        self._thread = threading.Thread(target=self._loop, name="PTaterStreamWorker", daemon=True)
        self._thread.start()

    def _recent_prompt(self) -> str | None:
        with self._live_lock:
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
        if self._on_partial is None and self._on_partial_styled is None:
            return
        with self._live_lock:
            if not self._live_preview_enabled:
                return
            committed_snapshot = list(self._committed_words)
            all_words = committed_snapshot + list(partial_words)
        full_raw = words_to_plain_text(all_words)
        committed_text = words_to_plain_text(committed_snapshot) if committed_snapshot else ""
        committed_len = len(committed_text) if committed_text and full_raw.startswith(committed_text) else 0
        ticker = self._tail_ticker(full_raw)
        if self._on_partial_styled is not None:
            try:
                self._on_partial_styled(full_raw, ticker, committed_len)
            except Exception:
                pass
        if self._on_partial is not None:
            try:
                self._on_partial(full_raw, ticker)
            except Exception:
                pass

    def _commit_slice(
        self,
        end_sample: int,
        *,
        overlap_tail: bool = False,
        keep_speech_active: bool = True,
        overlap_s: float | None = None,
    ) -> None:
        with self._live_lock:
            start_sample = self._active_start_sample
            last_speech_sample = self._last_speech_sample
        effective_overlap_s = self.CHUNK_OVERLAP_S if overlap_s is None else float(overlap_s)
        audio_slice, actual_end = self._recorder.get_audio_slice(start_sample, end_sample)
        offset_s = start_sample / float(SAMPLE_RATE)
        prompt = self._recent_prompt()
        words: list[WordSpan] = []
        if audio_slice.size >= int(SAMPLE_RATE * 0.15):
            words = self._engine.transcribe_segment(
                audio_slice,
                time_offset_s=offset_s,
                initial_prompt=prompt,
                fast_partial=False,
            )
        committed_copy: list[WordSpan] | None = None
        with self._live_lock:
            if words:
                if self._committed_words and offset_s < self._committed_words[-1].end_s:
                    self._committed_words = stitch_overlapping_words(self._committed_words, words, offset_s)
                else:
                    self._committed_words.extend(words)
                committed_copy = list(self._committed_words)
            if overlap_tail and actual_end > int(SAMPLE_RATE * effective_overlap_s):
                if last_speech_sample > start_sample:
                    anchor_end = min(actual_end, max(start_sample, last_speech_sample + int(SAMPLE_RATE * 0.35)))
                else:
                    anchor_end = actual_end
                min_forward = min(actual_end, start_sample + int(SAMPLE_RATE * 2.0))
                new_start = max(min_forward, anchor_end - int(SAMPLE_RATE * effective_overlap_s))
                self._active_start_sample = min(actual_end, new_start)
                self._speech_detected_in_active = bool(keep_speech_active)
                self._last_speech_ts = time.monotonic()
                if not keep_speech_active:
                    self._final_pause_partial_emitted = True
            else:
                self._active_start_sample = actual_end
                self._speech_detected_in_active = False
                self._final_pause_partial_emitted = True
            self._active_has_words = False
        if committed_copy is not None and self._on_committed_words is not None:
            try:
                self._on_committed_words(committed_copy)
            except Exception:
                pass
        self._emit_preview([])

    def _loop(self) -> None:
        last_partial_infer_s = 0.0
        while not self._stop_event.is_set():
            self._stop_event.wait(0.08)
            if self._stop_event.is_set():
                break

            now = time.monotonic()
            rms = self._recorder.get_recent_rms(int(SAMPLE_RATE * 0.16))
            with self._live_lock:
                total = self._recorder.total_samples
                if rms >= self.SILENCE_RMS_THRESHOLD:
                    self._speech_detected_in_active = True
                    self._last_speech_ts = now
                    self._last_speech_sample = total
                    self._final_pause_partial_emitted = False

                if not getattr(self._engine, "is_loaded", True):
                    # Keep sample 0 intact while cold ASR load warms in background so zero speech is dropped.
                    self._last_partial_ts = 0.0
                    continue

                active_start = self._active_start_sample
                active_samples = total - active_start
                active_s = active_samples / float(SAMPLE_RATE)
                silence_s = now - self._last_speech_ts
                live_on = self._live_preview_enabled
                speech_active = self._speech_detected_in_active
                has_committed = bool(self._committed_words)
                last_partial_ts = self._last_partial_ts
                last_speech_sample = self._last_speech_sample
                pause_partial_done = self._final_pause_partial_emitted

            if not live_on:
                if hasattr(self._engine, "transcribe_full_audio"):
                    if speech_active and (
                        active_s >= self.HIDDEN_BG_CHUNK_S
                        or (active_s >= self.HIDDEN_PAUSE_COMMIT_MIN_S and silence_s >= self.HIDDEN_PAUSE_SILENCE_S)
                    ):
                        if self._stop_event.is_set():
                            break
                        hit_pause = active_s < self.HIDDEN_BG_CHUNK_S
                        self._commit_slice(
                            total,
                            overlap_tail=True,
                            keep_speech_active=not hit_pause,
                            overlap_s=self.HIDDEN_BG_OVERLAP_S,
                        )
                    continue
                if speech_active and active_s >= self.MAX_ACTIVE_CHUNK_S:
                    if self._stop_event.is_set():
                        break
                    self._commit_slice(total, overlap_tail=True, keep_speech_active=True)
                continue

            if not speech_active:
                # Trim leading dead silence only once live transcription is actively catching up.
                keep_samples = int(SAMPLE_RATE * 0.4)
                if active_samples > keep_samples and has_committed and last_speech_sample <= active_start:
                    with self._live_lock:
                        self._active_start_sample = max(self._active_start_sample, total - keep_samples)
                continue

            if active_s >= self.MAX_ACTIVE_CHUNK_S:
                if self._stop_event.is_set():
                    break
                self._commit_slice(total, overlap_tail=True, keep_speech_active=True)
                with self._live_lock:
                    self._last_partial_ts = time.monotonic()
                continue

            if silence_s >= self.SEAL_AFTER_SILENCE_S and active_s >= 6.0:
                if self._stop_event.is_set():
                    break
                has_meaningful_speech = last_speech_sample > (active_start + int(SAMPLE_RATE * 1.5))
                self._commit_slice(
                    total,
                    overlap_tail=has_meaningful_speech,
                    keep_speech_active=False,
                )
                with self._live_lock:
                    self._last_partial_ts = time.monotonic()
                continue

            if silence_s >= self.PAUSE_IDLE_AFTER_S:
                if pause_partial_done or active_s < 0.45:
                    continue
                with self._live_lock:
                    self._last_partial_ts = now
                    self._final_pause_partial_emitted = True
                    slice_start = self._active_start_sample
                audio_slice, _ = self._recorder.get_audio_slice(slice_start, total)
                offset_s = slice_start / float(SAMPLE_RATE)
                t_inf = time.monotonic()
                partial_words = self._engine.transcribe_segment(
                    audio_slice,
                    time_offset_s=offset_s,
                    initial_prompt=self._recent_prompt(),
                    fast_partial=True,
                )
                last_partial_infer_s = time.monotonic() - t_inf
                with self._live_lock:
                    if partial_words:
                        self._active_has_words = True
                self._emit_preview(partial_words)
                continue

            effective_interval = max(self.PARTIAL_INTERVAL_S, last_partial_infer_s * 2.0)
            if (now - last_partial_ts) >= effective_interval and active_s >= 0.45:
                if self._stop_event.is_set():
                    break
                with self._live_lock:
                    self._last_partial_ts = now
                    slice_start = self._active_start_sample
                audio_slice, _ = self._recorder.get_audio_slice(slice_start, total)
                offset_s = slice_start / float(SAMPLE_RATE)
                t_inf = time.monotonic()
                partial_words = self._engine.transcribe_segment(
                    audio_slice,
                    time_offset_s=offset_s,
                    initial_prompt=self._recent_prompt(),
                    fast_partial=True,
                )
                last_partial_infer_s = time.monotonic() - t_inf
                with self._live_lock:
                    if partial_words:
                        self._active_has_words = True
                    elif not self._active_has_words and active_s > 3.5 and self._committed_words:
                        self._active_start_sample = max(
                            self._active_start_sample, total - int(SAMPLE_RATE * 1.2)
                        )
                self._emit_preview(partial_words)

    def finalize(self) -> tuple[str, list[WordSpan], float]:
        """Stop recording stream, wait for any in-flight engine load, and return raw words."""
        t_start = time.monotonic()
        self._stop_event.set()
        t_join = time.monotonic()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=8.0)
        join_ms = (time.monotonic() - t_join) * 1000.0

        full_audio = self._recorder.stop()
        self.last_full_audio = full_audio
        total_samples = int(full_audio.shape[0])
        duration_s = total_samples / float(SAMPLE_RATE)

        if duration_s >= 0.12 and not getattr(self._engine, "is_loaded", True):
            self._engine.load()

        with self._live_lock:
            active_start = self._active_start_sample
            committed_snapshot = list(self._committed_words)

        tail_ms = 0.0
        used_full_audio = False
        tail_samples = max(0, total_samples - active_start)

        if hasattr(self._engine, "transcribe_full_audio") and duration_s >= 0.12:
            # WHY: Recordings that finish before any hidden chunk commits (typically <35s)
            # or accumulate a >65s uncommitted tail run a single clean full-audio pass with
            # zero stitch seams. Longer recordings reuse committed chunks so Stop stays fast.
            if not committed_snapshot or tail_samples > int(SAMPLE_RATE * 65.0):
                used_full_audio = True
                t_tail = time.monotonic()
                final_words = self._engine.transcribe_full_audio(full_audio)
                tail_ms = (time.monotonic() - t_tail) * 1000.0
                self.last_finalize_stats = {
                    "join_ms": round(join_ms, 2),
                    "tail_ms": round(tail_ms, 2),
                    "total_ms": round((time.monotonic() - t_start) * 1000.0, 2),
                    "used_full_audio": True,
                    "tail_samples": total_samples,
                }
                raw_text = words_to_plain_text(final_words)
                return raw_text, final_words, duration_s

        if total_samples > active_start:
            tail = full_audio[active_start:total_samples]
            if tail.size >= int(SAMPLE_RATE * 0.12):
                offset_s = active_start / float(SAMPLE_RATE)
                t_tail = time.monotonic()
                tail_words = self._engine.transcribe_segment(
                    tail,
                    time_offset_s=offset_s,
                    initial_prompt=" ".join(w.text for w in committed_snapshot[-32:]) if committed_snapshot else None,
                    fast_partial=False,
                )
                tail_ms = (time.monotonic() - t_tail) * 1000.0
                if committed_snapshot and offset_s < committed_snapshot[-1].end_s:
                    committed_snapshot = stitch_overlapping_words(
                        committed_snapshot, tail_words, offset_s
                    )
                else:
                    committed_snapshot.extend(tail_words)

        self.last_finalize_stats = {
            "join_ms": round(join_ms, 2),
            "tail_ms": round(tail_ms, 2),
            "total_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            "used_full_audio": used_full_audio,
            "tail_samples": tail_samples,
        }
        raw_text = words_to_plain_text(committed_snapshot)
        return raw_text, committed_snapshot, duration_s

    def cancel(self) -> None:
        """Stop recording and worker thread immediately without loading or running ASR."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._recorder.stop()
        self.last_full_audio = None
