"""Isolated background worker process for GIL-free ASR model loading and inference."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np

from ptater.audio import SAMPLE_RATE
from ptater.config import get_app_data_dir
from ptater.cuda_env import configure_cuda_dlls

_LOG = logging.getLogger("ptater")
_HEADER_STRUCT = struct.Struct(">II")
_TOKEN_ENV = "PTATER_ASR_TOKEN"


def _configure_worker_logging() -> None:
    """Attach rotating file handler inside the ASR subprocess so warnings reach ptater.log."""
    if _LOG.handlers:
        return
    try:
        from logging.handlers import RotatingFileHandler

        log_path = get_app_data_dir() / "ptater.log"
        handler = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [asr] %(message)s"))
        _LOG.addHandler(handler)
        _LOG.setLevel(logging.INFO)
    except Exception:
        pass


def _read_stderr_tail(path: Path | None, max_chars: int = 400) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        data = path.read_text(encoding="utf-8", errors="replace").strip()
        return data[-max_chars:] if len(data) > max_chars else data
    except OSError:
        return ""


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n <= 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise EOFError("ASR worker socket closed unexpectedly")
        got += chunk
    return bytes(buf)


def _send_frame(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    sock.sendall(_HEADER_STRUCT.pack(len(hdr_bytes), len(payload)))
    sock.sendall(hdr_bytes)
    if payload:
        sock.sendall(payload)


def _recv_frame(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    hdr_len, payload_len = _HEADER_STRUCT.unpack(_recv_exact(sock, _HEADER_STRUCT.size))
    hdr_raw = _recv_exact(sock, hdr_len)
    header = json.loads(hdr_raw.decode("utf-8"))
    payload = _recv_exact(sock, payload_len) if payload_len > 0 else b""
    return header, payload


def _encode_words(words) -> list[list[Any]]:
    return [
        [w.text, float(w.start_s), float(w.end_s), bool(w.attach_prev), w.confidence]
        for w in words
    ]


def _decode_words(raw_words: Any) -> list:
    from ptater.transcriber import WordSpan

    if not isinstance(raw_words, list):
        return []
    out: list[WordSpan] = []
    for item in raw_words:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            attach = bool(item[3]) if len(item) >= 4 else False
            conf = float(item[4]) if len(item) >= 5 and item[4] is not None else None
            out.append(
                WordSpan(
                    text=str(item[0]),
                    start_s=float(item[1]),
                    end_s=float(item[2]),
                    attach_prev=attach,
                    confidence=conf,
                )
            )
    return out


def run_asr_worker(port: int, engine_kind: str, model_name: str) -> int:
    """Entry point for the dedicated ASR subprocess communicating over loopback TCP."""
    _configure_worker_logging()
    configure_cuda_dlls()
    expected_token = os.environ.get(_TOKEN_ENV, "")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(("127.0.0.1", int(port)))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _send_frame(sock, {"op": "hello", "token": expected_token})

        from ptater.transcriber import ParakeetEngine, WhisperEngine

        if str(engine_kind).strip().lower() == "whisper":
            engine: ParakeetEngine | WhisperEngine = WhisperEngine(model_name)
        else:
            engine = ParakeetEngine(model_name)

        while True:
            try:
                header, payload = _recv_frame(sock)
            except EOFError:
                break

            op = str(header.get("op") or "")
            try:
                if op == "load":
                    engine.load()
                    _send_frame(sock, {"ok": True, "device": engine.device})
                elif op == "transcribe_segment":
                    audio = np.frombuffer(payload, dtype=np.float32).copy()
                    words = engine.transcribe_segment(
                        audio,
                        time_offset_s=float(header.get("time_offset_s", 0.0)),
                        initial_prompt=header.get("initial_prompt"),
                        fast_partial=bool(header.get("fast_partial", False)),
                    )
                    _send_frame(sock, {"ok": True, "words": _encode_words(words)})
                elif op == "transcribe_full_audio":
                    audio = np.frombuffer(payload, dtype=np.float32).copy()
                    if hasattr(engine, "transcribe_full_audio"):
                        words = engine.transcribe_full_audio(audio)
                    else:
                        words = engine.transcribe_segment(audio, time_offset_s=0.0)
                    _send_frame(sock, {"ok": True, "words": _encode_words(words)})
                elif op == "unload":
                    engine.unload()
                    _send_frame(sock, {"ok": True})
                elif op == "shutdown":
                    engine.unload()
                    _send_frame(sock, {"ok": True})
                    break
                else:
                    _send_frame(sock, {"ok": False, "error": f"Unknown op: {op}"})
            except Exception as exc:
                _send_frame(sock, {"ok": False, "error": str(exc)})
    except Exception:
        return 1
    finally:
        try:
            sock.close()
        except Exception:
            pass
    return 0


class SubprocessASREngine:
    """Thread-safe proxy executing ASR load and inference inside a separate OS process."""

    def __init__(self, engine_kind: str, model_name: str) -> None:
        self.engine_kind = "whisper" if str(engine_kind).strip().lower() == "whisper" else "parakeet"
        default_model = "large-v3-turbo" if self.engine_kind == "whisper" else "nemo-parakeet-tdt-0.6b-v2"
        self.model_name = model_name or default_model
        self._loaded = False
        self._device = "cuda" if self.engine_kind == "whisper" else "cpu"
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._stderr_path: Path | None = None
        self._io_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._load_gen = 0
        self.last_used_ts = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._proc is not None and self._proc.poll() is None

    @property
    def device(self) -> str:
        return self._device

    def ensure_model_files_on_disk(self, on_status: Callable[[str], None] | None = None) -> Path:
        """Verify or download model files on disk without loading weights into VRAM."""
        from ptater.transcriber import ParakeetEngine, WhisperEngine

        local = (
            WhisperEngine(self.model_name)
            if self.engine_kind == "whisper"
            else ParakeetEngine(self.model_name)
        )
        return local.ensure_model_files_on_disk(on_status=on_status)

    def _build_worker_cmd(self, port: int) -> list[str]:
        if getattr(sys, "frozen", False):
            return [
                sys.executable,
                "--asr-worker",
                "--port",
                str(port),
                "--engine",
                self.engine_kind,
                "--model",
                self.model_name,
            ]
        return [
            sys.executable,
            "-m",
            "ptater",
            "--asr-worker",
            "--port",
            str(port),
            "--engine",
            self.engine_kind,
            "--model",
            self.model_name,
        ]

    def _terminate_worker_locked(self) -> None:
        sock = self._sock
        proc = self._proc
        stderr_path = self._stderr_path
        self._sock = None
        self._proc = None
        self._stderr_path = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.5)
            except Exception:
                pass
        if stderr_path is not None:
            try:
                stderr_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _spawn_worker_locked(self) -> None:
        self._terminate_worker_locked()
        token = secrets.token_hex(16)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        stderr_path: Path | None = None
        stderr_fh = None
        spawn_failed = False
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            port = int(srv.getsockname()[1])
            srv.listen(1)
            srv.settimeout(15.0)

            env = os.environ.copy()
            env["PYTHONNOUSERSITE"] = "1"
            env[_TOKEN_ENV] = token

            fd, tmp_name = tempfile.mkstemp(prefix="ptater_asr_err_", suffix=".log")
            stderr_path = Path(tmp_name)
            stderr_fh = os.fdopen(fd, "w", encoding="utf-8", errors="replace")

            kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": stderr_fh,
                "env": env,
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            proc = subprocess.Popen(self._build_worker_cmd(port), **kwargs)
            conn, _addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(15.0)
            hello, _ = _recv_frame(conn)
            if hello.get("op") != "hello" or not secrets.compare_digest(
                str(hello.get("token") or ""), token
            ):
                conn.close()
                proc.kill()
                raise RuntimeError("ASR worker failed handshake authentication.")
            conn.settimeout(120.0)
            self._proc = proc
            self._sock = conn
            self._stderr_path = stderr_path
        except Exception as exc:
            spawn_failed = True
            if stderr_fh is not None:
                try:
                    stderr_fh.close()
                except Exception:
                    pass
                stderr_fh = None
            err_tail = _read_stderr_tail(stderr_path)
            if err_tail:
                _LOG.warning("ASR worker spawn failed (%s): %s", exc, err_tail)
            self._terminate_worker_locked()
            raise
        finally:
            if stderr_fh is not None:
                try:
                    stderr_fh.close()
                except Exception:
                    pass
            if spawn_failed and stderr_path is not None:
                try:
                    stderr_path.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                srv.close()
            except Exception:
                pass

    def _request_locked(self, header: dict[str, Any], payload: bytes = b"") -> dict[str, Any]:
        if self._sock is None or self._proc is None or self._proc.poll() is not None:
            raise ConnectionError("ASR worker is not running")
        _send_frame(self._sock, header, payload)
        resp, _ = _recv_frame(self._sock)
        if not resp.get("ok"):
            raise RuntimeError(str(resp.get("error") or "ASR worker operation failed"))
        return resp

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._gen_lock:
            gen = self._load_gen
        with self._load_lock:
            if self.is_loaded:
                return
            with self._gen_lock:
                if gen != self._load_gen:
                    return
            if on_status:
                on_status(f"Loading {self.model_name}...")
            with self._io_lock:
                with self._gen_lock:
                    if gen != self._load_gen:
                        return
                self._spawn_worker_locked()
                try:
                    resp = self._request_locked({"op": "load"})
                except Exception:
                    self._terminate_worker_locked()
                    self._loaded = False
                    raise
                with self._gen_lock:
                    if gen != self._load_gen:
                        self._terminate_worker_locked()
                        self._loaded = False
                        return
                    self._loaded = True
                    self._device = str(resp.get("device") or self._device)
                    self.last_used_ts = time.monotonic()
                    _LOG.info(
                        "ASR worker ready: engine=%s model=%s device=%s",
                        self.engine_kind,
                        self.model_name,
                        self._device,
                    )

    def unload(self) -> None:
        with self._gen_lock:
            self._load_gen += 1
            self._loaded = False
        with self._io_lock:
            self._terminate_worker_locked()

    def _run_transcribe(
        self,
        op: str,
        audio_np: np.ndarray,
        header_extra: dict[str, Any] | None = None,
    ) -> list:
        if audio_np.size < int(SAMPLE_RATE * 0.12):
            return []
        mono = np.ascontiguousarray(audio_np, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(mono)):
            mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
        if float(np.max(np.abs(mono))) < 0.0008:
            return []

        payload = mono.tobytes()
        header: dict[str, Any] = {"op": op}
        if header_extra:
            header.update(header_extra)

        for attempt in range(2):
            if not self.is_loaded:
                self.load()
            with self._io_lock:
                if not self._loaded or self._sock is None or self._proc is None or self._proc.poll() is not None:
                    self._loaded = False
                    if attempt == 0:
                        continue
                    return []
                try:
                    self.last_used_ts = time.monotonic()
                    resp = self._request_locked(header, payload)
                    return _decode_words(resp.get("words"))
                except (EOFError, OSError, ConnectionError) as exc:
                    _LOG.warning("ASR worker connection lost (%s); restarting once", exc)
                    self._terminate_worker_locked()
                    self._loaded = False
                    if attempt == 1:
                        raise
        return []

    def transcribe_segment(
        self,
        audio_np: np.ndarray,
        time_offset_s: float = 0.0,
        initial_prompt: str | None = None,
        fast_partial: bool = False,
    ) -> list:
        return self._run_transcribe(
            "transcribe_segment",
            audio_np,
            {
                "time_offset_s": float(time_offset_s),
                "initial_prompt": initial_prompt,
                "fast_partial": bool(fast_partial),
            },
        )


class SubprocessParakeetEngine(SubprocessASREngine):
    """Isolated Parakeet engine exposing full-audio single-pass decoding parity."""

    def __init__(self, model_name: str = "nemo-parakeet-tdt-0.6b-v2") -> None:
        super().__init__("parakeet", model_name)

    def transcribe_full_audio(self, full_audio: np.ndarray) -> list:
        return self._run_transcribe("transcribe_full_audio", full_audio)
