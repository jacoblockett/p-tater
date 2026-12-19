"""Managed llama-server subprocess lifecycle, provisioning, and keep-alive HTTP client."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import http.client
import json
import logging
import os
from pathlib import Path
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
from ptater.config import get_app_data_dir
from ptater.http_utils import stream_download
from ptater.vram_guard import query_nvidia_vram_mb

_LOG = logging.getLogger("ptater")
_LLAMA_PROVISION_LOCK = threading.Lock()
_GGUF_DOWNLOAD_LOCK = threading.Lock()
_ACTIVE_SERVERS_LOCK = threading.Lock()
_ACTIVE_SERVERS: set[LlamaServerProcess] = set()
_WIN_JOB_HANDLE: int | None = None
_WIN_JOB_INIT = False
_LLAMA_KEEP_EXES = {"llama-server.exe", "llama-server"}

DEFAULT_LOOKBACK_REPO = "bartowski/Qwen2.5-14B-Instruct-GGUF"
DEFAULT_LOOKBACK_GGUF = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
# WHY: Benchmarked on RTX 3090 Ti (none: 79.4 tok/s vs ngram-simple: 79.1, ngram-mod: 75.9,
# ngram-map-k: 76.3). Speculative decoding added overhead without beating plain greedy decode.
DEFAULT_SPEC_TYPE = "none"


@dataclass(frozen=True)
class LlamaCompletionStats:
    """Timing telemetry returned by llama-server /completion."""

    prompt_n: int = 0
    cache_n: int = 0
    predicted_n: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    tok_per_s: float = 0.0


@dataclass(frozen=True)
class LlamaCompletionResult:
    """Parsed content and timing telemetry from a llama-server /completion call."""

    content: str
    stats: LlamaCompletionStats


def _parse_completion_stats(data: dict[str, Any]) -> LlamaCompletionStats:
    timings = data.get("timings")
    if not isinstance(timings, dict):
        return LlamaCompletionStats()
    prompt_n = int(timings.get("prompt_n") or 0)
    cache_n = int(timings.get("cache_n") or 0)
    predicted_n = int(timings.get("predicted_n") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    predicted_ms = float(timings.get("predicted_ms") or 0.0)
    tok_per_s = float(timings.get("predicted_per_second") or 0.0)
    if tok_per_s <= 0.0 and predicted_n > 0 and predicted_ms > 0.0:
        tok_per_s = predicted_n / (predicted_ms / 1000.0)
    return LlamaCompletionStats(
        prompt_n=prompt_n,
        cache_n=cache_n,
        predicted_n=predicted_n,
        prompt_ms=prompt_ms,
        predicted_ms=predicted_ms,
        tok_per_s=tok_per_s,
    )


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


def ensure_local_llama_server(
    *,
    backend: str = "cuda",
    on_status: Callable[[str], None] | None = None,
) -> Path | None:
    """Provision official prebuilt llama-server CUDA or Vulkan binaries on demand."""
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

            ua = f"P-Tater/{__version__}"
            for url, expected_sha in [item for item in (main_asset, cudart_asset) if item is not None]:
                with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
                    tmp_zip = Path(tmp.name)
                try:
                    stream_download(url, tmp_zip, user_agent=ua, timeout=120.0, expected_sha256=expected_sha)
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
    """Download quantized GGUF model into non-symlinked app data models/llm directory."""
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


def _get_win_job_handle() -> int | None:
    global _WIN_JOB_HANDLE, _WIN_JOB_INIT
    if os.name != "nt":
        return None
    if not _WIN_JOB_INIT:
        _WIN_JOB_INIT = True
        _WIN_JOB_HANDLE = win32_api.create_kill_on_close_job()
    return _WIN_JOB_HANDLE


def _read_stderr_tail(path: Path | None, max_chars: int = 400) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return text[-max_chars:] if len(text) > max_chars else text
    except OSError:
        return ""


def _safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _cleanup_all_llama_servers() -> None:
    with _ACTIVE_SERVERS_LOCK:
        servers = list(_ACTIVE_SERVERS)
    for srv in servers:
        try:
            srv.unload()
        except Exception:
            pass


atexit.register(_cleanup_all_llama_servers)


class LlamaServerProcess:
    """Lifecycle manager with single-slot KV cache, fast-flag diagnostics, and keep-alive HTTP."""

    def __init__(
        self,
        repo_id: str,
        filename: str,
        *,
        ctx_size: int = 4096,
        backend: str = "cuda",
        spec_type: str = DEFAULT_SPEC_TYPE,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.ctx_size = int(ctx_size)
        self.backend = str(backend or "cuda").strip().lower()
        self.spec_type = str(spec_type or DEFAULT_SPEC_TYPE).strip().lower()
        self._load_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._http_lock = threading.Lock()
        self._http_conn: http.client.HTTPConnection | None = None
        self._http_port: int | None = None
        self._stderr_path: Path | None = None
        self._gen = 0
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.fast_flags_active = False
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

    def _effective_ctx_size(self) -> int:
        eff = self.ctx_size
        if self.backend == "cuda" and "14b" in (self.filename or "").lower() and eff > 4096:
            info = query_nvidia_vram_mb()
            if info is not None and info[2] < 10500.0:
                _LOG.warning(
                    "Free VRAM is %.0f MiB for %s; clamping ctx_size from %d to 4096 to avoid WDDM spilling",
                    info[2],
                    self.filename,
                    eff,
                )
                eff = 4096
        return eff

    def _build_launch_cmd(
        self,
        exe: Path,
        gguf: Path,
        port: int,
        *,
        use_fast_flags: bool = True,
        ctx_size: int | None = None,
    ) -> list[str]:
        # WHY: These flags (-fa on, -ctk/-ctv q8_0, -np 1) are zero-quality-risk speed
        # wins: single-slot preserves prompt KV cache across sequential blocks, and
        # Flash Attention + Q8 KV cache speed up inference and reduce VRAM footprint
        # without altering block boundaries or transcript fidelity.
        eff_ctx = self.ctx_size if ctx_size is None else int(ctx_size)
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
            "-np",
            "1",
            "-c",
            str(eff_ctx),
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
                ]
            )
            if self.spec_type and self.spec_type != "none":
                cmd.extend(["--spec-type", self.spec_type])
        cmd.append("--log-disable")
        return cmd

    def _close_http_conn(self) -> None:
        with self._http_lock:
            conn = self._http_conn
            self._http_conn = None
            self._http_port = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def post_completion(
        self,
        payload_dict: dict[str, Any],
        *,
        timeout_s: float = 25.0,
    ) -> LlamaCompletionResult:
        """POST to /completion over a persistent keep-alive HTTP connection."""
        port = self.current_port()
        if not port:
            raise RuntimeError(self.last_error or "llama-server port unavailable")
        body = json.dumps(payload_dict).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}

        last_exc: Exception | None = None
        for attempt in range(2):
            with self._http_lock:
                if self._http_conn is None or self._http_port != port:
                    if self._http_conn is not None:
                        try:
                            self._http_conn.close()
                        except Exception:
                            pass
                    self._http_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
                    self._http_port = port
                else:
                    self._http_conn.timeout = timeout_s
                conn = self._http_conn
                try:
                    conn.request("POST", "/completion", body=body, headers=headers)
                    resp = conn.getresponse()
                    raw_body = resp.read()
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    data = json.loads(raw_body.decode("utf-8"))
                    self.touch()
                    content = str(data.get("content", "") or "")
                    stats = _parse_completion_stats(data)
                    return LlamaCompletionResult(content=content, stats=stats)
                except (
                    http.client.RemoteDisconnected,
                    http.client.HTTPException,
                    BrokenPipeError,
                    ConnectionResetError,
                    OSError,
                ) as exc:
                    last_exc = exc
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._http_conn = None
                    self._http_port = None
                    if attempt == 0:
                        continue
                    raise
        raise last_exc if last_exc is not None else RuntimeError("llama-server completion failed")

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

            eff_ctx = self._effective_ctx_size()
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            for launch_try in range(3):
                with self._state_lock:
                    if my_gen != self._gen:
                        self.last_error = "cancelled"
                        return False

                use_fast = launch_try == 0
                port = _pick_free_local_port()
                cmd = self._build_launch_cmd(
                    exe,
                    gguf,
                    port,
                    use_fast_flags=use_fast,
                    ctx_size=eff_ctx,
                )
                stderr_path: Path | None = None
                stderr_fh = None
                try:
                    fd, tmp_name = tempfile.mkstemp(prefix="ptater_llama_err_", suffix=".log")
                    stderr_path = Path(tmp_name)
                    stderr_fh = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=stderr_fh,
                        creationflags=flags,
                    )
                except OSError as exc:
                    if stderr_fh is not None:
                        stderr_fh.close()
                    _safe_unlink(stderr_path)
                    self.last_error = str(exc)
                    return False

                win32_api.assign_pid_to_job(_get_win_job_handle(), proc.pid)

                deadline = time.monotonic() + 30.0
                ready = False
                exited_early = False
                try:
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
                finally:
                    if stderr_fh is not None:
                        try:
                            stderr_fh.close()
                        except Exception:
                            pass

                if ready:
                    with self._state_lock:
                        if my_gen != self._gen:
                            self._terminate_proc(proc)
                            _safe_unlink(stderr_path)
                            self.last_error = "cancelled"
                            return False
                        self.proc = proc
                        self.port = port
                        self._stderr_path = stderr_path
                        self.fast_flags_active = use_fast
                        self.last_used_ts = time.monotonic()
                    with _ACTIVE_SERVERS_LOCK:
                        _ACTIVE_SERVERS.add(self)
                    _LOG.info(
                        "llama-server ready: model=%s backend=%s ctx=%d fast_flags=%s spec=%s port=%d",
                        self.filename,
                        self.backend,
                        eff_ctx,
                        use_fast,
                        self.spec_type if use_fast else "none",
                        port,
                    )
                    return True

                err_tail = _read_stderr_tail(stderr_path)
                self._terminate_proc(proc)
                _safe_unlink(stderr_path)
                if exited_early and launch_try < 2:
                    if use_fast:
                        _LOG.warning(
                            "llama-server fast-flag launch failed (rc=%s); retrying safely: %s",
                            proc.returncode,
                            err_tail,
                        )
                    else:
                        _LOG.warning(
                            "llama-server launch attempt %d failed (rc=%s): %s",
                            launch_try + 1,
                            proc.returncode,
                            err_tail,
                        )
                    time.sleep(0.05)
                    continue
                if not exited_early:
                    self.last_error = "llama-server startup timeout"
                    _LOG.warning("llama-server startup timeout on %s: %s", self.filename, err_tail)
                return False
            return False

    def unload(self) -> None:
        self._close_http_conn()
        with self._state_lock:
            self._gen += 1
            proc = self.proc
            stderr_path = self._stderr_path
            self.proc = None
            self.port = None
            self._stderr_path = None
            self.fast_flags_active = False
        with _ACTIVE_SERVERS_LOCK:
            _ACTIVE_SERVERS.discard(self)
        if proc is not None:
            self._terminate_proc(proc)
        _safe_unlink(stderr_path)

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
        spec_type: str = DEFAULT_SPEC_TYPE,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.backend = str(backend or "cuda").strip().lower()
        self._server = LlamaServerProcess(
            repo_id,
            filename,
            ctx_size=ctx_size,
            backend=self.backend,
            spec_type=spec_type,
        )

    @property
    def _port(self) -> int | None:
        return self._server.current_port()

    @property
    def is_loaded(self) -> bool:
        return self._server.is_loaded

    @property
    def fast_flags_active(self) -> bool:
        return self._server.fast_flags_active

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


_LlamaServerProcess = LlamaServerProcess
