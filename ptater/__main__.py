"""CLI entry point for P-Tater."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONNOUSERSITE", "1")

import argparse
import multiprocessing
import time

from ptater import win32_api
from ptater.cuda_env import configure_cuda_dlls, ensure_cuda_runtime, is_cublas_available


def _attach_parent_console_if_needed() -> None:
    """Attach stdout/stderr to the parent terminal when a frozen Windows GUI exe runs CLI flags."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return
    if sys.stdout is not None:
        return
    try:
        if win32_api.attach_parent_console():
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
    except Exception:
        pass


def _cmd_check_env() -> int:
    import ctranslate2
    from ptater import __app_name__, __version__
    from ptater.cleaner import load_spacy_model
    from ptater.denoiser import NoiseSuppressor
    from ptater.targeting import capture_focused_target

    print(f"{__app_name__} v{__version__}")
    print(f"Python: {sys.executable}")
    cuda_count = int(ctranslate2.get_cuda_device_count())
    print(f"CUDA available: {cuda_count > 0}")
    if cuda_count > 0:
        print(f"CUDA devices: {cuda_count}")
        ensure_cuda_runtime()
        print(f"cuBLAS ready: {is_cublas_available()}")
    from faster_whisper import WhisperModel  # noqa: F401
    import onnx_asr  # noqa: F401
    import PySide6  # noqa: F401

    nlp = load_spacy_model("en_core_web_sm")
    print(f"spaCy model ready: {nlp.meta.get('name')} v{nlp.meta.get('version')}")

    denoiser = NoiseSuppressor()
    denoiser.load()
    print("DeepFilterNet3 denoiser ready")

    snap = capture_focused_target()
    if sys.platform.startswith("linux"):
        from ptater.platform_linux import probe_linux_tools

        info = probe_linux_tools()
        print(f"Linux session type: {info['session_type']}")
        print(f"Clipboard tools: read={info['clipboard_read_tool']} write={info['clipboard_write_tool']}")
        print(f"Paste tool: {info['paste_tool']} | Window tool: {info['window_tool']}")
        if info["paste_tool"] == "ydotool":
            print(f"ydotoold running: {info['ydotoold_running']}")
            if not info["ydotoold_running"]:
                print("Hint: start ydotoold so ydotool can simulate Ctrl+V on Wayland.")
        print(f"evdev available: {info['evdev_available']} | /dev/input readable: {info['input_readable']}")
        print(f"Linux target probe: {snap.display_label if snap else 'none'}")
    else:
        print(f"UIA/Win32 target probe: {snap.display_label if snap else 'none'}")
    print("Environment check OK.")
    return 0


def _cmd_download_models() -> int:
    from ptater.cleaner import PurposeBuiltCleaner
    from ptater.config import load_config
    from ptater.denoiser import NoiseSuppressor
    from ptater.transcriber import create_asr_engine

    cfg = load_config()
    asr = create_asr_engine(cfg)
    print(f"Downloading / verifying speech model: {asr.model_name}")
    asr.load()
    print(f"Speech engine ready on device={asr.device}")
    asr.unload()

    print("Verifying spaCy en_core_web_sm...")
    cleaner = PurposeBuiltCleaner()
    cleaner.load()
    print("Verifying DeepFilterNet3 ONNX denoiser...")
    denoiser = NoiseSuppressor()
    denoiser.load()
    print("DeepFilterNet3 denoiser ready.")
    return 0


def _cmd_test_pipeline() -> int:
    import numpy as np
    from ptater.cleaner import PurposeBuiltCleaner
    from ptater.config import load_config
    from ptater.transcriber import WordSpan, create_asr_engine

    cfg = load_config()
    print("=== Stage 1: Speech Recognition Smoke Test ===")
    asr = create_asr_engine(cfg)
    t0 = time.monotonic()
    asr.load()
    print(f"Loaded {asr.model_name} on {asr.device} in {time.monotonic() - t0:.2f}s")
    silent = np.zeros((16000,), dtype=np.float32)
    words = asr.transcribe_segment(silent)
    print(f"Inference on 1.0s synthetic buffer returned {len(words)} words (expected 0).")
    asr.unload()

    print("\n=== Stage 2: Purpose-Built spaCy Verbatim Cleanup Benchmark ===")
    cleaner = PurposeBuiltCleaner()
    t1 = time.monotonic()
    cleaner.load()
    print(f"Loaded spaCy en_core_web_sm in {(time.monotonic() - t1) * 1000:.1f}ms")

    long_words: list[WordSpan] = []
    t_cursor = 0.0
    sample_sentences = [
        "um I really hate when this thing cuts me off like every single time",
        "I try to explain a complicated architecture bug to the agent you know",
        "it just drops half of what I said and rewrites the rest into one sterile sentence",
        "that completely removes my intent and makes me repeat myself three times",
    ]
    for _ in range(9):
        for s_idx, sent in enumerate(sample_sentences):
            for w in sent.split():
                long_words.append(WordSpan(w, t_cursor, t_cursor + 0.18))
                t_cursor += 0.20
            t_cursor += 1.05 if s_idx < 3 else 2.1

    fixtures: list[tuple[str, str, list[WordSpan] | None]] = [
        (
            "Short sentence benchmark",
            "Oh interesting, I'm glad it actually works",
            None,
        ),
        (
            "Simile vs filler like",
            "um this thing acts like a broken clock, like, uh it never syncs",
            None,
        ),
        (
            "Stutters and fillers",
            "I I think, you know, we need to fix the the config",
            None,
        ),
        (
            "Deliberate 3-sentence reiteration",
            "I am furious about this limit it cuts me off every time it completely ruins my train of thought",
            [
                WordSpan("I", 0.0, 0.1), WordSpan("am", 0.1, 0.2), WordSpan("furious", 0.2, 0.6),
                WordSpan("about", 0.6, 0.8), WordSpan("this", 0.8, 1.0), WordSpan("limit", 1.0, 1.3),
                WordSpan("it", 2.3, 2.4), WordSpan("cuts", 2.4, 2.6), WordSpan("me", 2.6, 2.7),
                WordSpan("off", 2.7, 2.9), WordSpan("every", 2.9, 3.1), WordSpan("time", 3.1, 3.4),
                WordSpan("it", 5.4, 5.5), WordSpan("completely", 5.5, 5.9), WordSpan("ruins", 5.9, 6.2),
                WordSpan("my", 6.2, 6.3), WordSpan("train", 6.3, 6.5), WordSpan("of", 6.5, 6.6),
                WordSpan("thought", 6.6, 6.9),
            ],
        ),
        (
            "Trail-off and abrupt cut-off",
            "I was going to check the actually never mind let's open settings",
            [
                WordSpan("I", 0.0, 0.1), WordSpan("was", 0.1, 0.3), WordSpan("going", 0.3, 0.5),
                WordSpan("to", 0.5, 0.6), WordSpan("check", 0.6, 0.8), WordSpan("the", 0.8, 0.9),
                WordSpan("actually", 1.9, 2.3), WordSpan("never", 2.3, 2.5), WordSpan("mind", 2.5, 2.8),
                WordSpan("let's", 4.7, 4.9), WordSpan("open", 4.9, 5.1), WordSpan("settings", 5.1, 5.4),
            ],
        ),
        (
            f"Long monologue ({len(long_words)} words)",
            " ".join(w.text for w in long_words),
            long_words,
        ),
    ]

    for name, raw, spans in fixtures:
        res = cleaner.clean(raw, words=spans)
        print(f"\n[{name}] ({res.elapsed_s * 1000:.1f}ms)")
        print(f"  CLEAN: {res.text!r}")

    print("\nPipeline test finished cleanly.")
    return 0


def main() -> int:
    multiprocessing.freeze_support()
    if "--asr-worker" in sys.argv:
        parser = argparse.ArgumentParser(prog="ptater")
        parser.add_argument("--asr-worker", action="store_true")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--engine", type=str, default="parakeet")
        parser.add_argument("--model", type=str, default="nemo-parakeet-tdt-0.6b-v2")
        args = parser.parse_args()
        from ptater.asr_worker import run_asr_worker

        return run_asr_worker(args.port, args.engine, args.model)

    configure_cuda_dlls()
    if len(sys.argv) > 1:
        _attach_parent_console_if_needed()
    parser = argparse.ArgumentParser(prog="ptater", description="P-Tater local desktop dictation")
    parser.add_argument("--check-env", action="store_true", help="Verify CUDA, packages, spaCy, and platform hooks")
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Pre-download configured speech model and verify spaCy",
    )
    parser.add_argument("--test-pipeline", action="store_true", help="Run headless GPU + spaCy verification suite")
    args = parser.parse_args()

    if args.check_env:
        return _cmd_check_env()
    if args.download_models:
        return _cmd_download_models()
    if args.test_pipeline:
        return _cmd_test_pipeline()

    from ptater.app import run_tray_app

    return run_tray_app()


if __name__ == "__main__":
    raise SystemExit(main())
