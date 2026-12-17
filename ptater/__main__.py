"""CLI entry point for P-Tater."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONNOUSERSITE", "1")

from ptater.cuda_env import configure_cuda_dlls

configure_cuda_dlls()

import argparse
import time


def _cmd_check_env() -> int:
    import torch
    from ptater import __app_name__, __version__
    from ptater.targeting import capture_focused_target

    print(f"{__app_name__} v{__version__}")
    print(f"Python: {sys.executable}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    from faster_whisper import WhisperModel  # noqa: F401
    import transformers  # noqa: F401
    import PySide6  # noqa: F401

    snap = capture_focused_target()
    print(f"UIA/Win32 target probe: {snap.display_label if snap else 'none'}")
    print("Environment check OK.")
    return 0


def _cmd_download_models() -> int:
    from ptater.cleaner import Stage2Cleaner
    from ptater.config import load_config
    from ptater.transcriber import WhisperEngine

    cfg = load_config()
    print(f"Downloading / verifying Whisper model: {cfg.whisper_model}")
    whisper = WhisperEngine(cfg.whisper_model)
    whisper.load()
    print(f"Whisper ready on device={whisper.device}")
    whisper.unload()

    print(f"Downloading / verifying cleanup model: {cfg.cleanup_model}")
    cleaner = Stage2Cleaner(cfg.cleanup_model)
    cleaner.load()
    print("Stage 2 cleaner ready on CUDA.")
    cleaner.unload()
    return 0


def _cmd_test_pipeline() -> int:
    import numpy as np
    from ptater.cleaner import Stage2Cleaner
    from ptater.config import load_config
    from ptater.transcriber import WhisperEngine, WordSpan

    cfg = load_config()
    print("=== Stage 1: Whisper CUDA Smoke Test ===")
    whisper = WhisperEngine(cfg.whisper_model)
    t0 = time.monotonic()
    whisper.load()
    print(f"Loaded {cfg.whisper_model} on {whisper.device} in {time.monotonic() - t0:.2f}s")
    silent = np.zeros((16000,), dtype=np.float32)
    words = whisper.transcribe_segment(silent)
    print(f"Inference on 1.0s synthetic buffer returned {len(words)} words (expected 0).")
    whisper.unload()

    print("\n=== Stage 2: Qwen3 Verbatim Cleanup + Guardrail Test ===")
    cleaner = Stage2Cleaner(cfg.cleanup_model)
    t1 = time.monotonic()
    cleaner.load()
    print(f"Loaded {cfg.cleanup_model} in {time.monotonic() - t1:.2f}s")

    long_monologue_words: list[WordSpan] = []
    t_cursor = 0.0
    sample_sentences = [
        "um I really hate when this thing cuts me off like every single time",
        "I try to explain a complicated architecture bug to the agent you know",
        "it just drops half of what I said and rewrites the rest into one sterile sentence",
        "that completely removes my intent and makes me repeat myself three times",
    ]
    for rep in range(7):
        for s_idx, sent in enumerate(sample_sentences):
            for w in sent.split():
                long_monologue_words.append(WordSpan(w, t_cursor, t_cursor + 0.18))
                t_cursor += 0.20
            t_cursor += 1.05 if s_idx < 3 else 2.1

    fixtures: list[tuple[str, list[WordSpan]]] = [
        (
            "Short sentence benchmark",
            [
                WordSpan("Oh", 0.0, 0.2),
                WordSpan("interesting,", 0.2, 0.5),
                WordSpan("I'm", 0.55, 0.7),
                WordSpan("glad", 0.7, 0.9),
                WordSpan("it", 0.9, 1.0),
                WordSpan("actually", 1.0, 1.3),
                WordSpan("works", 1.3, 1.6),
            ],
        ),
        (
            "Simile vs filler like",
            [
                WordSpan("um", 0.0, 0.2),
                WordSpan("this", 0.3, 0.5),
                WordSpan("thing", 0.5, 0.7),
                WordSpan("acts", 0.7, 0.9),
                WordSpan("like", 0.9, 1.1),
                WordSpan("a", 1.1, 1.2),
                WordSpan("broken", 1.2, 1.5),
                WordSpan("clock", 1.5, 1.8),
                WordSpan("like", 2.0, 2.2),
                WordSpan("uh", 2.3, 2.5),
                WordSpan("it", 2.6, 2.7),
                WordSpan("never", 2.7, 2.9),
                WordSpan("syncs", 2.9, 3.2),
            ],
        ),
        (
            "Stutters and fillers",
            [
                WordSpan("I", 0.0, 0.1),
                WordSpan("I", 0.15, 0.25),
                WordSpan("think", 0.3, 0.5),
                WordSpan("you", 0.55, 0.7),
                WordSpan("know", 0.7, 0.85),
                WordSpan("we", 0.9, 1.0),
                WordSpan("need", 1.0, 1.2),
                WordSpan("to", 1.2, 1.3),
                WordSpan("fix", 1.3, 1.5),
                WordSpan("the", 1.5, 1.6),
                WordSpan("the", 1.65, 1.75),
                WordSpan("config", 1.8, 2.1),
            ],
        ),
        (
            "Deliberate 3-sentence reiteration with emotion",
            [
                WordSpan("I", 0.0, 0.1),
                WordSpan("am", 0.1, 0.2),
                WordSpan("furious", 0.2, 0.6),
                WordSpan("about", 0.6, 0.8),
                WordSpan("this", 0.8, 1.0),
                WordSpan("limit", 1.0, 1.3),
                WordSpan("it", 2.3, 2.4),
                WordSpan("cuts", 2.4, 2.6),
                WordSpan("me", 2.6, 2.7),
                WordSpan("off", 2.7, 2.9),
                WordSpan("every", 2.9, 3.1),
                WordSpan("time", 3.1, 3.4),
                WordSpan("it", 4.5, 4.6),
                WordSpan("completely", 4.6, 5.0),
                WordSpan("ruins", 5.0, 5.3),
                WordSpan("my", 5.3, 5.4),
                WordSpan("train", 5.4, 5.6),
                WordSpan("of", 5.6, 5.7),
                WordSpan("thought", 5.7, 6.0),
            ],
        ),
        (
            "Trail-off and abrupt cut-off",
            [
                WordSpan("I", 0.0, 0.1),
                WordSpan("was", 0.1, 0.3),
                WordSpan("going", 0.3, 0.5),
                WordSpan("to", 0.5, 0.6),
                WordSpan("check", 0.6, 0.8),
                WordSpan("the", 0.8, 0.9),
                WordSpan("logs", 0.9, 1.2),
                WordSpan("actually", 2.2, 2.6),
                WordSpan("no", 2.6, 2.8),
                WordSpan("never", 2.8, 3.0),
                WordSpan("mind", 3.0, 3.2),
                WordSpan("let's", 4.3, 4.5),
                WordSpan("open", 4.5, 4.7),
                WordSpan("settings", 4.7, 5.1),
            ],
        ),
        (
            f"Long monologue benchmark ({len(long_monologue_words)} words)",
            long_monologue_words,
        ),
    ]

    for name, spans in fixtures:
        raw = " ".join(w.text for w in spans)
        res = cleaner.clean(raw, words=spans)
        print(f"\n[{name}] ({res.elapsed_s:.2f}s) guardrail={res.guardrail_intervened}")
        print(f"  RAW:   {raw}")
        print(f"  CLEAN: {res.text!r}")
        if res.guardrail_notes:
            print(f"  NOTES: {res.guardrail_notes}")

    cleaner.unload()
    print("\nPipeline test finished cleanly and VRAM unloaded.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="ptater", description="P-Tater local Windows dictation")
    parser.add_argument("--check-env", action="store_true", help="Verify CUDA, packages, and UIA")
    parser.add_argument("--download-models", action="store_true", help="Pre-download Whisper and Qwen3 models")
    parser.add_argument("--test-pipeline", action="store_true", help="Run headless GPU verification suite")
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
