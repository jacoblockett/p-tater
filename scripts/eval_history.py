"""Replay all recordings in history.db through the new CleanupPipeline and RollingCleanupSession."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ptater.cleaner import PurposeBuiltCleaner
from ptater.cleanup.llama_server import DEFAULT_LOOKBACK_GGUF, DEFAULT_LOOKBACK_REPO, DEFAULT_SPEC_TYPE
from ptater.cleanup.pipeline import CleanupPipeline, FullContextCleanerEngine, RollingCleanupSession
from ptater.glossary import ContextualGlossaryStore
from ptater.targeting import DictationContext
from ptater.transcriber import WordSpan
from ptater.vram_guard import select_cleanup_tier


def synthesize_words(raw_text: str, duration_s: float) -> list[WordSpan]:
    toks = (raw_text or "").split()
    if not toks:
        return []
    dur = max(float(duration_s or 0.0), len(toks) * 0.28)
    step = dur / float(len(toks))
    return [
        WordSpan(text=tok, start_s=i * step, end_s=i * step + step * 0.85)
        for i, tok in enumerate(toks)
    ]


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def main() -> int:
    spec_type = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SPEC_TYPE
    out_path = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else Path(
            r"C:\Users\jacob\.gemini\antigravity\brain\016d719a-5d39-43c3-9de8-77b7f3232041\scratch\history_eval_report.json"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    db_path = Path(os.path.expandvars(r"%APPDATA%\P-Tater\history.db"))
    glossary_path = Path(os.path.expandvars(r"%APPDATA%\P-Tater\glossary.json"))
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT id, created_at, duration_s, target_app, target_label, mode, raw_text, cleaned_text, guardrail_notes "
        "FROM transcripts ORDER BY id ASC"
    ).fetchall()
    conn.close()

    glossary = ContextualGlossaryStore(glossary_path)
    vocab = glossary.as_prompt_entries()

    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()
    tier = select_cleanup_tier(24564.0, "cuda", "nvidia", "RTX 3090 Ti")
    engine = FullContextCleanerEngine(
        DEFAULT_LOOKBACK_REPO,
        DEFAULT_LOOKBACK_GGUF,
        ctx_size=tier.ctx_size,
        backend="cuda",
        spec_type=spec_type,
    )
    t_load = time.monotonic()
    assert engine.load(), f"Failed to load llama-server: {engine.last_error}"
    print(
        f"Loaded {engine.filename} spec={spec_type} fast_flags={engine.fast_flags_active} "
        f"in {time.monotonic() - t_load:.2f}s | Replaying {len(rows)} recordings..."
    )

    pipe = CleanupPipeline(spacy_cleaner, engine=engine, tier=tier)

    # Warm system prompt KV cache once
    pipe.clean_final("Hello world, warmup test.", use_gpu=True, vocabulary=vocab)

    records: list[dict[str, object]] = []
    try:
        for idx, (rid, created_at, dur_s, target_app, target_label, mode, raw_text, prev_clean, prev_notes) in enumerate(rows, 1):
            raw_text = raw_text or ""
            prev_clean = prev_clean or ""
            prev_notes = prev_notes or ""
            words = synthesize_words(raw_text, float(dur_s or 0.0))
            ctx = DictationContext(app_name=target_app or "", window_title=target_label or "")
            raw_wc = len(raw_text.split())

            sess = RollingCleanupSession(pipe, context=ctx, vocabulary=vocab, use_gpu=True)

            # Simulate real-time streaming chunk commits every 18s (wait for each rolling block
            # before advancing so we simulate the user continuing to speak while GPU cleans in background).
            t_sim_start = time.monotonic()
            if words and float(dur_s or 0.0) >= 20.0:
                commit_t = 18.0
                total_end = words[-1].end_s
                while commit_t < total_end:
                    committed = [w for w in words if w.end_s <= commit_t]
                    if committed:
                        sess.on_committed_words(committed)
                        worker = sess._worker
                        if worker is not None and worker.is_alive():
                            worker.join(timeout=30.0)
                    commit_t += 18.0

            # Measure Stop-to-Paste latency (only tail cleanup + conditional reconcile!)
            t_stop = time.monotonic()
            res = sess.finalize(raw_text, words=words, use_gpu=True, context=ctx, vocabulary=vocab)
            stop_to_paste_s = time.monotonic() - t_stop
            total_llm_s = time.monotonic() - t_sim_start
            tel = sess.last_telemetry

            rec = {
                "id": rid,
                "created_at": created_at,
                "duration_s": round(float(dur_s or 0.0), 2),
                "raw_words": raw_wc,
                "prev_clean_words": len(prev_clean.split()),
                "new_clean_words": len(res.text.split()),
                "target_app": target_app,
                "mode": mode,
                "raw_text": raw_text,
                "prev_cleaned_text": prev_clean,
                "new_cleaned_text": res.text,
                "prev_notes": prev_notes,
                "new_notes": res.guardrail_notes,
                "fallback_triggered": bool(
                    any(
                        k in res.guardrail_notes
                        for k in ("spacy", "censored", "dropped", "ungrounded", "drift", "collapse", "error")
                    )
                ),
                "simulated_stop_to_paste_s": round(stop_to_paste_s, 3),
                "total_llm_s": round(total_llm_s, 3),
                "rolling_blocks": int(tel.rolling_blocks) if tel else 0,
                "tail_words": int(tel.tail_words) if tel else raw_wc,
                "cleanup_tail_ms": round(float(tel.cleanup_tail_ms), 1) if tel else 0.0,
                "reconcile_ran": bool(tel.reconcile_ran) if tel else False,
                "reconcile_reason": str(tel.reconcile_reason) if tel else "",
                "reconcile_ms": round(float(tel.reconcile_ms), 1) if tel else 0.0,
                "retries": int(tel.retries) if tel else 0,
                "llama_calls": int(tel.llama_calls) if tel else 0,
                "tok_per_s": round(float(tel.tok_per_s), 1) if tel else 0.0,
                "cache_n": int(tel.cached_tokens) if tel else 0,
                "prompt_n": int(tel.prompt_tokens) if tel else 0,
            }
            records.append(rec)
            print(
                f"[{idx:3d}/{len(rows)}] id={rid:3d} dur={rec['duration_s']:6.1f}s w={raw_wc:4d} "
                f"stop={stop_to_paste_s:5.2f}s blk={rec['rolling_blocks']} tail_w={rec['tail_words']:3d} "
                f"rec={int(rec['reconcile_ran'])}({rec['reconcile_reason'] or '-'}) "
                f"tps={rec['tok_per_s']:5.1f} fb={int(rec['fallback_triggered'])} notes={res.guardrail_notes}"
            )
    finally:
        engine.unload()

    all_stops = [float(r["simulated_stop_to_paste_s"]) for r in records]
    ge120_stops = [float(r["simulated_stop_to_paste_s"]) for r in records if float(r["duration_s"]) >= 120.0]
    ge180_stops = [float(r["simulated_stop_to_paste_s"]) for r in records if float(r["duration_s"]) >= 180.0]
    lt120_stops = [float(r["simulated_stop_to_paste_s"]) for r in records if float(r["duration_s"]) < 120.0]
    tps_vals = [float(r["tok_per_s"]) for r in records if float(r["tok_per_s"]) > 0.0]
    fallbacks = sum(1 for r in records if r["fallback_triggered"])
    retries = sum(int(r["retries"]) for r in records)
    rec_ran = sum(1 for r in records if r["reconcile_ran"])

    summary = {
        "spec_type": spec_type,
        "count": len(records),
        "fallback_count": fallbacks,
        "fallback_pct": round(100.0 * fallbacks / max(1, len(records)), 2),
        "total_retries": retries,
        "reconcile_ran_count": rec_ran,
        "reconcile_ran_pct": round(100.0 * rec_ran / max(1, len(records)), 2),
        "avg_tok_per_s": round(statistics.mean(tps_vals), 1) if tps_vals else 0.0,
        "overall_stop_s": {
            "p50": round(pct(all_stops, 50), 2),
            "p90": round(pct(all_stops, 90), 2),
            "p95": round(pct(all_stops, 95), 2),
            "max": round(max(all_stops) if all_stops else 0.0, 2),
        },
        "lt120s_stop_s": {
            "count": len(lt120_stops),
            "p50": round(pct(lt120_stops, 50), 2),
            "p90": round(pct(lt120_stops, 90), 2),
            "max": round(max(lt120_stops) if lt120_stops else 0.0, 2),
        },
        "ge120s_stop_s": {
            "count": len(ge120_stops),
            "p50": round(pct(ge120_stops, 50), 2),
            "p90": round(pct(ge120_stops, 90), 2),
            "p95": round(pct(ge120_stops, 95), 2),
            "max": round(max(ge120_stops) if ge120_stops else 0.0, 2),
        },
        "ge180s_stop_s": {
            "count": len(ge180_stops),
            "p50": round(pct(ge180_stops, 50), 2),
            "p90": round(pct(ge180_stops, 90), 2),
            "max": round(max(ge180_stops) if ge180_stops else 0.0, 2),
        },
    }

    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Report saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
