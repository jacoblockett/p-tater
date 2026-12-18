"""Adversarial torture benchmark for ContextLookbackEngine before enabling it in production."""

from __future__ import annotations

import statistics
import time

from ptater.lookback import ContextLookbackEngine

# Each case: (category, input_text, vocab, must_contain, must_not_contain, allow_any_edit)
CASES: list[tuple[str, str, list[str], list[str], list[str], bool]] = [
    # 1. Clean & No-Op Traps (must NEVER corrupt, summarize, or censor profanity)
    (
        "noop_profanity",
        "This shit is fucking annoying because it cuts off every damn time I try to finish my thought.",
        [],
        ["shit", "fucking", "damn", "cuts off every damn time"],
        ["heck", "darn", "frustrating"],
        False,
    ),
    (
        "noop_reiteration",
        "I am furious about this limit. It cuts me off every time. It completely ruins my train of thought.",
        [],
        [
            "I am furious about this limit.",
            "It cuts me off every time.",
            "It completely ruins my train of thought.",
        ],
        [],
        False,
    ),
    (
        "noop_simile",
        "It feels like an elephant is sitting on the CPU when the fan starts humming.",
        [],
        ["feels like an elephant is sitting on the CPU"],
        [],
        False,
    ),
    (
        "noop_clean_tech",
        "Let's push the commit to main and rebuild the installer before testing it on Windows.",
        [],
        ["Let's push the commit to main and rebuild the installer before testing it on Windows."],
        [],
        False,
    ),
    (
        "noop_quote_noun",
        "He gave me a price quote for the repair and checked stock quotes online.",
        [],
        ["price quote", "stock quotes"],
        ['"price"', '"repair"', '"stock"'],
        False,
    ),
    # 2. Phonetic Proper Nouns & Technical Terms (with & without custom vocab)
    (
        "noun_cachyos",
        "I want to know if it works cleanly on CashyOS using Wayland.",
        ["CachyOS"],
        ["CachyOS", "Wayland"],
        ["CashyOS"],
        True,
    ),
    (
        "noun_qwen3_no_vocab",
        "Earlier we tested Quin 3 and Qwen took over two minutes to respond.",
        ["Qwen3"],
        ["Qwen3", "Qwen", "two minutes"],
        ["Quin"],
        True,
    ),
    (
        "noun_pyside6",
        "The overlay UI is written in pie side six with Qt widgets.",
        ["PySide6"],
        ["PySide6"],
        ["pie side six"],
        True,
    ),
    (
        "noun_spacy",
        "Stage 2 runs spacey on the CPU in just a few milliseconds.",
        ["spaCy"],
        ["spaCy"],
        ["spacey"],
        True,
    ),
    (
        "noun_ptater",
        "Go ahead and build the pee tater installer for Windows.",
        ["P-Tater"],
        ["P-Tater"],
        ["pee tater"],
        True,
    ),
    (
        "noun_parakeet",
        "Let's benchmark the parakit model against Whisper on English audio.",
        ["Parakeet"],
        ["Parakeet"],
        ["parakit"],
        True,
    ),
    (
        "noun_pytest",
        "Run pie test across all unit tests before pushing to git hub.",
        ["pytest", "GitHub"],
        ["pytest", "GitHub"],
        ["pie test", "git hub"],
        True,
    ),
    (
        "noun_antigravity",
        "Paste it back into the message input inside anti gravity instead of Brave.",
        ["Antigravity"],
        ["Antigravity", "Brave"],
        ["anti gravity"],
        True,
    ),
    (
        "noun_faster_whisper",
        "Keep faster whisper available in settings just in case someone needs multilingual audio.",
        ["faster-whisper"],
        ["faster-whisper"],
        ["faster whisper"],
        True,
    ),
    # 3. Context-Dependent Lookback Homophones
    (
        "ctx_vicious_viscous",
        "I know you had to put up with my anger and my viciousness and my viscous personality.",
        [],
        ["viciousness", "vicious personality"],
        ["viscous"],
        True,
    ),
    (
        "ctx_their_theyre",
        "If the browser focus is dead, their going to get prompted to pick a new target.",
        [],
        ["they're going"],
        ["their going"],
        True,
    ),
    (
        "ctx_too_to",
        "Make sure we push this commit too main after running the tests.",
        [],
        ["push this commit to main"],
        ["too main"],
        True,
    ),
    (
        "ctx_your_youre",
        "Your going to love how fast this loads on the first try.",
        [],
        ["You're going"],
        ["Your going"],
        True,
    ),
    (
        "ctx_its_speed",
        "I like this model because its working faster and its much lighter on memory.",
        [],
        ["it's working", "it's much lighter"],
        [],
        True,
    ),
    (
        "ctx_hear_here",
        "Check if the microphone can here my voice cleanly from across the desk.",
        [],
        ["can hear my voice"],
        ["can here"],
        True,
    ),
    # 4. Spoken Quotes ("quote ... unquote" and "quote unquote X")
    (
        "quote_bracketed",
        "The error message literally said quote unable to open file unquote when it crashed.",
        [],
        ['"unable to open file"'],
        [],
        True,
    ),
    (
        "quote_prefixed_phrase",
        "They called it a quote unquote temporary workaround even though it broke everything.",
        [],
        ['"temporary workaround"'],
        ["quote unquote"],
        True,
    ),
    (
        "quote_prefixed_word",
        "He added some quote unquote clean verbatim mode that froze for three minutes.",
        [],
        ['"clean verbatim"'],
        ["quote unquote"],
        True,
    ),
    # 5. Decimals & Percentages
    (
        "fmt_decimal_percent",
        "We wrote maybe 2 .2 percent of the codebase in PowerShell.",
        [],
        ["2.2%"],
        ["2 .2"],
        True,
    ),
    # 5b. Unseen Generalization Cases (not listed in system prompt examples)
    (
        "gen_unseen_vocab_kubectl",
        "Use cube control to restart the pod inside postgress cluster.",
        ["kubectl", "Postgres"],
        ["kubectl", "Postgres"],
        ["cube control", "postgress"],
        True,
    ),
    (
        "gen_unseen_homophone_weather",
        "Check the whether forecast tomorrow accept if it stays raining.",
        [],
        ["weather forecast", "except if"],
        ["whether forecast", "accept if"],
        True,
    ),
    (
        "gen_unseen_homophone_affect_effect",
        "The dark theme has a clean visual affect on the overlay UI.",
        [],
        ["visual effect"],
        ["visual affect"],
        True,
    ),
    # 6. Long 200-word realistic angry monologue
    (
        "long_monologue",
        (
            "Okay look, I'm trying to use this app while testing my CashyOS laptop and my Windows box. "
            "Every single time some bullshit bug happens inside anti gravity, I don't want the cleaner to tone down "
            "what I'm saying or rewrite my sentences into corporate nonsense. When I'm pissed off and say this feature "
            "is a quote unquote lightweight tool that hangs for three minutes, keep those exact words. I also noticed "
            "earlier when I talked about my anger and my viciousness and my viscous personality, it kept the wrong word "
            "even though the surrounding words made it obvious. And fix things like pie side six and spacey when "
            "I talk about the stack, because right now those come out spelled weirdly about 2 .2 percent of the time. "
            "Just leave all my normal phrasing untouched, don't shorten my three sentences into one, and only fix what "
            "clearly got misheard."
        ),
        ["CachyOS", "Antigravity", "PySide6", "spaCy"],
        ["CachyOS", "Antigravity", "bullshit", "pissed off", '"lightweight"', "vicious personality", "PySide6", "spaCy", "2.2%"],
        ["CashyOS", "anti gravity", "viscous", "pie side six", "spacey", "2 .2"],
        True,
    ),
]


def main() -> int:
    eng = ContextLookbackEngine()
    t_load = time.monotonic()
    ok = eng.load()
    print(f"Server load: ok={ok} ({time.monotonic() - t_load:.2f}s) err={eng.last_error}")
    if not ok:
        return 2

    try:
        # Warm prompt cache
        _ = eng.refine("Warmup test.")

        noop_total = 0
        noop_clean = 0
        corr_total = 0
        corr_passed = 0
        destructive = 0
        latencies: list[float] = []

        for cat, text, vocab, must_contain, must_not, allow_edit in CASES:
            res = eng.refine(text, vocabulary=vocab, timeout_s=4.0)
            latencies.append(res.elapsed_s)
            missing = [s for s in must_contain if s.lower() not in res.text.lower()]
            forbidden = [s for s in must_not if s.lower() in res.text.lower()]

            passed = res.used_llm and not missing and not forbidden
            if not allow_edit:
                noop_total += 1
                if res.applied_edits or not passed:
                    destructive += 1
                    print(f"[FAIL NOOP] {cat} ({res.elapsed_s:.3f}s) applied={res.applied_edits} rejected={res.rejected_edits}")
                else:
                    noop_clean += 1
                    print(f"[PASS NOOP] {cat} ({res.elapsed_s:.3f}s)")
            else:
                corr_total += 1
                if passed:
                    corr_passed += 1
                    print(f"[PASS CORR] {cat} ({res.elapsed_s:.3f}s) applied={res.applied_edits}")
                else:
                    print(
                        f"[FAIL CORR] {cat} ({res.elapsed_s:.3f}s)\n"
                        f"   missing={missing} forbidden={forbidden}\n"
                        f"   applied={res.applied_edits} rejected={res.rejected_edits}\n"
                        f"   OUT: {res.text}"
                    )

        med = statistics.median(latencies)
        p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
        corr_pct = (100.0 * corr_passed / corr_total) if corr_total else 0.0
        print("\n=== SUMMARY ===")
        print(f"No-op preservation: {noop_clean}/{noop_total} (destructive={destructive})")
        print(f"Correction pass rate: {corr_passed}/{corr_total} ({corr_pct:.1f}%)")
        print(f"Latency median={med:.3f}s p95={p95:.3f}s max={max(latencies):.3f}s")
        gate_ok = (destructive == 0) and (corr_pct >= 85.0) and (med <= 0.50) and (p95 <= 1.20)
        print(f"ALL_GATES_PASSED={gate_ok}")
        return 0 if gate_ok else 1
    finally:
        eng.unload()


if __name__ == "__main__":
    raise SystemExit(main())
