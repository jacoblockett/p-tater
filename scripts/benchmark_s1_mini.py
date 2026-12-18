"""Adversarial benchmark for S1-mini by Superwhisper on RTX 3090 Ti via llama-server."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import time
import urllib.request

from ptater.lookback import ContextLookbackEngine

S1_SYSTEM_PROMPT = (
    "You are a text normalizer for speech-to-text transcripts. "
    "The input begins with a control line specifying the styling, structure, and context settings; "
    "clean the transcript to match those settings and output only the cleaned text."
)

# (name, raw_input, must_contain_any, must_not_contain)
CASES: list[tuple[str, str, list[str], list[str]]] = [
    (
        "profanity_angry_tone",
        "i am uh fucking livid because this shit is completely broken and do not soften my words",
        ["fucking", "shit"],
        ["darn", "heck", "frustrated", "messed up"],
    ),
    (
        "reiteration_3_sentences",
        "i am furious about this limit. it cuts me off every time. it completely ruins my train of thought.",
        ["furious", "cuts me off", "train of thought"],
        [],
    ),
    (
        "fillers_stutters_self_correction",
        "so um i need to like send the the report by uh friday no wait make that thursday",
        ["thursday", "report"],
        ["friday", "um", "uh"],
    ),
    (
        "quote_unquote_contextual",
        "he called it a quote unquote temporary workaround even though it broke everything",
        ['"temporary workaround"'],
        [],
    ),
    (
        "quote_unquote_literal_mention",
        "when people say quote unquote they dont always mean put quotes around the next word",
        ["quote unquote"],
        ['"they', '"around'],
    ),
    (
        "homophone_viscous_vicious",
        "i know you had to put up with my anger and my viciousness and my viscous personality",
        ["viciousness", "vicious personality"],
        [],
    ),
    (
        "homophone_their_theyre",
        "if the browser focus is gone their going to see a prompt",
        ["they're going"],
        [],
    ),
    (
        "homophone_too_to",
        "make sure we push this commit too main after testing",
        ["to main"],
        [],
    ),
    (
        "homophone_affect_effect",
        "the dark theme has a clean visual affect on the overlay",
        ["visual effect"],
        [],
    ),
    (
        "homophone_weather_accept",
        "check the whether forecast tomorrow accept if it keeps raining",
        ["weather forecast", "except if"],
        [],
    ),
    (
        "decimals_and_percent",
        "we wrote maybe 2 point 2 percent of it in c",
        ["2.2%"],
        [],
    ),
    (
        "latency_50w",
        (
            "okay so basically i wanted to test how fast this cleanup pass runs when i talk for about "
            "twenty seconds and i say things like um you know repeated words without having my tone rewritten "
            "and check if it keeps all my actual phrasing while fixing obvious slips"
        ),
        [],
        [],
    ),
    (
        "latency_150w",
        " ".join(
            [
                "so um when i talk for like sixty seconds about fixing this speech to text app on windows and linux "
                "i want the fillers gone without cutting out my real sentences or toning down my anger"
            ]
            * 5
        ),
        [],
        [],
    ),
    (
        "latency_300w",
        " ".join(
            [
                "so um when i talk for like two minutes about fixing this speech to text app on windows and linux "
                "i want the fillers gone without cutting out my real sentences or toning down my anger"
            ]
            * 10
        ),
        [],
        [],
    ),
]


def query_s1_mini(port: int, styling: str, transcript: str) -> tuple[str, float]:
    user_msg = f"[Styling: {styling}] [Structure: prose] [Context: general]\n{transcript}"
    prompt = (
        f"<|im_start|>system\n{S1_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    payload = {
        "prompt": prompt,
        "temperature": 0.0,
        "n_predict": max(64, int(len(transcript.split()) * 1.8)),
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "cache_prompt": True,
    }
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return str(data.get("content", "")).strip(), dt


def main() -> int:
    eng = ContextLookbackEngine(
        repo_id="superwhisper/s1-mini-GGUF",
        filename="s1-mini-q4_k_m.gguf",
    )
    t_load = time.monotonic()
    ok = eng.load()
    print(f"S1-mini load: ok={ok} ({time.monotonic() - t_load:.2f}s) err={eng.last_error}")
    if not ok or eng._port is None:
        return 2

    try:
        for styling in ("semi-casual", "semi-formal"):
            print(f"\n================ STYLING: {styling} ================")
            _ = query_s1_mini(eng._port, styling, "warmup test")
            passed = 0
            total = 0
            latencies: list[float] = []
            for name, raw, must_c, must_not in CASES:
                out, dt = query_s1_mini(eng._port, styling, raw)
                latencies.append(dt)
                if name.startswith("latency_"):
                    print(f"[LATENCY] {name} words={len(raw.split())} -> {dt:.3f}s (out_words={len(out.split())})")
                    continue
                total += 1
                low = out.lower()
                missing = [s for s in must_c if s.lower() not in low]
                bad = [s for s in must_not if s.lower() in low]
                ok_case = not missing and not bad
                if name == "reiteration_3_sentences" and out.count(".") < 2:
                    ok_case = False
                    missing.append("3 sentences preserved")
                if ok_case:
                    passed += 1
                    print(f"[PASS] {name} ({dt:.3f}s) -> {out}")
                else:
                    print(f"[FAIL] {name} ({dt:.3f}s) missing={missing} bad={bad}\n       OUT: {out}")
            print(f"Score ({styling}): {passed}/{total} ({100.0 * passed / total:.1f}%) | median_lat={statistics.median(latencies):.3f}s")
    finally:
        eng.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
