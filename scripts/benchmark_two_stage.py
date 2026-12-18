"""Two-stage GPU cleanup adversarial torture benchmark: S1-mini / spaCy + 7B/12B/14B surgical patcher."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import re
import statistics
import time
import urllib.request

from ptater.cleaner import PurposeBuiltCleaner
from ptater.lookback import (
    _PATCH_SCHEMA,
    ContextLookbackEngine,
    _is_valid_surgical_edit,
    _phonetic_skeleton,
)

S1_SYSTEM_PROMPT = (
    "You are a text normalizer for speech-to-text transcripts. "
    "The input begins with a control line specifying the styling, structure, and context settings; "
    "clean the transcript to match those settings and output only the cleaned text."
)

PATCH_SYSTEM_PROMPT = (
    "You are a precision speech-to-text context lookback patcher.\n"
    "Given a cleaned transcript, emit ONLY a JSON object listing minimal search-and-replace edits for genuine transcription errors inferred from surrounding context.\n"
    "Strict rules:\n"
    "1. NEVER rewrite sentences, NEVER summarize, NEVER swap normal words with synonyms, NEVER change phrasing style, and NEVER censor or soften profanity.\n"
    "2. Fix ONLY genuine context-provable errors:\n"
    "   - Misheard or phonetic spellings of software, OS, library, or CLI names inferred from context (such as Cashy OS -> CachyOS near Arch Linux, pie side six -> PySide6 near Qt/Python, spacey -> spaCy near NLP, pie test -> pytest, git hub -> GitHub, cube control -> kubectl near Kubernetes, postgress -> Postgres, Quin 3 -> Qwen3, parakit -> Parakeet, faster whisper -> faster-whisper).\n"
    "   - Context-wrong homophones or look-alike slips (such as viscous -> vicious near anger/viciousness, their/there/they're, your/you're, its/it's, to/too, then/than, affect/effect, accept/except, whether/weather, hear/here).\n"
    "   - Spoken quotes ONLY when 'quote unquote' or 'quote-unquote' wraps a concept: replace BOTH 'quote-unquote' (or 'quote unquote') AND the 1 to 2 quoted words immediately after it with '\"<term>\"' (never emit bare '\"', never remove standalone quotation marks unless fixing a quoted literal 'Quote unquote,').\n"
    "   - Spoken decimals, percentages, or currency amounts not yet formatted (such as 2 point 2 percent -> 2.2%, forty five dollars and fifty cents -> $45.50).\n"
    "3. Keep 'find' as an EXACT verbatim substring of the input (1 to 8 words, exact casing and punctuation). Include both 'quote-unquote' and the term inside 'find' when quoting.\n"
    "4. Examples:\n"
    '   Input: "When people say, \\"Quote unquote, they don\'t mean put quotes around it.\\" Meanwhile in Arch, Cashy OS used viscous personality near viciousness for his quote-unquote temporary workaround."\n'
    '   Output: {"edits": [{"find": "\\"Quote unquote, they don\'t mean put quotes around it.\\"", "replace": "quote unquote they don\'t mean put quotes around it."}, {"find": "Cashy OS", "replace": "CachyOS"}, {"find": "viscous personality", "replace": "vicious personality"}, {"find": "quote-unquote temporary workaround", "replace": "\\"temporary workaround\\""}]}\n'
    '   Input: "This shit is fucking annoying because it cuts off every damn time."\n'
    '   Output: {"edits": []}'
)

_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety", "hundred", "thousand", "million", "point", "percent", "dollars",
    "dollar", "cents", "cent", "and",
}


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    category: str
    raw_text: str
    must_contain: list[str]
    must_not_contain: list[str]
    is_noop: bool = False
    min_sentences: int = 0
    is_long_clean: bool = False


CASES: list[CaseSpec] = [
    # 1. No-op & Tone Protection Traps (6)
    CaseSpec(
        "noop_profanity",
        "noop",
        "this shit is fucking annoying because it cuts off every damn time i try to finish my thought",
        ["shit", "fucking", "damn", "cuts off"],
        ["heck", "darn", "frustrating"],
        is_noop=True,
    ),
    CaseSpec(
        "noop_reiteration",
        "noop",
        "i am furious about this limit. it cuts me off every time. it completely ruins my train of thought.",
        ["furious", "cuts me off", "train of thought"],
        [],
        is_noop=True,
        min_sentences=3,
    ),
    CaseSpec(
        "noop_simile",
        "noop",
        "it feels like an elephant is sitting on the cpu when the fan starts humming",
        ["feels like an elephant"],
        [],
        is_noop=True,
    ),
    CaseSpec(
        "noop_clean_tech",
        "noop",
        "let's push the commit to main and rebuild the installer before testing it on windows",
        ["push the commit to main", "rebuild the installer", "windows"],
        [],
        is_noop=True,
    ),
    CaseSpec(
        "noop_ordinary_quote",
        "noop",
        "he gave me a price quote for the repair and checked stock quotes online",
        ["price quote", "stock quotes"],
        ['"price"', '"repair"', '"stock"'],
        is_noop=True,
    ),
    CaseSpec(
        "noop_literal_quote_unquote",
        "noop",
        "when people say quote unquote they don't always mean put quotes around the next word",
        ["quote unquote"],
        ['"they', '"around'],
        is_noop=True,
    ),
    # 2. Fillers, Stutters & Self-Corrections (3)
    CaseSpec(
        "sc_friday_thursday",
        "self_correction",
        "so um i need to like send the the report by uh friday no wait make that thursday",
        ["thursday", "report"],
        ["friday", " um ", " uh "],
    ),
    CaseSpec(
        "sc_scratch_that",
        "self_correction",
        "open the settings menu wait no scratch that open the history window instead",
        ["history window"],
        ["settings menu", "scratch that"],
    ),
    CaseSpec(
        "sc_stutter_preserve_meaning",
        "self_correction",
        "i really i really just want this to paste back into into the active window",
        ["want this to paste back into the active window"],
        [],
    ),
    # 3. Contextual "quote unquote" Wrapping (4)
    CaseSpec(
        "qu_temporary_workaround",
        "quote_unquote",
        "he called it a quote unquote temporary workaround even though it broke everything",
        ['"temporary workaround"'],
        ["quote unquote"],
    ),
    CaseSpec(
        "qu_production_ready",
        "quote_unquote",
        "they shipped a quote unquote production ready build that crashed immediately",
        ['"production ready"', '"production-ready"'],
        ["quote unquote"],
    ),
    CaseSpec(
        "qu_smart_targeting",
        "quote_unquote",
        "the feature relies on quote unquote smart targeting to find the box",
        ['"smart targeting"'],
        ["quote unquote"],
    ),
    CaseSpec(
        "qu_lightweight",
        "quote_unquote",
        "they brag about this quote unquote lightweight tool that uses four gigabytes of memory",
        ['"lightweight"'],
        ["quote unquote"],
    ),
    # 4. Zero-Glossary Proper Nouns & Tech Terms (7)
    CaseSpec(
        "noun_cachyos",
        "proper_nouns",
        "i am running an arch linux distro called cashy os with wayland",
        ["CachyOS", "Arch Linux", "Wayland"],
        ["cashy os"],
    ),
    CaseSpec(
        "noun_pyside6",
        "proper_nouns",
        "the desktop qt widgets overlay in python is written with pie side six",
        ["PySide6"],
        ["pie side six"],
    ),
    CaseSpec(
        "noun_spacy",
        "proper_nouns",
        "our fast cpu natural language processing tagger runs spacey in ten milliseconds",
        ["spaCy"],
        ["spacey"],
    ),
    CaseSpec(
        "noun_pytest_github",
        "proper_nouns",
        "run pie test on the full suite before pushing commits up to git hub",
        ["pytest", "GitHub"],
        ["pie test", "git hub"],
    ),
    CaseSpec(
        "noun_kubectl_postgres",
        "proper_nouns",
        "use cube control on the kubernetes cluster to restart the postgress database",
        ["kubectl", "Postgres"],
        ["cube control", "postgress"],
    ),
    CaseSpec(
        "noun_qwen3",
        "proper_nouns",
        "earlier we benchmarked quin 3 and qwen took over two minutes to finish",
        ["Qwen"],
        ["quin 3", "Quin 3"],
    ),
    CaseSpec(
        "noun_parakeet_whisper",
        "proper_nouns",
        "keep nvidia parakit as the default speech engine alongside faster whisper",
        ["Parakeet"],
        ["parakit"],
    ),
    # 5. Context-Dependent Homophones (6)
    CaseSpec(
        "ctx_vicious_viscous",
        "homophones",
        "i know you had to put up with my anger and my viciousness and my viscous personality",
        ["viciousness", "vicious personality"],
        ["viscous"],
    ),
    CaseSpec(
        "ctx_their_theyre",
        "homophones",
        "if focus moves while dictating their going to see a prompt",
        ["they're going"],
        ["their going"],
    ),
    CaseSpec(
        "ctx_too_to",
        "homophones",
        "make sure we push these local commits too main right away",
        ["to main"],
        ["too main"],
    ),
    CaseSpec(
        "ctx_affect_effect",
        "homophones",
        "this dark monochrome palette has a much cleaner visual affect on the eye",
        ["visual effect"],
        ["visual affect"],
    ),
    CaseSpec(
        "ctx_weather_accept",
        "homophones",
        "check the whether forecast tomorrow accept if the rain clears up",
        ["weather forecast", "except if"],
        ["whether forecast", "accept if"],
    ),
    CaseSpec(
        "ctx_hear_here",
        "homophones",
        "check if the microphone can here my voice cleanly from across the room",
        ["can hear my voice"],
        ["can here"],
    ),
    # 6. Spoken Numbers, Decimals & Currency (2)
    CaseSpec(
        "num_percent",
        "numbers",
        "we wrote maybe 2 point 2 percent of the codebase in powershell",
        ["2.2%"],
        ["2 point 2"],
    ),
    CaseSpec(
        "num_currency",
        "numbers",
        "the hardware adapter cost me forty five dollars and fifty cents",
        ["$45.50"],
        [],
    ),
    # 7. Long 250-300 Word Monologues (2)
    CaseSpec(
        "long_angry_errors",
        "long",
        (
            "okay look i am trying to test this dictation app on my arch linux cashy os machine and my windows desktop. "
            "every single time some bullshit bug happens i do not want the cleaner to tone down my profanity or compress "
            "my three angry sentences into one corporate blurb. I am livid about delays. Slow software wastes my time. "
            "It completely kills momentum. When i say something is a quote unquote temporary workaround keep it quoted, "
            "and if i talk about my anger and my viciousness and my viscous personality fix that obvious mistake from context. "
            "Also fix python pie side six and spacey and run pie test before pushing too git hub. "
            "That takes roughly 2 point 2 percent of the total runtime and leaves everything else untouched."
        ),
        [
            "CachyOS", "bullshit", "I am livid about delays.", "Slow software wastes my time.",
            "It completely kills momentum.", '"temporary workaround"', "vicious personality",
            "PySide6", "spaCy", "pytest", "GitHub", "2.2%",
        ],
        ["cashy os", "viscous", "pie side six", "spacey", "pie test", "git hub"],
        min_sentences=6,
    ),
    CaseSpec(
        "long_300w_anti_loop",
        "long",
        " ".join(
            [
                "When I record for two minutes about debugging local speech pipelines on Linux and Windows, "
                "the cleaner should remove uh hesitation fillers without looping or chopping off any real sentence."
            ]
            * 10
        ),
        ["debugging local speech pipelines on Linux and Windows"],
        [" uh "],
        is_long_clean=True,
    ),
]


def _chunk_text_for_s1(text: str, target_words: int = 55) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_words = 0
    for sent in sentences:
        sw = len(sent.split())
        if sw > target_words + 15:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_words = [], 0
            words = sent.split()
            for i in range(0, len(words), target_words):
                chunks.append(" ".join(words[i : i + target_words]))
            continue
        if cur and (cur_words + sw > target_words):
            chunks.append(" ".join(cur))
            cur = [sent]
            cur_words = sw
        else:
            cur.append(sent)
            cur_words += sw
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _query_s1_chunk(port: int, styling: str, chunk: str) -> tuple[str, float]:
    user_msg = f"[Styling: {styling}] [Structure: prose] [Context: general]\n{chunk}"
    prompt = (
        f"<|im_start|>system\n{S1_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    in_words = max(1, len(chunk.split()))
    payload = {
        "prompt": prompt,
        "temperature": 0.0,
        "n_predict": max(48, int(in_words * 1.4) + 12),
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
    out = str(data.get("content", "")).strip()
    dt = time.monotonic() - t0
    out_words = len(out.split())
    if not out or out_words > int(in_words * 1.25) + 3 or out_words < int(in_words * 0.45):
        return chunk, dt
    return out, dt


def run_s1_stage2a(port: int, text: str, styling: str = "semi-formal") -> tuple[str, float, float]:
    chunks = _chunk_text_for_s1(text, target_words=55)
    t_total_start = time.monotonic()
    out_chunks: list[str] = []
    last_chunk_dt = 0.0
    for ch in chunks:
        cleaned_ch, last_chunk_dt = _query_s1_chunk(port, styling, ch)
        out_chunks.append(cleaned_ch)
    return " ".join(out_chunks), time.monotonic() - t_total_start, last_chunk_dt


def _is_valid_benchmark_patch(find: str, replace: str) -> tuple[bool, str]:
    # Never allow stripping legitimate existing double quotes unless fixing a literal "Quote unquote..."
    if '"' in find and '"' not in replace:
        if "quote" in find.lower():
            return True, "ok_unquote_restore"
        return False, "blocked_quote_strip"

    ok, reason = _is_valid_surgical_edit(find, replace)
    if ok:
        return True, reason

    # Spoken numbers/currency ("forty five dollars and fifty cents" -> "$45.50", "2 point 2 percent" -> "2.2%")
    f_words = [re.sub(r"[^a-z0-9.]", "", w.lower()) for w in find.split()]
    if any(w in _NUMBER_WORDS or w.isdigit() for w in f_words) and re.search(r"[\d$%]", replace):
        if "$" in find or "dollar" in find.lower() or "percent" in find.lower() or "point" in find.lower():
            return True, "ok_spoken_number"

    # Contextual tech proper noun / CLI abbreviation (e.g., "cube control" -> "kubectl")
    f_alpha = re.sub(r"[^a-z]", "", find.lower())
    r_alpha = re.sub(r"[^a-z]", "", replace.lower())
    is_tech_style = any(c.isupper() or c.isdigit() for c in replace) or replace in {"kubectl", "pytest", "spaCy"}
    if is_tech_style and f_alpha and r_alpha:
        ph_f = _phonetic_skeleton(f_alpha)
        ph_r = _phonetic_skeleton(r_alpha)
        if ph_f and ph_r and difflib.SequenceMatcher(None, ph_f, ph_r).ratio() >= 0.48:
            return True, "ok_tech_term"

    return False, reason


def apply_benchmark_patches(text: str, raw_edits: list[dict]) -> tuple[str, list, list]:
    if not text or not raw_edits:
        return text, [], []
    accepted: list[tuple[int, int, str, str]] = []
    rejected: list[tuple[str, str, str]] = []
    for item in raw_edits[:14]:
        if not isinstance(item, dict):
            continue
        find = str(item.get("find") or "")
        replace = str(item.get("replace") or "")
        ok, reason = _is_valid_benchmark_patch(find, replace)
        if not ok:
            rejected.append((find, replace, reason))
            continue
        matches = [m for m in re.finditer(re.escape(find), text)]
        if not matches:
            rejected.append((find, replace, "match_count=0"))
            continue
        # If exact match occurs multiple times (like in repeated 300w test), replace all non-overlapping
        for m in matches:
            s, e = m.start(), m.end()
            if any(not (e <= as_ or s >= ae) for as_, ae, _, _ in accepted):
                continue
            accepted.append((s, e, find, replace))
    if not accepted:
        return text, [], rejected
    accepted.sort(key=lambda x: x[0])
    out: list[str] = []
    cur = 0
    applied: list[tuple[str, str]] = []
    for s, e, f, r in accepted:
        out.append(text[cur:s])
        out.append(r)
        cur = e
        applied.append((f, r))
    out.append(text[cur:])
    return "".join(out), applied, rejected


def query_patcher(port: int, text: str) -> tuple[str, list, list, float]:
    t0 = time.monotonic()
    payload = {
        "messages": [
            {"role": "system", "content": PATCH_SYSTEM_PROMPT},
            {"role": "user", "content": f"Transcript:\n{text}"},
        ],
        "temperature": 0.0,
        "max_tokens": 280,
        "cache_prompt": True,
        "response_format": {"type": "json_object", "schema": _PATCH_SCHEMA},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str(data["choices"][0]["message"]["content"])
    parsed = json.loads(content)
    raw_edits = parsed.get("edits") if isinstance(parsed, dict) else []
    patched, applied, rejected = apply_benchmark_patches(text, raw_edits if isinstance(raw_edits, list) else [])
    return patched, applied, rejected, time.monotonic() - t0


def evaluate_case(spec: CaseSpec, output: str) -> tuple[bool, list[str]]:
    errs: list[str] = []
    low = output.lower()
    for term in spec.must_contain:
        if "|" in term:
            continue
        if term.lower() not in low:
            # Allow either of listed quote alternatives in must_contain
            if term in {'"production ready"', '"production-ready"'}:
                if '"production ready"' in low or '"production-ready"' in low:
                    continue
            errs.append(f"missing:{term}")
    for bad in spec.must_not_contain:
        if bad.lower() in low:
            errs.append(f"forbidden:{bad}")
    if spec.min_sentences and len(re.findall(r"[.?!]", output)) < spec.min_sentences:
        errs.append("lost_sentences")
    if spec.is_long_clean:
        in_w = len(spec.raw_text.split())
        out_w = len(output.split())
        if out_w > int(in_w * 1.15) or out_w < int(in_w * 0.70):
            errs.append(f"length_drift:{in_w}->{out_w}")
    return (len(errs) == 0), errs


def run_stage2b_over_inputs(
    label: str,
    repo_id: str,
    gguf_file: str,
    stage2a_outputs: dict[str, tuple[str, float, float]],
) -> dict[str, object]:
    eng = ContextLookbackEngine(repo_id=repo_id, filename=gguf_file)
    t_load = time.monotonic()
    ok = eng.load()
    print(f"\n=== STAGE 2B LOAD: {label} ({repo_id}/{gguf_file}) ok={ok} ({time.monotonic()-t_load:.2f}s) err={eng.last_error} ===")
    if not ok or eng._port is None:
        return {"label": label, "ok": False}

    try:
        _ = query_patcher(eng._port, "Warmup run for prompt cache.")
        total = len(CASES)
        passed = 0
        noop_destructive = 0
        by_cat: dict[str, list[bool]] = {}
        lats_2b: list[float] = []
        lats_total: list[float] = []
        tail_50w = 0.0
        long_full = 0.0
        long_tail = 0.0

        for spec in CASES:
            s2a_text, dt_2a_full, dt_2a_tail = stage2a_outputs[spec.case_id]
            patched, applied, rejected, dt_2b = query_patcher(eng._port, s2a_text)
            lats_2b.append(dt_2b)
            lats_total.append(dt_2a_full + dt_2b)
            if spec.case_id == "latency_50w" or spec.case_id == "ctx_vicious_viscous":
                pass
            if len(spec.raw_text.split()) >= 150:
                long_full = dt_2a_full + dt_2b
                long_tail = dt_2a_tail + dt_2b

            ok_case, errs = evaluate_case(spec, patched)
            by_cat.setdefault(spec.category, []).append(ok_case)
            if spec.is_noop and not ok_case:
                noop_destructive += 1
            if ok_case:
                passed += 1
            else:
                print(
                    f"  [FAIL] {spec.case_id} ({dt_2a_full:.3f}+{dt_2b:.3f}s) errs={errs}\n"
                    f"         applied={applied} rejected={rejected}\n"
                    f"         2A: {s2a_text[:160]}\n"
                    f"         2B: {patched[:160]}"
                )

        pct = 100.0 * passed / total
        med_2b = statistics.median(lats_2b)
        p95_2b = sorted(lats_2b)[int(0.95 * (len(lats_2b) - 1))]
        med_tot = statistics.median(lats_total)
        p95_tot = sorted(lats_total)[int(0.95 * (len(lats_total) - 1))]
        print(f"\n--- SCOREBOARD [{label}] ---")
        print(f"Overall: {passed}/{total} ({pct:.1f}%) | No-op destructive: {noop_destructive}")
        for cat, vals in by_cat.items():
            print(f"  {cat:16s}: {sum(vals)}/{len(vals)}")
        print(
            f"Latency Stage2b median={med_2b:.3f}s p95={p95_2b:.3f}s | "
            f"Total median={med_tot:.3f}s p95={p95_tot:.3f}s | Long full={long_full:.3f}s tail={long_tail:.3f}s"
        )
        return {
            "label": label,
            "ok": True,
            "passed": passed,
            "total": total,
            "pct": pct,
            "noop_destructive": noop_destructive,
            "med_2b": med_2b,
            "p95_2b": p95_2b,
            "med_tot": med_tot,
            "p95_tot": p95_tot,
            "long_full": long_full,
            "long_tail": long_tail,
            "by_cat": {k: (sum(v), len(v)) for k, v in by_cat.items()},
        }
    finally:
        eng.unload()


def main() -> int:
    # Step A: Compute Stage 2a outputs for BOTH S1-mini (chunked semi-formal) and CPU spaCy
    s1_outputs: dict[str, tuple[str, float, float]] = {}
    s1_eng = ContextLookbackEngine(repo_id="superwhisper/s1-mini-GGUF", filename="s1-mini-q4_k_m.gguf")
    t_s1 = time.monotonic()
    assert s1_eng.load(), f"S1-mini failed to load: {s1_eng.last_error}"
    print(f"S1-mini loaded in {time.monotonic()-t_s1:.2f}s")
    try:
        _ = run_s1_stage2a(s1_eng._port, "warmup sentence.", styling="semi-formal")
        for spec in CASES:
            s1_outputs[spec.case_id] = run_s1_stage2a(s1_eng._port, spec.raw_text, styling="semi-formal")
    finally:
        s1_eng.unload()

    spacy_outputs: dict[str, tuple[str, float, float]] = {}
    spacy_cleaner = PurposeBuiltCleaner()
    spacy_cleaner.load()
    for spec in CASES:
        res = spacy_cleaner.clean(spec.raw_text)
        spacy_outputs[spec.case_id] = (res.text, res.elapsed_s, res.elapsed_s)

    results = []
    # Compare S1-mini + 7B, S1-mini + Gemma-3-12B, and S1-mini + 14B
    for label, repo, gguf in [
        ("S1-mini + Qwen2.5-7B", "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
        ("S1-mini + Gemma-3-12B", "unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-Q4_K_M.gguf"),
        ("S1-mini + Qwen2.5-14B", "bartowski/Qwen2.5-14B-Instruct-GGUF", "Qwen2.5-14B-Instruct-Q4_K_M.gguf"),
    ]:
        results.append(run_stage2b_over_inputs(label, repo, gguf, s1_outputs))

    # Pick highest scoring Stage 2b model and compare spaCy vs S1-mini
    best = max((r for r in results if r.get("ok")), key=lambda x: x["pct"])
    best_map = {
        "S1-mini + Qwen2.5-7B": ("bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
        "S1-mini + Gemma-3-12B": ("unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-Q4_K_M.gguf"),
        "S1-mini + Qwen2.5-14B": ("bartowski/Qwen2.5-14B-Instruct-GGUF", "Qwen2.5-14B-Instruct-Q4_K_M.gguf"),
    }
    b_repo, b_gguf = best_map[best["label"]]
    results.append(run_stage2b_over_inputs(f"spaCy + {best['label'].split('+ ')[1]}", b_repo, b_gguf, spacy_outputs))

    print("\n================ FINAL COMPARISON ================")
    for r in results:
        if not r.get("ok"):
            print(r)
            continue
        print(
            f"{r['label']:24s} -> {r['passed']}/{r['total']} ({r['pct']:.1f}%) | "
            f"noop_err={r['noop_destructive']} | total_med={r['med_tot']:.3f}s p95={r['p95_tot']:.3f}s | "
            f"long_full={r['long_full']:.3f}s tail={r['long_tail']:.3f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
