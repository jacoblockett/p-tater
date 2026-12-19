"""Fast local phonetic encoding and candidate retrieval for ASR error correction."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import re
from typing import Any

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "so", "if", "of", "to", "in", "on", "at",
        "for", "with", "by", "as", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "have", "has", "had", "it", "its", "that", "this",
        "these", "those", "not", "no", "we", "you", "they", "i", "he", "she", "my",
        "your", "our", "their", "his", "her", "me", "us", "them", "there", "here",
        "than", "then", "just", "very", "too", "also", "will", "would", "can", "could",
        "should", "what", "which", "who", "when", "where", "why", "how", "yes", "yeah",
        "okay", "ok", "sure", "all", "some", "any", "more", "most", "out", "up", "down",
        "off", "over", "into", "from", "about", "after", "before", "now", "like", "well",
        "know", "mean", "got", "get", "go", "going", "say", "said", "make", "need",
        "want", "think", "really", "actually", "basically", "literally", "kind", "sort",
        "thing", "things", "way", "time", "right", "good", "bad", "new", "old", "big",
        "little", "work", "use", "using", "used", "see", "look", "back", "still", "even",
        "much", "many", "only", "very", "here", "there", "when", "then", "than", "both",
    }
)

# Compact lexicon of distinctive proper nouns, libraries, frameworks, CLIs, and tools.
# Intentionally excludes ordinary everyday English words (e.g. Cursor, Linear, Resend,
# Slack, Discord, Docker, Unity, Swift, Rust, Stripe, Whisper, Notion, Astro, Remix, Go, Excel).
BUILTIN_PHONETIC_LEXICON: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # Web / JS
    ("SvelteKit", "web framework", ("svelte kit", "svelt kit")),
    ("Svelte", "JS UI framework", ("svelt",)),
    ("Lucide", "icon library", ("lucid",)),
    ("Tailwind", "CSS framework", ("tail wind",)),
    ("TypeScript", "typed JavaScript", ("type script",)),
    ("JavaScript", "programming language", ("java script",)),
    ("Next.js", "React web framework", ("next js", "nextjs")),
    ("Nuxt", "Vue web framework", ()),
    ("Node.js", "JavaScript runtime", ("node js", "nodejs")),
    ("Vite", "frontend build tool", ("veet",)),
    ("pnpm", "JS package manager", ("p npm",)),
    ("SolidJS", "JS UI framework", ("solid js",)),
    ("HTMX", "HTML library", ("html x", "h t m x")),
    ("Shadcn", "UI component library", ("shad cn", "chad cn")),
    ("Radix", "UI primitive library", ()),
    ("Playwright", "browser test tool", ("play right",)),
    ("Vitest", "JS test runner", ("v test",)),
    ("ESLint", "JS linter", ("es lint",)),
    ("Prettier", "code formatter", ()),
    ("Webpack", "JS bundler", ("web pack",)),
    ("Turborepo", "monorepo build tool", ("turbo repo",)),
    ("Three.js", "3D JS library", ("three js",)),
    ("WebGL", "browser 3D API", ("web gl",)),
    ("WebGPU", "browser GPU API", ("web gpu",)),
    ("WebSocket", "realtime web protocol", ("web socket",)),
    ("Bun", "JS runtime", ()),
    ("Deno", "JS runtime", ()),
    ("React", "UI library", ()),
    ("Preact", "lightweight React", ("pre act",)),
    ("Qwik", "web framework", ()),
    ("tRPC", "TypeScript RPC", ("t rpc",)),
    ("Zod", "schema validation library", ()),
    ("Storybook", "UI component workbench", ("story book",)),
    ("Cypress", "E2E test tool", ()),
    ("Puppeteer", "browser automation library", ()),
    ("Rollup", "JS bundler", ("roll up",)),
    ("esbuild", "JS bundler", ("es build",)),
    ("TanStack", "web state libraries", ("tan stack",)),
    # Backend / Data / Infra
    ("PostgreSQL", "SQL database", ("postgres", "post gress", "postgres ql")),
    ("Postgres", "SQL database", ("post gress",)),
    ("SQLite", "embedded SQL database", ("sql lite", "sequel lite")),
    ("MySQL", "SQL database", ("my sql", "my sequel")),
    ("Supabase", "Postgres backend platform", ("super base", "supa base")),
    ("Prisma", "TypeScript ORM", ()),
    ("Drizzle", "TypeScript ORM", ()),
    ("GraphQL", "API query language", ("graph ql",)),
    ("FastAPI", "Python web framework", ("fast api",)),
    ("Django", "Python web framework", ()),
    ("Golang", "Go programming language", ("go lang",)),
    ("Redis", "in-memory datastore", ()),
    ("MongoDB", "document database", ("mongo db",)),
    ("DynamoDB", "AWS NoSQL database", ("dynamo db",)),
    ("ClickHouse", "analytics database", ("click house",)),
    ("DuckDB", "embedded analytics DB", ("duck db",)),
    ("Kafka", "event streaming platform", ()),
    ("RabbitMQ", "message broker", ("rabbit mq",)),
    ("Kubernetes", "container orchestrator", ()),
    ("kubectl", "Kubernetes CLI", ("kube control", "cube control", "kube cuddle")),
    ("Helm", "Kubernetes package manager", ()),
    ("Nginx", "web server", ("engine x",)),
    ("Caddy", "web server", ()),
    ("Cloudflare", "edge cloud platform", ("cloud flare",)),
    ("Vercel", "web hosting platform", ()),
    ("Netlify", "web hosting platform", ()),
    ("Railway", "cloud app platform", ()),
    ("Terraform", "infrastructure tool", ("terra form",)),
    ("Ansible", "automation tool", ()),
    ("Grafana", "observability dashboard", ()),
    ("Prometheus", "metrics monitoring", ()),
    ("Datadog", "observability platform", ("data dog",)),
    ("Sentry", "error tracking platform", ()),
    ("PostHog", "product analytics", ("post hog",)),
    ("gRPC", "RPC framework", ("g rpc",)),
    ("OAuth", "auth protocol", ("o auth",)),
    ("JWT", "auth token format", ()),
    ("JSON", "data format", ()),
    ("YAML", "config format", ()),
    ("TOML", "config format", ()),
    ("Graphviz", "graph visualization tool", ("graph viz",)),
    # Python / AI / Desktop / OS
    ("PySide6", "Python Qt library", ("pie side six", "pyside six", "pie side 6")),
    ("PyQt6", "Python Qt library", ("pie qt six", "py qt 6")),
    ("PyTorch", "ML framework", ("pie torch",)),
    ("TensorFlow", "ML framework", ("tensor flow",)),
    ("spaCy", "Python NLP library", ("spacey",)),
    ("pytest", "Python test runner", ("pie test",)),
    ("Pydantic", "Python validation library", ("pi dantic",)),
    ("SQLAlchemy", "Python ORM", ("sql alchemy", "sequel alchemy")),
    ("NumPy", "Python math library", ("num pie",)),
    ("SciPy", "Python science library", ("sigh pie",)),
    ("ONNX", "ML runtime format", ("onyx",)),
    ("CUDA", "NVIDIA GPU platform", ()),
    ("cuDNN", "NVIDIA deep learning lib", ("cu dnn",)),
    ("Vulkan", "GPU graphics API", ("vulcan",)),
    ("DirectX", "Windows graphics API", ("direct x",)),
    ("GGUF", "quantized model format", ()),
    ("llama.cpp", "local LLM runtime", ("llama cpp",)),
    ("Ollama", "local LLM runner", ("o llama",)),
    ("vLLM", "LLM inference engine", ("v llm",)),
    ("Qwen", "Alibaba LLM family", ("quin", "quinn")),
    ("Parakeet", "NVIDIA speech model", ("parakit",)),
    ("OpenAI", "AI lab", ("open ai",)),
    ("Anthropic", "AI lab", ()),
    ("ChatGPT", "OpenAI chat model", ("chat gpt",)),
    ("DeepSeek", "AI model family", ("deep seek",)),
    ("Mistral", "AI model family", ()),
    ("Hugging Face", "ML model hub", ("hugging face",)),
    ("LangChain", "LLM framework", ("lang chain",)),
    ("Antigravity", "AI coding app", ("anti gravity",)),
    ("CachyOS", "Arch Linux distro", ("cashy os", "catchy os")),
    ("NixOS", "declarative Linux distro", ("nix os",)),
    ("GitHub", "code hosting platform", ("git hub",)),
    ("GitLab", "code hosting platform", ("git lab",)),
    ("Figma", "UI design tool", ()),
    ("Obsidian", "note-taking app", ()),
    ("UserJot", "feedback platform", ("user jot",)),
    ("Tauri", "Rust desktop framework", ("tory",)),
    ("Neovim", "code editor", ("neo vim",)),
    ("PyCharm", "Python IDE", ("pie charm",)),
    ("WebStorm", "JS IDE", ("web storm",)),
    ("Xcode", "Apple IDE", ("x code",)),
    ("PowerShell", "Windows shell", ("power shell",)),
    ("MuJoCo", "physics simulator", ()),
    ("FFmpeg", "media processing CLI", ("f f mpeg", "ff mpeg")),
    ("OpenCV", "computer vision library", ("open cv",)),
    ("WASM", "WebAssembly format", ()),
)

_LEXICON_NORM_SKIP_SHORT: frozenset[str] = frozenset({"bun", "zod", "jwt", "qwik"})
_LEXICON_REJECT_WORDS: frozenset[str] = frozenset(
    {
        "pretty", "done", "doing", "catch", "there", "theres", "words", "word",
        "try", "open", "vote", "next", "three", "spelt", "spelled", "say", "saying",
        "message", "post", "page", "violation", "violin",
        "graph", "project", "space", "send", "user", "might",
    }
)


@dataclass(frozen=True)
class PhoneticCandidate:
    span: str
    term: str
    hint: str
    score: float
    source: str  # "glossary" | "context" | "lexicon"


def normalize_spoken_digits(text: str) -> str:
    """Map spoken digit words to numerals when adjacent to alphanumeric tokens."""
    toks = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    if len(toks) < 2:
        return " ".join(toks)
    out: list[str] = []
    for i, t in enumerate(toks):
        if t in _DIGIT_WORDS:
            has_neighbor = (i > 0 and toks[i - 1] not in _STOP_WORDS) or (
                i + 1 < len(toks) and toks[i + 1] not in _STOP_WORDS
            )
            out.append(_DIGIT_WORDS[t] if has_neighbor else t)
        else:
            out.append(t)
    return " ".join(out)


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", normalize_spoken_digits(text).lower())


def phonetic_skeleton(text: str) -> str:
    """Encode text into a compact English consonant skeleton preserving leading sound."""
    s = re.sub(r"[^a-z0-9]", "", normalize_spoken_digits(text).lower())
    if not s:
        return ""
    s = re.sub(r"^k", "c", s)
    s = re.sub(r"^wr", "r", s)
    s = re.sub(r"^kn", "n", s)
    s = re.sub(r"e$", "", s) if len(s) > 3 and s[-2] not in "aeiou" else s
    for src, dst in (
        ("ph", "f"),
        ("ck", "k"),
        ("qu", "kw"),
        ("sh", "s"),
        ("ch", "s"),
        ("zh", "s"),
        ("ti", "s"),
        ("ci", "s"),
        ("th", "t"),
        ("wh", "w"),
        ("gh", ""),
        ("x", "ks"),
        ("pie", "pi"),
        ("ee", "i"),
        ("ea", "i"),
        ("oo", "u"),
        ("ai", "a"),
        ("ay", "a"),
        ("ce", "se"),
        ("cy", "sy"),
    ):
        s = s.replace(src, dst)
    s = s.replace("q", "k").replace("c", "k").replace("z", "s").replace("y", "i")
    if not s:
        return ""
    head = s[0]
    tail = re.sub(r"[aeiouh]+", "", s[1:])
    return re.sub(r"(.)\1+", r"\1", head + tail)


def broad_phonetic_key(text: str) -> str:
    """Map acoustically confusable English consonant classes into a coarse phonetic key."""
    s = re.sub(r"[^a-z0-9]", "", normalize_spoken_digits(text).lower())
    if not s:
        return ""
    s = re.sub(r"e$", "", s) if len(s) > 3 and s[-2] not in "aeiou" else s
    s = s.replace("ph", "f").replace("ck", "k").replace("qu", "kw")
    s = s.replace("gh", "").replace("wh", "w").replace("wr", "r").replace("kn", "n")
    s = s.replace("sh", "s").replace("ch", "s").replace("zh", "s").replace("th", "t")
    s = s.replace("x", "ks")
    mapped: list[str] = []
    for idx, ch in enumerate(s):
        if ch in "pbfv":
            mapped.append("P")
        elif ch in "td":
            mapped.append("T")
        elif ch in "kgcq":
            mapped.append("K")
        elif ch in "sz":
            mapped.append("S")
        elif ch in "mn":
            mapped.append("N")
        elif ch == "l":
            mapped.append("L")
        elif ch == "r":
            mapped.append("R")
        elif ch.isdigit():
            mapped.append(ch)
        elif idx == 0 and ch == "w":
            mapped.append("W")
        elif idx == 0 and ch in "aeiouy":
            mapped.append("A")
        elif ch in "wy":
            continue
        elif ch in "aeiouh":
            continue
        else:
            mapped.append(ch.upper())
    out = "".join(mapped)
    return re.sub(r"(.)\1+", r"\1", out)


def _similarity_from_keys(
    va: str,
    vb: str,
    sk_a: str,
    sk_b: str,
    bk_a: str,
    bk_b: str,
) -> float:
    if va == vb:
        return 0.99
    min_len = min(len(va), len(vb))
    max_len = max(len(va), len(vb))
    len_ratio = min_len / float(max_len)
    if len_ratio < 0.48:
        return 0.0

    ch_ratio = difflib.SequenceMatcher(None, va, vb).ratio()
    if va[0] != vb[0] and not (bk_a and bk_b and bk_a[0] == bk_b[0]):
        if ch_ratio < 0.55:
            bk_ratio = difflib.SequenceMatcher(None, bk_a, bk_b).ratio() if (bk_a and bk_b) else 0.0
            if bk_ratio < 0.80:
                return 0.0
        else:
            bk_ratio = difflib.SequenceMatcher(None, bk_a, bk_b).ratio() if (bk_a and bk_b) else 0.0
    else:
        bk_ratio = difflib.SequenceMatcher(None, bk_a, bk_b).ratio() if (bk_a and bk_b) else 0.0

    sk_ratio = difflib.SequenceMatcher(None, sk_a, sk_b).ratio() if (sk_a and sk_b) else 0.0

    # Short consonant skeletons (e.g. "spell" SPL vs "SQL" SKL) must not match on 1-of-3 substitution.
    if min(len(sk_a), len(sk_b)) <= 3 and max(len(sk_a), len(sk_b)) <= 3 and sk_a != sk_b and bk_a != bk_b:
        if ch_ratio < 0.65:
            return min(0.42, ch_ratio)

    score = max(
        0.45 * bk_ratio + 0.35 * sk_ratio + 0.20 * ch_ratio,
        0.55 * sk_ratio + 0.45 * ch_ratio,
        0.90 * ch_ratio,
    )
    if len_ratio < 0.65:
        score *= 0.82
    return min(1.0, score)


def phonetic_similarity(a: str, b: str) -> float:
    """Return 0..1 acoustic+graphemic similarity rejecting incompatible-length mismatches."""
    ca = _compact_alnum(a)
    cb = _compact_alnum(b)
    if not ca or not cb:
        return 0.0
    if ca == cb:
        return 1.0

    # Strip trailing plural 's' only when testing longer words (e.g. "spell kits" vs "SvelteKit").
    variants_a = [ca]
    if len(ca) >= 6 and ca.endswith("s") and not ca.endswith("ss"):
        variants_a.append(ca[:-1])
    variants_b = [cb]
    if len(cb) >= 6 and cb.endswith("s") and not cb.endswith("ss"):
        variants_b.append(cb[:-1])

    best = 0.0
    for va in variants_a:
        sk_a = phonetic_skeleton(va)
        bk_a = broad_phonetic_key(va)
        for vb in variants_b:
            sk_b = phonetic_skeleton(vb)
            bk_b = broad_phonetic_key(vb)
            score = _similarity_from_keys(va, vb, sk_a, sk_b, bk_a, bk_b)
            if score > best:
                best = score
    return min(1.0, best)


def _split_vocab_entry(entry: str) -> tuple[str, str]:
    text = str(entry or "").strip()
    if " (" in text and text.endswith(")"):
        term, rest = text.split(" (", 1)
        return term.strip(), rest[:-1].strip()
    return text, ""


def _is_distinctive_token(tok: str) -> bool:
    clean = tok.strip(".,;:!?\"'()[]")
    if len(clean) < 3:
        return False
    low = clean.lower()
    if low in _STOP_WORDS:
        return False
    if any(c.isupper() for c in clean[1:]) or any(c.isdigit() or c in "._-" for c in clean):
        return True
    if clean[0].isupper() and clean.isalpha():
        return True
    return False


def _extract_word_tokens(raw_text: str, words: list[Any] | None = None) -> list[tuple[str, float | None]]:
    """Extract cleaned word tokens paired with optional acoustic confidence."""
    if words:
        out: list[tuple[str, float | None]] = []
        for w in words:
            txt = str(getattr(w, "text", "") or "").strip()
            if not txt:
                continue
            conf = getattr(w, "confidence", None)
            conf_f = float(conf) if isinstance(conf, (int, float)) else None
            sub_toks = re.findall(r"[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*", txt)
            for st in sub_toks:
                out.append((st, conf_f))
        if out:
            return out
    return [(t, None) for t in re.findall(r"[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*", raw_text or "")]


def _build_candidate_pool(
    vocabulary: list[str] | tuple[str, ...] | None,
    context: Any | None,
    extra_terms: list[str] | tuple[str, ...] | None,
) -> list[tuple[str, str, tuple[str, ...], str, int]]:
    """Build deduplicated list of (term, hint, aliases, source, priority)."""
    pool: list[tuple[str, str, tuple[str, ...], str, int]] = []
    seen: set[str] = set()

    def _add(term: str, hint: str, aliases: tuple[str, ...], source: str, priority: int) -> None:
        t = " ".join((term or "").split()).strip()
        key = _compact_alnum(t)
        if not key or len(key) < 2 or key in seen:
            return
        seen.add(key)
        pool.append((t, hint.strip(), aliases, source, priority))

    for entry in vocabulary or ():
        term, hint = _split_vocab_entry(str(entry))
        if term:
            _add(term, hint, (), "glossary", 3)

    if context is not None:
        for field_name in ("app_name", "window_title", "control_name"):
            val = str(getattr(context, field_name, "") or "")
            for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]{2,}", val):
                if _is_distinctive_token(tok):
                    _add(tok, "active window", (), "context", 2)

    for term in extra_terms or ():
        t = str(term or "").strip()
        if t and (_is_distinctive_token(t) or len(t.split()) >= 2):
            _add(t, "earlier in dictation", (), "context", 2)

    for term, hint, aliases in BUILTIN_PHONETIC_LEXICON:
        _add(term, hint, aliases, "lexicon", 1)

    return pool


def retrieve_phonetic_candidates(
    raw_text: str,
    *,
    words: list[Any] | None = None,
    vocabulary: list[str] | tuple[str, ...] | None = None,
    context: Any | None = None,
    extra_terms: list[str] | tuple[str, ...] | None = None,
    max_candidates: int = 6,
) -> list[PhoneticCandidate]:
    """Scan raw transcript 1-3 word spans for phonetically close glossary/context/lexicon terms."""
    if not raw_text or max_candidates <= 0:
        return []
    tokens = _extract_word_tokens(raw_text, words=words)
    if not tokens:
        return []

    pool = _build_candidate_pool(vocabulary, context, extra_terms)
    if not pool:
        return []

    # Precompute compact, skeleton, and broad phonetic keys once per form for sub-20ms scanning.
    indexed_pool: list[
        tuple[str, str, str, str, int, list[tuple[str, str, str, str, int]]]
    ] = []
    # Bucket forms by first broad-key char AND length range to prune ~90% of comparisons immediately.
    by_bk_head: dict[str, list[int]] = {}
    for term, hint, aliases, source, priority in pool:
        forms_raw = dict.fromkeys([term, *aliases])
        form_entries: list[tuple[str, str, str, str, int]] = []
        for form in forms_raw:
            fc = _compact_alnum(form)
            if not fc:
                continue
            sk_f = phonetic_skeleton(fc)
            bk_f = broad_phonetic_key(fc)
            form_entries.append((fc, sk_f, bk_f, bk_f[:1], len(fc)))
            if len(fc) >= 6 and fc.endswith("s") and not fc.endswith("ss"):
                fc2 = fc[:-1]
                sk2 = phonetic_skeleton(fc2)
                bk2 = broad_phonetic_key(fc2)
                form_entries.append((fc2, sk2, bk2, bk2[:1], len(fc2)))
        idx_pos = len(indexed_pool)
        indexed_pool.append((term, hint, source, _compact_alnum(term), priority, form_entries))
        heads = {fe[3] for fe in form_entries if fe[3]}
        heads.update(form[0].lower() for form in forms_raw if form)
        for h in heads:
            by_bk_head.setdefault(h, []).append(idx_pos)

    best_by_term: dict[str, tuple[int, float, PhoneticCandidate]] = {}
    n_tok = len(tokens)
    seen_span_keys: dict[str, float] = {}

    for i in range(n_tok):
        for width in (1, 2, 3):
            j = i + width
            if j > n_tok:
                break
            span_items = tokens[i:j]
            span_toks = [t for t, _ in span_items]
            low_toks = [t.lower() for t in span_toks]

            all_stop = all(t in _STOP_WORDS for t in low_toks)
            if width == 1 and (all_stop or len(low_toks[0]) < 3):
                continue

            span_text = " ".join(span_toks)
            span_compact = _compact_alnum(span_text)
            span_len = len(span_compact)
            if span_len < 3:
                continue

            has_low_conf = any(conf is not None and conf < 0.72 for _, conf in span_items)
            conf_bonus = 0.05 if has_low_conf else 0.0

            # Precompute span variants once per unique (span_compact, has_low_conf).
            bk_s = broad_phonetic_key(span_compact)
            sk_s = phonetic_skeleton(span_compact)
            span_variants = [(span_compact, sk_s, bk_s, span_len)]
            if span_len >= 6 and span_compact.endswith("s") and not span_compact.endswith("ss"):
                sc2 = span_compact[:-1]
                span_variants.append((sc2, phonetic_skeleton(sc2), broad_phonetic_key(sc2), len(sc2)))

            cand_indices = set(by_bk_head.get(bk_s[:1], ()))
            cand_indices.update(by_bk_head.get(span_compact[:1], ()))
            if not cand_indices:
                continue

            # Skip repeated exact non-low-conf spans already scanned identically.
            cache_key = f"{span_text}|{int(has_low_conf)}"
            if cache_key in seen_span_keys:
                continue
            seen_span_keys[cache_key] = 1.0

            for pool_idx in cand_indices:
                term, hint, source, term_compact, priority, form_entries = indexed_pool[pool_idx]
                if source != "glossary" and all_stop:
                    continue
                if source == "context" and span_text.lower() == term.lower():
                    continue
                if source == "glossary":
                    # Avoid forcing -> arrows on normal everyday words/phrases (e.g. "I got it", "violin", "violation");
                    # glossary entries already live in Learned glossary with their context hint.
                    is_garbled = any(c.isupper() for c in span_text[1:])
                    if not is_garbled and not has_low_conf:
                        continue
                if source == "lexicon":
                    if width == 1 and re.sub(r"[^a-z]", "", low_toks[0]) in _LEXICON_REJECT_WORDS:
                        continue
                    if width >= 2 and "'" in span_text:
                        continue
                    if width >= 2 and all(re.sub(r"[^a-z]", "", t) in _LEXICON_REJECT_WORDS for t in low_toks):
                        continue
                    if width == 1 and term_compact in _LEXICON_NORM_SKIP_SHORT:
                        if low_toks[0] != term_compact:
                            continue
                if width >= 2 and source != "glossary":
                    if any(_compact_alnum(t) == term_compact for t in span_toks):
                        continue
                    if low_toks[0] in _STOP_WORDS or low_toks[-1] in _STOP_WORDS:
                        continue
                if span_text == term:
                    continue
                if width == 1 and span_compact == term_compact and span_text.lower() == term.lower():
                    if not (any(c.isupper() for c in term) or any(c.isdigit() or c in "._-" for c in term)):
                        continue

                best_form_score = 0.0
                best_ch_ratio = 0.0
                for fc, sk_f, bk_f, _head, flen in form_entries:
                    if min(span_len, flen) / float(max(span_len, flen)) < 0.48:
                        continue
                    if span_compact == fc:
                        best_form_score = 0.96
                        best_ch_ratio = 1.0
                        break
                    for sv, ssk, sbk, sv_len in span_variants:
                        if min(sv_len, flen) / float(max(sv_len, flen)) < 0.48:
                            continue
                        if sv == fc:
                            best_form_score = 0.96
                            best_ch_ratio = 1.0
                            break
                        sim = _similarity_from_keys(sv, fc, ssk, sk_f, sbk, bk_f)
                        if sim > best_form_score:
                            best_form_score = sim
                            best_ch_ratio = difflib.SequenceMatcher(None, sv, fc).ratio()
                    if best_form_score >= 0.96:
                        break

                if best_form_score <= 0.0:
                    continue

                if source == "lexicon" and best_form_score < 0.96:
                    if width >= 2 and any(re.sub(r"[^a-z]", "", t) in _LEXICON_REJECT_WORDS for t in low_toks):
                        continue
                    if best_ch_ratio < 0.62:
                        continue
                    if len(term_compact) <= 5 and best_ch_ratio < 0.80:
                        continue
                    if (
                        width == 1
                        and term_compact.startswith(span_compact)
                        and len(term_compact) - span_len >= 2
                        and best_ch_ratio < 0.78
                    ):
                        continue

                if source == "lexicon" and width == 1:
                    threshold = 0.78 - conf_bonus
                else:
                    threshold = 0.74 - conf_bonus

                if source == "lexicon" and width == 1 and span_len <= 4 and best_form_score < 0.88:
                    continue
                if width == 3 and low_toks[-1] in _STOP_WORDS and best_form_score < 0.88:
                    continue
                if width == 2 and low_toks[0] in _STOP_WORDS and source != "glossary" and best_form_score < 0.90:
                    continue
                if width == 2 and low_toks[1] in _STOP_WORDS and source != "glossary" and best_form_score < 0.90:
                    continue
                if best_form_score < threshold:
                    continue

                cand = PhoneticCandidate(
                    span=span_text,
                    term=term,
                    hint=hint,
                    score=round(best_form_score, 3),
                    source=source,
                )
                prev = best_by_term.get(term_compact)
                if prev is None or (priority, best_form_score) > (prev[0], prev[1]):
                    best_by_term[term_compact] = (priority, best_form_score, cand)

    ranked = sorted(
        best_by_term.values(),
        key=lambda item: (item[0], item[1]),
        reverse=True,
    )
    return [item[2] for item in ranked[:max_candidates]]
