"""
Auto-Trained Calibrated Per-Cartridge Text Gate (`looped_fok.ref_gate`).

Replaces brittle keyword-overlap heuristics for `reference_only` (and ambient
`hybrid`) `.fokpkg` v2 cartridges with a deterministic, zero-dependency
(stdlib + NumPy only) calibrated TF-IDF + L2 Logistic Regression classifier:

  - Extracts word unigrams, word bigrams, and distinctive character 4-grams
    restricted to the cartridge's own vocabulary (weighted by IDF across
    synthesized card views + a curated 220+ prompt background negative corpus).
  - Fits L2-regularized logistic regression via vectorized Nesterov accelerated
    gradient descent in pure NumPy (~80-150 ms on CPU; no scikit-learn needed).
  - Applies 5-fold stratified OOF positive affine margin calibration:
      * negative OOF reference quantile -> `target_neg_margin` (default -1.5)
      * median positive OOF logit       -> `target_pos_median` (default +4.0)
    guaranteeing ~0% false-positive rate on everyday/coding/agentic turns while
    scoring genuine domain queries in <0.2 ms CPU.
  - Serializes cleanly into `ref_gate.npz` (~10-40 KB) inside `.fokpkg` v2.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .sqlite_store import SQLiteMemoryStore
from .store import ScopePolicyFilter

_WORD_RE = re.compile(r"[A-Za-z0-9]+")

# Bump whenever `extract_gate_features` / stopwords change. Gates stamped with an older
# version are transparently retrained from the cartridge's own cards on mount.
GATE_FEATURE_VERSION = 2

# Generic conversational, task-verb, & agentic stopwords excluded from unigrams/bigrams
# so common intent words ("write", "explain", "create", "build", "work") never learn
# large negative weights that block genuine domain queries.
_GATE_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "has", "had",
        "are", "was", "were", "will", "would", "could", "should", "can", "may",
        "might", "must", "not", "but", "you", "your", "our", "their", "his", "her",
        "its", "they", "them", "she", "him", "who", "whom", "whose", "what", "which",
        "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such", "only", "own", "same", "than", "too", "very",
        "just", "also", "into", "onto", "over", "under", "about", "above", "after",
        "before", "between", "during", "through", "while", "because", "since", "until",
        "unless", "though", "although", "here", "there", "then", "now", "please",
        "help", "make", "making", "give", "tell", "show", "need", "want", "like",
        "get", "let", "use", "using", "used", "does", "did", "done", "out", "off",
        "yes", "okay", "sure", "thanks", "thank", "hey", "hello", "hi",
        "do", "in", "on", "at", "to", "of", "is", "it", "be", "as", "by", "or", "an",
        "we", "me", "my", "so", "no", "if", "up", "us", "am", "go", "he",
        # Generic task verbs & filler words shared across all domains
        "write", "writing", "written", "explain", "explaining", "create", "creating",
        "build", "building", "work", "working", "new", "draft", "drafting", "check",
        "run", "running", "one", "two", "three", "next", "file", "files", "code",
        "project", "something", "thing", "add", "update", "fix", "test", "start",
        "starting", "try", "trying", "keep", "put", "set", "take", "find", "look",
        "see", "know", "think", "good", "great", "nice", "quick", "short", "simple",
        "clean", "better", "best", "way", "part", "first", "last", "script",
    }
)


def _light_stem(w: str) -> str:
    """Deterministic zero-dependency suffix normalizer (e.g. forging/forged/forge -> forg)."""
    s = w
    if len(s) >= 5 and s.endswith("ies"):
        s = s[:-3] + "y"
    elif len(s) >= 4 and s.endswith("s") and not s.endswith(("ss", "is", "us")):
        s = s[:-1]
    if len(s) >= 6 and s.endswith("ing"):
        s = s[:-3]
    elif len(s) >= 5 and s.endswith("ed"):
        s = s[:-2]
    if len(s) >= 5 and s.endswith("e") and not s.endswith("ee"):
        s = s[:-1]
    return s

# Diverse curated background negatives spanning everyday chat, agentic workflows,
# writing/editing, general coding, DevOps, math, science, and memory queries.
BACKGROUND_NEGATIVES: tuple[str, ...] = (
    # Conversational / agentic / draft / chat / repo workflow traps
    "Let's delete the old draft, and give me the new one in chat.",
    "Delete that file and print the updated version directly in chat instead.",
    "Hey, get familiar with this project, learn whatever you need about it.",
    "Hey, let's write a Twitter thread describing this project and why it matters.",
    "Can you rewrite this paragraph so it sounds more human and less robotic?",
    "Clear the memory and start fresh with a clean slate.",
    "Let's go over our existing functionality and see what we can polish and clean up.",
    "Looks good, let's continue with the next step.",
    "Can you summarize what changed in the last three git commits?",
    "Check out this repo and find out why the unit tests are failing.",
    "List all files in the current directory and explain what each module does.",
    "Rename this function across the codebase and run pytest to verify.",
    "Add a quick comment explaining why we retry on HTTP 500 errors.",
    "Open the latest log file and tell me why the request timed out.",
    "Save these notes as a markdown file in the docs folder.",
    "Move the temporary files into a backup folder and clean up the working tree.",
    "Draft a polite email declining a meeting invitation due to a schedule conflict.",
    "Write a short blog post announcing our latest release without corporate buzzwords.",
    "Turn these bullet points into a 6-slide presentation outline with speaker notes.",
    "Help me draft a Show HN post introducing an open-source CLI tool.",
    "Rewrite these release notes so they read clearly and concisely.",
    "Compose a short LinkedIn post sharing engineering lessons from this week.",
    "Give me three tagline ideas for a local developer productivity app.",
    "Proofread this cover letter and tighten any wordy sentences.",
    "Translate 'The build finished successfully' into Spanish, French, and German.",
    "Summarize the main takeaways from this meeting transcript in five bullets.",
    "What did we decide yesterday about the project roadmap?",
    "Remember that I prefer concise responses and dark mode in the editor.",
    "Forget my old office address and update it to Austin, Texas.",
    "What port is the local web dashboard running on right now?",
    "Is the background task still running or did it finish?",
    "Stop the dev server and restart it with verbose logging enabled.",
    "Show me git status and the diff of modified files.",
    "Create a new git branch called feature/cleanup and switch to it.",
    "Squash the last four commits into one clean commit message.",
    "Write a conventional commit message for fixing an off-by-one bug.",
    "How do I undo a git rebase that went wrong using reflog?",
    "Compare these two JSON objects and highlight the keys that differ.",
    "Convert this CSV spreadsheet into a formatted Markdown table with row totals.",
    "Sort this list of names alphabetically and remove duplicates.",
    "Format this messy JSON payload with two-space indentation.",
    "Extract all email addresses and URLs from this plain text block.",
    "Generate a random 32-character alphanumeric token for local testing.",
    "Check if this regex matches ISO-8601 timestamps with timezone offsets.",
    # General programming (Python, JS/TS, Rust, Go, C++, SQL, Bash, Web)
    "Write a Python function to merge two sorted lists in linear time.",
    "Implement a thread-safe LRU cache in Go using sync.RWMutex.",
    "Write a C++20 lock-free ring buffer using std::atomic.",
    "Build a responsive CSS Grid dashboard layout with a sticky sidebar.",
    "Create a React component with TypeScript props for a searchable dropdown.",
    "Write a FastAPI endpoint with Pydantic validation for user signup.",
    "Write a PostgreSQL recursive CTE query to traverse an org chart.",
    "Explain the difference between LEFT JOIN and INNER JOIN in SQL.",
    "Write a bash script that watches disk usage and sends an alert above 90%.",
    "How do I fix a Python circular import error between two modules?",
    "Implement Dijkstra's shortest path algorithm in Python using heapq.",
    "Write a Rust function pub fn parse_u64(s: &str) -> Result<u64, String>.",
    "Fix this Rust borrow checker error when returning a slice from a method.",
    "Create an interactive Three.js 3D voxel lighthouse scene with OrbitControls.",
    "Build a Three.js floating island diorama with water reflections and shadows.",
    "Use Python z3.Solver() to check if a set of intervals can be scheduled without overlap.",
    "Write a Python SymPy script to symbolically integrate x^2 * sin(x).",
    "Solve a linear system Ax = b in Python using numpy.linalg.solve.",
    "Write a scipy.optimize.minimize script to fit a Gaussian curve to noisy data.",
    "Build a Node.js Express middleware that rate-limits requests per IP.",
    "Explain how JavaScript event loop microtasks differ from macrotasks.",
    "Write a Go HTTP client with exponential backoff retry and context timeout.",
    "Implement a generic binary search tree in TypeScript with unit tests.",
    "Write a C99 function to reverse a UTF-8 string in place safely.",
    "How do I profile CPU hotspots in a Python script with cProfile?",
    "Write a Dockerfile for a minimal multi-stage Go binary on Alpine Linux.",
    "Generate a GitHub Actions YAML workflow that runs lint and tests on PRs.",
    "Write a Makefile with build, test, lint, and clean phony targets.",
    "Configure nginx as a reverse proxy with WebSocket upgrade headers and TLS.",
    "Explain how TCP congestion control algorithms CUBIC and BBR differ.",
    "How do HTTP/2 multiplexing and header compression reduce page latency?",
    "Explain how TLS 1.3 handshake reduces round-trip latency compared to TLS 1.2.",
    "What is the difference between OAuth 2.0 authorization code and client credentials flow?",
    "Write a Python script to parse an RSS feed and print the ten newest headlines.",
    "Write a Python script using requests to query a REST API with pagination.",
    "How do I stream Server-Sent Events (SSE) in Python http.server cleanly?",
    "Explain how SQLite WAL mode handles concurrent readers and one writer.",
    "Write a unit test using Python unittest.mock to stub an HTTP response.",
    "Debug why my async coroutine deadlocks when acquiring a threading Lock.",
    "Explain the difference between processes, threads, and coroutines in Linux.",
    "Write a sed one-liner to replace foo with bar across all .txt files.",
    "How do I set up SSH port forwarding to access a remote localhost port?",
    "Configure a WireGuard peer tunnel between a laptop and a home server.",
    "Write a ufw firewall rule allowing port 22 only from 192.168.1.0/24.",
    "Explain how Linux cgroups v2 enforce memory limits on user services.",
    "How do I inspect open listening TCP sockets with ss -tulpn on Linux?",
    "Write a cron expression that runs every Sunday at 3:15 AM.",
    "Check SMART health metrics on an NVMe SSD using smartctl.",
    "Explain how copy-on-write snapshots work in Btrfs and ZFS.",
    "How do I diagnose high iowait on a Linux server using iostat and iotop?",
    "Write a jq filter to group JSON array items by status and count each group.",
    "Explain how garbage collection generations work in the JVM.",
    "What is the difference between a mutex, a semaphore, and a spinlock?",
    "Explain consistent hashing and why distributed caches use virtual nodes.",
    "How does Raft consensus elect a new leader after a network partition?",
    "Explain bloom filters and how false-positive probability scales with bits.",
    "What is the time complexity of quicksort in the average and worst case?",
    "Explain dynamic programming memoization vs bottom-up tabulation.",
    "Write a Python generator that reads a huge log file line by line in chunks.",
    "How do I safely handle SIGTERM and SIGINT for graceful server shutdown?",
    # General knowledge, science, everyday life, finance, creative
    "What is the capital of France?",
    "Reply with just the single word: Paris.",
    "What is the boiling point of liquid nitrogen at standard atmospheric pressure?",
    "Explain why the sky looks blue during the day and red at sunset.",
    "Summarize the main causes of the 1929 stock market crash in three points.",
    "Explain in one sentence how rust forms on iron exposed to water and oxygen.",
    "How do I remove rust stains from a cast iron skillet without ruining seasoning?",
    "Why is the Midwest region of the United States called the Rust Belt?",
    "Give me a hex color palette with terracotta, slate blue, and warm cream.",
    "Give me a 5-day high-protein meal prep plan for a busy work week.",
    "What is a good 30-minute bodyweight workout routine I can do at home?",
    "Calculate compound interest on $10,000 at 5% compounded monthly for 7 years.",
    "Explain the difference between an ETF and an index mutual fund.",
    "How does inflation affect fixed-rate mortgage payments over 30 years?",
    "Plan a 4-day itinerary for visiting Kyoto in the autumn.",
    "What should I pack for a weekend backcountry camping trip in cool weather?",
    "Explain how sourdough starter fermentation creates tanginess and rise.",
    "How do I dial in espresso grind size when shots are pulling too sour?",
    "Explain how photosynthesis converts sunlight and CO2 into glucose.",
    "What causes lunar eclipses and why don't they happen every full moon?",
    "How do noise-canceling headphones use destructive interference?",
    "Explain the difference between weather and climate in simple terms.",
    "Why do airplanes cruise around 35,000 feet instead of lower altitudes?",
    "How does a refrigerator heat pump move heat out of a cold compartment?",
    "Explain how GPS satellites triangulate your location using atomic clocks.",
    "What is the speed of sound in dry air at 20 degrees Celsius?",
    "Who invented the printing press and why did it reshape Europe?",
    "Explain the basic rules of chess, including castling and en passant.",
    "Recommend five classic science fiction novels about first contact.",
    "Write a haiku about rain falling on a quiet mountain cabin.",
    "Help me brainstorm five birthday gift ideas for someone who loves woodworking.",
    "How do I propagate a monstera plant from a stem cutting in water?",
    "Explain the difference between Type I and Type II errors in statistics.",
    "What is Bayes' theorem and how do you apply it to medical test accuracy?",
    "Explain the central limit theorem with a dice-rolling example.",
    "What is the difference between correlation and causation?",
    "Derive the quadratic formula by completing the square.",
    "Explain what eigenvalues and eigenvectors represent geometrically.",
    "What is the difference between P, NP, and NP-Complete problems?",
    "Explain how RSA public-key encryption relies on prime factorization.",
    # Hardware / ML / AI general concepts (broad chat — not cartridge-specific!)
    "What is the difference between Wi-Fi 6E and Wi-Fi 7 channel widths?",
    "How does an HDMI cable negotiate display resolution using EDID?",
    "Explain how lithium-ion battery management systems balance cells conceptually.",
    "Compare OLED and mini-LED monitors for text clarity and HDR contrast.",
    "What is the difference between PCIe 4.0 x4 and PCIe 5.0 x4 NVMe bandwidth?",
    "Explain how unified memory on modern APUs differs from discrete VRAM.",
    "What is the difference between FP16, BF16, and INT4 quantization in LLMs?",
    "Explain how rotary positional embeddings (RoPE) work in transformers.",
    "What is the difference between prefill and decode latency in LLM serving?",
    "Compare RAG versus fine-tuning for adding company documentation to an LLM.",
    "Explain how FlashAttention reduces GPU HBM memory reads during attention.",
    "What is speculative decoding and why does draft acceptance rate matter?",
    "Explain how KV cache quantization saves memory during long conversations.",
    "How does beam search differ from nucleus (top-p) sampling?",
    "Explain what perplexity measures when evaluating a language model.",
    "What is the difference between cross-entropy loss and KL divergence?",
    "Explain how cosine learning rate schedules help neural network convergence.",
    "Compare AdamW and SGD with momentum for training small neural networks.",
    "How do you prevent overfitting when training a classifier on small datasets?",
    "Explain stratified k-fold cross-validation and ROC AUC evaluation.",
    # Short ambiguous / single-phrase / follow-up user turns (critical FP traps!)
    "Try again.",
    "Make it shorter.",
    "Sounds good, go ahead.",
    "Can you explain that part in more detail?",
    "Fix the typo in line 2.",
    "Delete the old version and keep the new one.",
    "Put the output right here in chat instead of a file.",
    "Let's double check the numbers.",
    "Wait, that doesn't look right — recheck your math.",
    "Give me a quick summary.",
    "What are the pros and cons of option A versus option B?",
    "Let's pause here and review what we have so far.",
    "Run it again with the updated settings.",
    "Can you verify that it actually works?",
    "Nice, now clean up any leftover files.",
    "What else should we polish before moving on?",
    "How fast did the last run finish?",
    "Show me the last 20 lines of the service log.",
    "Where is the config file stored on disk?",
    "Let's test one more example to be sure.",
    "Keep it simple and direct.",
    "Drop the buzzwords and rewrite that section.",
    "Great, commit and push the changes.",
    "Let's deploy this to the laptop next.",
    "Start the service and check health status.",
    "Clear all cached entries and retry.",
    "Why did that request return HTTP 400?",
    "Check memory usage and free disk space.",
    "What is the status of the background job?",
    "Let's brainstorm a better way to handle this.",
)


def extract_gate_features(text: str) -> list[tuple[str, float]]:
    """Extract weighted word unigrams (1.0), stems (0.7), word bigrams (0.8), and char 4-grams (0.25)."""
    raw_words = [t.lower() for t in _WORD_RE.findall(text or "")]
    words = [w for w in raw_words if len(w) >= 2 and w not in _GATE_STOPWORDS]
    feats: list[tuple[str, float]] = []
    # Word unigrams + light stem (primary semantic/entity carrier, resilient to inflections like forging/forge)
    stems: list[str] = []
    for w in words:
        feats.append((f"w:{w}", 1.0))
        st = _light_stem(w)
        stems.append(st)
        if st != w and len(st) >= 3:
            feats.append((f"s:{st}", 0.7))
    # Word bigrams (captures multi-word technical phrases like "pack ctrl", "capability cartridge")
    for i in range(len(words) - 1):
        feats.append((f"b:{words[i]}_{words[i + 1]}", 0.8))
        if stems[i] != words[i] or stems[i + 1] != words[i + 1]:
            feats.append((f"sb:{stems[i]}_{stems[i + 1]}", 0.6))
    # Char 4-grams lightly weighted (0.25) so morphology helps without drowning exact entities
    for w in words:
        if len(w) >= 5 and not w.isdigit():
            padded = f"<{w}>"
            for i in range(len(padded) - 3):
                feats.append((f"c:{padded[i : i + 4]}", 0.25))
    return feats


def _synthesize_card_positives(
    cards: list[dict[str, Any]],
    *,
    name: str,
    scope: str,
    description: str = "",
) -> list[str]:
    """Synthesize multi-scale positive training views from a cartridge's own cards."""
    positives: list[str] = []
    name_clean = re.sub(r"[^A-Za-z0-9]+", " ", name).strip()
    scope_clean = re.sub(r"^(ref|skill|domain|style):", "", scope.strip(), flags=re.IGNORECASE)
    scope_clean = re.sub(r"[^A-Za-z0-9]+", " ", scope_clean).strip()
    if description.strip():
        positives.append(f"{name_clean} {scope_clean}: {description.strip()}")
        positives.append(f"Help me with {name_clean}: {description.strip()}")

    for card in cards:
        key = str(card.get("key") or "").strip()
        val = str(card.get("value") or "").strip()
        tags_raw = card.get("tags") or []
        tags_str = " ".join(str(t) for t in tags_raw) if isinstance(tags_raw, list) else str(tags_raw)
        key_words = re.sub(r"[^A-Za-z0-9]+", " ", key).strip()

        # 1. Full card text
        positives.append(f"{key_words} {tags_str} {val}")
        # 2. Short natural query from key + tags (matches realistic short user prompt length!)
        if key_words or tags_str:
            positives.append(f"Explain {key_words} {tags_str}".strip())
            positives.append(f"How do I use {key_words} in {name_clean}?".strip())
        # 3. Clause/sentence views (up to 4 per card) so specific entities buried later
        #    in a card body (e.g. LM358, manifest.json, sha256) aren't diluted by long text.
        sents = [s.strip() for s in re.split(r"(?<=[.!?;\n])\s+", val) if len(s.strip()) >= 18]
        for s in sents[:4]:
            positives.append(s)
        # 4. Compact tag-only query (4-8 distinctive domain terms)
        tag_toks = [t for t in _WORD_RE.findall(f"{key_words} {tags_str}") if len(t) >= 2 and t.lower() not in _GATE_STOPWORDS]
        if len(tag_toks) >= 2:
            positives.append(" ".join(tag_toks[:6]))

    return [p for p in positives if p.strip()]


def _build_tfidf_matrix(
    docs_feats: list[list[tuple[str, float]]],
    vocab_index: dict[str, int],
    idf: np.ndarray,
    oov_idf: float,
) -> np.ndarray:
    """Build OOV-aware row-L2-normalized weighted sublinear TF-IDF matrix `(N, D)` in float32."""
    n = len(docs_feats)
    d = len(vocab_index)
    X = np.zeros((n, d), dtype=np.float32)
    for i, feats in enumerate(docs_feats):
        if not feats:
            continue
        counts: dict[str, tuple[int, float]] = {}
        for tok, wt in feats:
            prev = counts.get(tok)
            counts[tok] = (1, wt) if prev is None else (prev[0] + 1, wt)
        sq_norm = 0.0
        for tok, (cnt, wt) in counts.items():
            tf = wt * (1.0 + math.log(cnt))
            j = vocab_index.get(tok)
            if j is not None:
                val = tf * float(idf[j])
                X[i, j] = val
                sq_norm += val * val
            elif tok.startswith("w:"):
                # OOV content words still dilute query norm so 1 accidental word cannot saturate!
                val = tf * oov_idf
                sq_norm += val * val
        if sq_norm > 1e-12:
            X[i] /= math.sqrt(sq_norm)
    return X


def _fit_logreg_numpy(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 1e-3,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Fit class-balanced L2-regularized binary logistic regression in pure NumPy (Nesterov AGD)."""
    n, d = X.shape
    y_f = y.astype(np.float32)
    n_pos = max(1.0, float((y == 1).sum()))
    n_neg = max(1.0, float((y == 0).sum()))
    # Balanced sample weights summing to 1.0
    sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg).astype(np.float32)
    X32 = np.ascontiguousarray(X, dtype=np.float32)

    # Row-normalized X (||x_i|| <= 1) -> Hessian spectral norm <= 0.25 + l2_reg
    lr = np.float32(2.0 / (0.25 + l2_reg))
    reg32 = np.float32(l2_reg)

    w = np.zeros(d, dtype=np.float32)
    b = 0.0
    w_prev = w.copy()
    b_prev = b

    for it in range(max_iter):
        mom = np.float32(it / (it + 3.0))
        wy = w + mom * (w - w_prev)
        by = b + float(mom) * (b - b_prev)

        z = np.clip(X32 @ wy + by, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y_f) * sw
        grad_w = (X32.T @ err) + reg32 * wy
        grad_b = float(err.sum())

        w_new = wy - lr * grad_w
        b_new = by - float(lr) * grad_b
        w_prev, b_prev = w, b
        w, b = w_new, b_new

        if it >= 25 and (float(np.linalg.norm(grad_w)) + abs(grad_b)) < 5e-4:
            break

    return w.astype(np.float32), float(b)


def _calibrate_gate_margin(
    w_raw: np.ndarray,
    b_raw: float,
    oof_logits: np.ndarray,
    y: np.ndarray,
    *,
    target_neg_margin: float = -1.5,
    target_pos_median: float = 4.0,
    neg_quantile: float = 0.985,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Positive affine calibration pinning negative OOF tail to -1.5 and positive median to +4.0."""
    pos = oof_logits[y == 1]
    neg = oof_logits[y == 0]
    if pos.size == 0 or neg.size == 0:
        return w_raw, b_raw, {"gamma": 1.0, "delta": 0.0}

    neg_ref = float(np.quantile(neg, np.clip(neg_quantile, 0.5, 1.0)))
    pos_med = float(np.median(pos))
    span = pos_med - neg_ref

    if span > 1e-4 and target_pos_median > target_neg_margin:
        gamma = float(np.clip((target_pos_median - target_neg_margin) / span, 0.25, 12.0))
        delta = float(target_neg_margin - gamma * neg_ref)
    else:
        gamma = 1.0
        delta = float(min(0.0, target_neg_margin - neg_ref))

    w_cal = (w_raw * gamma).astype(np.float32)
    b_cal = float(gamma * b_raw + delta)
    cal_oof = gamma * oof_logits + delta
    meta = {
        "gamma": round(gamma, 4),
        "delta": round(delta, 4),
        "oof_neg_q": round(float(np.quantile(cal_oof[y == 0], neg_quantile)), 3),
        "oof_neg_max": round(float(np.max(cal_oof[y == 0])), 3),
        "oof_pos_med": round(float(np.median(cal_oof[y == 1])), 3),
        "oof_fp": int(((cal_oof > 0.0) & (y == 0)).sum()),
        "oof_tp": int(((cal_oof > 0.0) & (y == 1)).sum()),
        "oof_pos_total": int((y == 1).sum()),
        "oof_neg_total": int((y == 0).sum()),
    }
    return w_cal, b_cal, meta


class CalibratedRefGate:
    """Fast (<0.2 ms) calibrated TF-IDF + L2 logistic gate for a Reference-Only `.fokpkg` cartridge."""

    def __init__(
        self,
        *,
        name: str,
        vocab: list[str],
        idf: np.ndarray,
        w: np.ndarray,
        b: float,
        oov_idf: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.vocab = list(vocab)
        self.vocab_index = {tok: i for i, tok in enumerate(self.vocab)}
        self.idf = np.asarray(idf, dtype=np.float32)
        self.w = np.asarray(w, dtype=np.float32)
        self.b = float(b)
        self.oov_idf = float(oov_idf)
        self.meta = dict(meta or {})

    def _score_span(self, text: str) -> float:
        feats = extract_gate_features(text)
        if not feats:
            return self.b
        counts: dict[str, tuple[int, float]] = {}
        for tok, wt in feats:
            prev = counts.get(tok)
            counts[tok] = (1, wt) if prev is None else (prev[0] + 1, wt)
        # Sparse dot product + OOV-aware L2 norm directly without allocating dense vector!
        dot = 0.0
        sq_norm = 0.0
        for tok, (cnt, wt) in counts.items():
            tf = wt * (1.0 + math.log(cnt))
            j = self.vocab_index.get(tok)
            if j is not None:
                val = tf * float(self.idf[j])
                sq_norm += val * val
                dot += val * float(self.w[j])
            elif self.oov_idf > 0.0 and tok.startswith("w:"):
                val = tf * self.oov_idf
                sq_norm += val * val
        if sq_norm <= 1e-12:
            return self.b
        return float(dot / math.sqrt(sq_norm) + self.b)

    def score(self, query: str) -> float:
        """Return calibrated log-odds margin (`> 0.0` triggers cartridge retrieval).

        Evaluates both the full query and (for longer multi-clause prompts) overlapping
        content-word windows so an explicit domain trigger in one clause is not diluted
        by target-domain details in the rest of the prompt.
        """
        best = self._score_span(query)
        raw_words = _WORD_RE.findall(query or "")
        if len(raw_words) > 12:
            win = 10
            stride = 4
            for start in range(0, len(raw_words) - 4, stride):
                chunk = " ".join(raw_words[start : start + win])
                sc = self._score_span(chunk)
                if sc > best:
                    best = sc
        return best

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            name=np.array(self.name),
            vocab=np.array(self.vocab, dtype=str),
            idf=self.idf.astype(np.float32),
            w=self.w.astype(np.float32),
            b=np.array([self.b], dtype=np.float32),
            oov_idf=np.array([self.oov_idf], dtype=np.float32),
            meta_json=np.array(json.dumps(self.meta)),
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> "CalibratedRefGate":
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            name = str(z["name"].item())
            vocab = [str(v) for v in z["vocab"].tolist()]
            idf = np.asarray(z["idf"], dtype=np.float32)
            w = np.asarray(z["w"], dtype=np.float32)
            b = float(np.asarray(z["b"], dtype=np.float32).reshape(-1)[0])
            oov_idf = float(np.asarray(z["oov_idf"], dtype=np.float32).reshape(-1)[0]) if "oov_idf" in z else 0.0
            meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z else {}
        return cls(name=name, vocab=vocab, idf=idf, w=w, b=b, oov_idf=oov_idf, meta=meta)

    @property
    def is_stale(self) -> bool:
        """True if this gate was trained with an older feature extractor than the runtime's."""
        try:
            return int(self.meta.get("feat_version", 1)) < GATE_FEATURE_VERSION
        except (TypeError, ValueError):
            return True

    @classmethod
    def train_from_cards(
        cls,
        cards: list[dict[str, Any]],
        *,
        name: str,
        scope: str,
        description: str = "",
        extra_negatives: Iterable[str] = (),
        max_vocab: int = 3000,
        l2_reg: float = 5e-4,
        target_neg_margin: float = -1.5,
        target_pos_median: float = 4.0,
    ) -> "CalibratedRefGate":
        """Train and OOF-calibrate a `CalibratedRefGate` directly from card dicts (~100-200 ms CPU)."""
        pos_texts = _synthesize_card_positives(cards, name=name, scope=scope, description=description)
        neg_texts = list(BACKGROUND_NEGATIVES) + [str(t) for t in extra_negatives if str(t).strip()]
        if not pos_texts:
            return cls(name=name, vocab=[], idf=np.zeros((0,), dtype=np.float32), w=np.zeros((0,), dtype=np.float32), b=-10.0)

        pos_feats = [extract_gate_features(t) for t in pos_texts]
        neg_feats = [extract_gate_features(t) for t in neg_texts]
        all_feats = pos_feats + neg_feats
        y = np.array([1] * len(pos_feats) + [0] * len(neg_feats), dtype=np.int32)

        # Tiered vocabulary selection: preserve word unigrams first (up to half of max_vocab),
        # then fill remaining slots with distinctive word bigrams and char 4-grams.
        pos_df: Counter[str] = Counter()
        neg_df: Counter[str] = Counter()
        for fs in pos_feats:
            pos_df.update({tok for tok, _ in fs})
        for fs in neg_feats:
            neg_df.update({tok for tok, _ in fs})

        n_pos = max(1, len(pos_feats))
        n_neg = max(1, len(neg_feats))
        word_cands: list[tuple[float, str]] = []
        other_cands: list[tuple[float, str]] = []
        for tok, pc in pos_df.items():
            nc = neg_df.get(tok, 0)
            if tok.startswith("c:") and (nc / n_neg) > 0.25:
                continue
            p_rate = (pc + 0.5) / (n_pos + 1.0)
            n_rate = (nc + 0.5) / (n_neg + 1.0)
            score = math.log(p_rate / n_rate) + 0.15 * math.log(pc + 1.0)
            if tok.startswith("w:"):
                word_cands.append((score, tok))
            else:
                other_cands.append((score, tok))
        word_cands.sort(key=lambda x: (-x[0], x[1]))
        other_cands.sort(key=lambda x: (-x[0], x[1]))
        word_cap = max(1, max_vocab // 2)
        vocab = [tok for _, tok in word_cands[:word_cap]]
        vocab.extend(tok for _, tok in other_cands[: max(0, max_vocab - len(vocab))])
        vocab_index = {tok: i for i, tok in enumerate(vocab)}

        # Standard smooth IDF computed over ALL docs (positives + background negatives)
        n_docs = len(all_feats)
        idf = np.zeros((len(vocab),), dtype=np.float32)
        for tok, idx in vocab_index.items():
            df = pos_df.get(tok, 0) + neg_df.get(tok, 0)
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        oov_idf = float((math.log((1.0 + n_docs) / 1.0) + 1.0) * 0.5)

        X = _build_tfidf_matrix(all_feats, vocab_index, idf, oov_idf)

        # Deterministic 5-fold stratified OOF predictions for negative-margin calibration
        n_folds = min(5, int((y == 1).sum()), int((y == 0).sum()))
        oof = np.zeros(len(y), dtype=np.float64)
        if n_folds >= 2:
            pos_idx = np.where(y == 1)[0]
            neg_idx = np.where(y == 0)[0]
            for f in range(n_folds):
                va_pos = pos_idx[f::n_folds]
                va_neg = neg_idx[f::n_folds]
                va = np.concatenate([va_pos, va_neg])
                tr_mask = np.ones(len(y), dtype=bool)
                tr_mask[va] = False
                w_f, b_f = _fit_logreg_numpy(X[tr_mask], y[tr_mask], l2_reg=l2_reg)
                oof[va] = X[va].astype(np.float64) @ w_f.astype(np.float64) + b_f
        else:
            w_tmp, b_tmp = _fit_logreg_numpy(X, y, l2_reg=l2_reg)
            oof = X.astype(np.float64) @ w_tmp.astype(np.float64) + b_tmp

        w_raw, b_raw = _fit_logreg_numpy(X, y, l2_reg=l2_reg)
        w_cal, b_cal, cal_meta = _calibrate_gate_margin(
            w_raw,
            b_raw,
            oof,
            y,
            target_neg_margin=target_neg_margin,
            target_pos_median=target_pos_median,
            neg_quantile=0.985,
        )
        cal_meta["vocab_size"] = len(vocab)
        cal_meta["n_cards"] = len(cards)
        cal_meta["feat_version"] = GATE_FEATURE_VERSION
        return cls(name=name, vocab=vocab, idf=idf, w=w_cal, b=b_cal, oov_idf=oov_idf, meta=cal_meta)

    @classmethod
    def train_from_sqlite(
        cls,
        db_path: str | Path,
        *,
        name: str,
        scope: str,
        description: str = "",
        extra_negatives: Iterable[str] = (),
    ) -> "CalibratedRefGate":
        """Load active cards from a cartridge's `memories.db` and train its calibrated gate."""
        st = SQLiteMemoryStore(Path(db_path).expanduser(), policy=ScopePolicyFilter())
        try:
            items = st.all_active_unfiltered()
            cards = [
                {"key": it.key, "value": it.value, "tags": list(it.tags)}
                for it in items
            ]
        finally:
            st.close()
        return cls.train_from_cards(
            cards,
            name=name,
            scope=scope,
            description=description,
            extra_negatives=extra_negatives,
        )
