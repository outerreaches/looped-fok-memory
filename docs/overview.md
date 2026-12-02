# Teaching Small Local Models to Know What They Know: Looped FOK Memory & Capability Cartridges

> **A high-level overview of our work on zero-prompt-token metacognition, surgical on-GPU memory, and swappable 28 MB capability cartridges for Inkling 2 Mini.**

---

## The Problem with How We Augment Small LLMs Today

If you run a small, fast local model on your own hardware—like **Inkling 2 Mini** (`Q4_K_XL` on a single Beelink Strix Halo workstation)—and want it to remember your projects *and* write frontier-grade specialist code (Rust, formal Z3 proofs, 3D shaders, GPU kernels), you usually get forced into three awkward tradeoffs:

1. **Always-On RAG (Retrieval-Augmented Generation):** Every single turn, an external retriever dumps chunks into the prompt—even when the user is just asking a general question. That burns context, slows prefill, and causes **false-positive hijacks** where irrelevant memories derail unrelated answers.
2. **Prompt Engineering & System-Prompt Bloat:** Stuffing thousands of tokens of coding rules, style guides, and domain instructions into the system prompt dilutes attention, inflates KV-cache memory, and still rarely lifts a small model's underlying capability ceiling.
3. **Fine-Tuning / LoRA:** Modifying the base weights (or keeping a LoRA permanently active) improves one narrow domain at the cost of **catastrophic forgetting**—subtly degrading general reasoning, tool calling, or other languages.

All three share the same root limitation: **the model itself has no quiet, zero-cost way to signal when it actually needs help—and no way to turn a specialist capability on for one turn while staying 100% untouched on the next.**

![Traditional Agent Stacks vs. Looped FOK Architecture](assets/fok_concept_comparison.png)

---

## What Looped FOK Does Differently

Humans don't dump their entire life history into working memory before answering *"What's the capital of France?"*. Instead, we experience a fast, pre-conscious **Feeling of Knowing (FOK)**: an internal metacognitive signal that says *"I know I have a personal fact about this—go look it up"*, *"That's important—remember it"*, or *"Switch into Rust systems mode."*

In a **looped transformer** like Inkling 2 Mini (which runs the same core transformer block across multiple recurrent passes), we discovered that this metacognitive signal is already linearly readable inside the **Pass-0 internal residual stream** (`[l_out-11; l_out-17]`)—**before a single output token is generated, and with zero extra prompt tokens.**

Even better, the internal directions for different metacognitive decisions turn out to be **nearly orthogonal** (`|cos| < 0.05`):
- **Read-FOK** (*"I need a stored memory to answer this"*)
- **Write-FOK** (*"The user just stated a durable fact, preference, or update"*)
- **Skill-FOK** (*"This turn requires a specialized domain cartridge—e.g. Rust, Three.js, or Z3"*)

That orthogonality lets us replace bloated prompts and fragile regex routers with a single unified on-GPU control plane:

### 1. 100% Silent Bit-Identity on General Turns
When none of the Pass-0 FOK probes fire, the GPU adapter kernel short-circuits (`fok_ctrl = 0`). General conversation, shell tool calls, and unrelated questions run through **100% bit-identical base Inkling 2 Mini**—zero perturbation, zero drift, zero catastrophic forgetting.

### 2. Surgical Single-Pass Memory (Slot 0)
When **Read-FOK** or **Write-FOK** fires on GPU:
- A lightweight **System-2 Coda Reader** verifies genuine retrieval need (`91.7%` forced false-positive rejection), eliminating the hijacks that plague always-on RAG.
- A single reserved sentinel token signals all four `(Read, Write)` quadrants in one pass—**no extra Write-FOK model call** and **zero text scent tokens**.
- Memories live in a local **SQLite WAL + FTS5** store (`<1 ms` bounded top-k retrieval across `10,000` active memories), and a tiny **`14.15 MB` Post-Coda adapter (Slot 0)** activates *only* on memory-active replays so the model integrates memories naturally without robotic disclaimers.

### 3. Swappable `28.3 MB` Capability Cartridges (Slots 1–3)
We realized the exact same on-GPU channel—**Pass-0 FOK gate + Post-Coda SwiGLU adapter**—can package **entire specialist skills** distilled from frontier teachers (like Kimi K3.1 Pro or DeepSeek V4.1 Flash) without touching the frozen `Q4_K_XL` base weights:
- Multiple `28.3 MB` cartridges (`h=1024`, `7.08M` params) are packed into a single multi-slot GPU bank (`Memory / Rust v2 / Three.js r160 v2 / Z3 SMT / Electronics / RF / Human-Writing`).
- On-GPU **Pass-0 skill probes** (`55 KB` total) route each turn—including multi-turn follow-ups and topic switches—directly from internal activations, so homonyms like *"Explain how rust forms on iron"* stay completely silent while genuine Rust tasks activate `Slot 1` (`~43 ms` KV-cached replay open) and preserve full tool-calling JSON integrity.

---

## What Worked — And Where We Hit Real Architectural Boundaries

We tested this architecture across both **behavioral/coding capabilities** and **novel factual knowledge** using strict executable oracles (`cargo clippy -- -D warnings && cargo test`, `z3-solver`, headless WebGL renders, and contamination-free synthetic benchmarks). The results drew a sharp, actionable line:

![Where On-GPU Capability Cartridges Excel vs. Where RAG Still Wins](assets/fok_capabilities_boundary.png)

### Where Capability Cartridges Shine
- **Rust Systems Coding (`Slot 1`, `28.3 MB`, 82 verified K3.1 Pro traces):** On 25 disjoint held-out systems problems, `clippy_clean@1` (`-D warnings`) jumped from **`64% → 92%` (`+28 pp`)**, surpassing the frontier teacher Kimi K3.1 Pro (`88%`), while `test_pass@1` rose from **`76% → 96%`** (tying K3.1 Pro).
- **Z3 Formal Verification (`Slot 3`, `28.3 MB`, 38 verified K3.1 Pro traces):** On a genuinely weak domain for small models, held-out `verify_pass@1` jumped from **`60% → 80%` (`+20 pp`)**, closing `62.5%` of the gap to K3.1 Pro (`92%`) with only `11.8K` training tokens.
- **Three.js r160 v2 (`Slot 2`, `28.3 MB`, 31/60 K3.1 Pro scenes):** Procedural 3D, GLSL shaders, bloom/postprocessing, and single-file interactive HTML scenes (`1.0000` Pass-0 AUC, `0/186` FP).
- **Personal & Agentic Memory (`Slot 0`):** `11/12` grounded recalls with `0` negative hijacks (vs. `2` hijacks for always-on RAG), `5/5` TP / `0/11` FP autonomous coding-agent write gating, and `100%` silent bit-identity on general turns.

### Where They Don't (Our Most Important Negative Result)
Could a `28.3 MB` Post-Coda cartridge replace RAG for **brand-new, private factual documentation**? To test this honestly with zero pretraining contamination, we invented a synthetic distributed SDK (`KestrelMesh v3.4`, 24 docs, 30 held-out questions):
- **Post-Coda Cartridge Alone:** Memorized the corpus offline (`99.98%` token Top-1), yet scored **`1/30 (3.3%)`** live.
- **Top-2 BM25 RAG (KV Cache):** Scored **`21/30 (70.0%)`** live.
- **Pass-0 FOK Corpus Router:** Hit **`1.0000` held-out AUC (`30/30` recall, `0` false positives)**.

**Why?** A Post-Coda adapter sits right before `lm_head` *after* all attention layers have already run. It can dramatically sharpen **skills, syntax, API idioms, and coding discipline** that align with concepts the backbone already represents—but it cannot conjure unseen private entity mappings out of thin air. Conversely, **Pass-0 FOK** excels at detecting *when* a query belongs to a private corpus, making **Pass-0 FOK + KV-Cache RAG** the right architecture for unseen or mutable facts.

### 4. Cross-Platform Backends, Automatic Post-Exploration Learning & Live Observatory (`v0.4.0`)
The exact same `19.95 MB` / `113 MB` `.gguf` FOK sidecars transfer **zero-shot** across both **AMD ROCm (`Loom 0.3.0`)** and **Apple Silicon (`MLX` single-process, `17.4 GB` Metal RAM, zero-replay in-pass skill dispatch)** with `7/7` parity. In agentic coding workflows (`dsh`), automatic Loom GDN+KV checkpoint rewind preserves `99%+` prefix cache hits across `100K+`-token sessions, `--auto-learn` distills durable repo knowledge automatically when a multi-step tool exploration finishes, and `--dashboard` adds an optional zero-dependency live observatory console.

### 5. 16-Slot Layered Cartridges, Calibrated Reference Gates & 32-Ch Probe Bus (`v0.5.0–v0.6.0`)
- **Hot-Swappable `.fokpkg` v2 Bundles & `CalibratedRefGate`:** Skill, style, hybrid, and reference-only cartridges pack into SHA-256 verified `.fokpkg` v2 bundles with auto-trained pure-NumPy `ref_gate.npz` TF-IDF+L2 gates (`0/19` FP on `cartridge-forge` and `electronics-audits`) and live hot-swapping (`~3.2 s` on Loom, `< 15 ms` on MLX).
- **16-Slot Bank & 3-Layer Parallel Composition:** Expands the GPU bank to 16 slots (`Slot 0` Memory, `Slots 1–12` Domain Skills, `Slots 13–15` Style/Persona) and lets up to **3 orthogonal cartridges** (`Domain + Style + Memory`) run in parallel before `lm_head` with a `0.50 × ||h||` norm guard (`|cos| <= 0.064` between `humanwrite-v2` and coding/engineering skills).
- **32-Channel Generalized Metacognitive Probe Bus:** Extends Pass-0 probes beyond memory/skill routing to non-memory metacognitive triggers — including `ch=15: phase_synthesize` (`tool_return`, `0.96875` CV AUC, auto-engaging prose style when tool exploration finishes) and `ch=16: needs_verify` (`end_thinking` / `</thought>`, `1.00000` CV AUC, `4/4` live unseen traces, signaling uncertainty before visible output streams) — alongside optional explicit per-session control via `/fok/session/cartridges` and a zero-dependency stdio MCP server (`looped_fok.mcp_cartridges`).

---

## Try It Yourself

Everything needed to run the memory proxy, build a 4-slot Stage H bank, train a multi-turn Pass-0 skill router, or distill your own `28.3 MB` capability cartridge is open-source in this repository:

- **Main README & Quickstart:** [`README.md`](../README.md)
- **Server Deployment & Prebuilt Sidecars (including the `92%` Rust v2 cartridge on Hugging Face):** [`server/README.md`](../server/README.md)
- **Capability Cartridge Distillation Cookbook:** [`docs/capability_cartridges.md`](capability_cartridges.md)
- **Deep-Dive Protocol & Architecture:** [`docs/architecture.md`](architecture.md)
