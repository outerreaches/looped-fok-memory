# Looped FOK Memory

**Unified Single-Pass On-GPU Read+Write Feeling-of-Knowing (FOK) Memory & Capability Cartridges for Looped Transformers**

> Cross-platform memory sidecar (`SQLite WAL + FTS5`), pluggable policy layer, OpenAI-compatible proxy (`looped-fok`), optional live observatory dashboard, and pluggable inference backends (**Loom 0.3.0 ROCm** and **Native Apple Silicon MLX**) for **Inkling 2 Mini** (`inkling2_loop`) running zero-text-token on-GPU Read+Write FOK gating and Post-Coda SwiGLU capability cartridges.
>
> **New here?** Start with the high-level narrative writeup: **[Teaching Small Local Models to Know What They Know (`docs/overview.md`)](docs/overview.md)**.

![Unified Single-Pass On-GPU Read+Write Looped FOK Architecture](docs/assets/architecture_overview.png)

---

## Scope & Architecture

> [!IMPORTANT]
> **Two Production Backends, One Exact Sidecar ABI:**
> - **Linux / AMD ROCm (`--backend loom`):** Connects to a separately deployed **Loom 0.3.0** server (`loom-serve`) hosting `Inkling-2-Mini-UD-Q4_K_XL.gguf` + the `19.95 MB` FOK sidecars, `113 MB` 4-slot bank, or **`453.6 MB` 16-slot layered bank + 32-channel Probe Bus**.
> - **Apple Silicon macOS (`--backend mlx`):** Runs **single-process** directly in MLX (`mlx-community/Inkling-2-Mini-4bit`, `17.43 GB` active Metal memory on M4 Pro 48 GB) loading the **exact same `.gguf` sidecars with zero weight conversion**, **zero-replay in-pass skill activation**, and **3-layer parallel additive composition**.
>
> See [`server/README.md`](server/README.md) for pinned versions, SHA-256 checksums, and setup commands for both platforms.

**How Looped FOK works:**
1. **Orthogonal Pass-0 Metacognition:** Inside Inkling 2 Mini's Pass-0 bank `[l_out-11; l_out-17]`, linear probes for *"I need to look up a memory"* (`Read-FOK`, `probe_w[0]`) and *"The user stated a durable fact worth remembering"* (`Write-FOK`, `probe_w[1]`) are nearly orthogonal (**`cos = -0.0124`**).
2. **Prefill-Only Cross-Pass Steering (`+0.35 · v_oracle`):** When Pass-0 Read-FOK fires, `span_last`-only (`scope=6`, KV prefix-cache invariant) steering reverses Coda collapse so an on-GPU 64-unit SiLU System-2 Coda Reader can verify whether retrieval is genuinely needed (**`91.7%` forced-FP rejection**).
3. **11-Token Native Quadrant Protocol (`200011..200021`):** One single prefill pass on one model signals all four `(Read, Write)` quadrants with **zero extra Write-FOK model pass** (`0` text scent tokens):
   - `(0, 0)` **Untouched** → no replay, **`100%` silent bit-exact** to base Inkling 2 Mini.
   - `(1, 0)` **`200011..200015`** → Category-routed memory dereference (`0` write extractor calls).
   - `(0, 1)` **`200016`** → Memory-active replay + background `add` commit (works even when the store is empty via Write-Only `gate_mode = 7`).
   - `(1, 1)` **`200017..200021`** → Category-routed dereference + background `update`/`delete` commit in one signal token.
4. **FOK-Gated Post-Coda SwiGLU Adapter (`14.15 MB` GGUF, `magic = 0x7`):** Applied on-GPU to `result_norm` right before `lm_head` **only on Memory-Active replays** (`Val CE: 2.9453 → 0.8313`, `Teacher Top-1: 81.34% → 91.60%`, `Val KL = 0.3523`, `||Δh||/||h|| = 4.33%`). On deep-context or tool-calling `(0, 1)` turns, the proxy injects the persistent-memory note at `scale=0.0` so the model stays aware of automatic background saving with zero Slot-0 CoT drift.
5. **Production Proxy, GDN+KV Prefix Preservation & Automatic Post-Exploration Learning (`v0.4.0`):**
   - **SQLite WAL + FTS5 BM25 (`SQLiteMemoryStore`):** `0.8–1.0 ms` bounded top-k retrieval across `10,000` active memories, ACID batch commits, version lineage (`GET /fok/memories/{id}/history`), portable JSONL export/import, and a pending-write ordering barrier.
   - **Loom Named Checkpoint Rewind:** Automatically pins Inkling 2 Mini's hybrid GDN recurrent + KV state before each multi-turn probe (`POST /v1/checkpoints/{name}`, `0.3 ms`) and rewinds via `X-Loom-Checkpoint` on replay — preserving **`99%+` KV+GDN cache hits** even across `100K+`-token coding sessions (with automatic `409` retry and `400` history-mismatch fallback).
   - **Automatic Post-Exploration Memory (`--auto-learn`, enabled by default):** When an agentic tool-calling loop finishes (`>= 2` tool results, `>= 240`-char summary, no further `tool_calls`), distills up to 4 durable cross-session facts asynchronously (`source: "auto_explore"`, `allow_delete=False`, strictly deduplicated against active memories). Opt out anytime with `--no-auto-learn`.
   - **Multimodal & Chunked HTTP/1.1 Support:** Preserves OpenAI `image_url` content parts verbatim and handles both `Content-Length` and `Transfer-Encoding: chunked` requests.
6. **Hot-Swappable `.fokpkg` v2 Capability Cartridges & Calibrated Reference Gates (`v0.5.0–v0.6.0`, `--enable-skills` + `--cartridge-dir`):** Extends the Post-Coda SwiGLU bank to **16 hot-swappable on-GPU capability slots** (`Slot 0 = Memory`, `Slots 1–12 = Domain Skills`, `Slots 13–15 = Style / Persona`, `h=1024`, `28.3 MB` each) plus `< 2 ms` Reference-Only / Hybrid `SQLite+FTS5` cartridges with auto-trained pure-NumPy **`CalibratedRefGate` (`ref_gate.npz`)** TF-IDF + L2 logistic gates and KV-cache-safe `[FOK_MEMORY]` `fok_prefill` injection, all packaged as SHA-256 verified `.fokpkg` v2 bundles.
   - **3-Layer Parallel Additive Composition (`pack_ctrl` v2):** Up to **3 orthogonal cartridges** (`Domain + Style + Memory`) execute simultaneously in parallel before `lm_head` with a `0.50 × ||h||` safety norm guard (`< 2 ms/tok` overhead, `0` KV cache drop).
   - **Live GPU Hot-Swap & Startup Bank Audit:** Transactional `unregister → patch → register` with automatic rollback on Loom 0.3.0 (`~3.2 s`, zero proxy restart) and `< 15 ms` in-memory on MLX; startup cosine-matches on-disk `fok.ad_wg[1..N]` against the `.fokpkg` shelf and restores `cartridge_state.json`.
   - **Read-FOK + Layered Skill Composition & Agent-Agnostic Normalization:** Pinned, layered (`X-FOK-Skill: rust+humanwrite-v2`), or session-scoped (`X-FOK-Session`) adapters compose cleanly with Read-FOK `[FOK_MEMORY]` payloads across coding harnesses (`X-FOK-Scope: auto` workspace derivation + trailing harness-wrapper normalization).
7. **32-Channel Generalized Metacognitive Probe Bus & Optional External Control (`v0.6.0`):** Generalizes Pass-0 FOK linear probes into a **32-channel on-GPU metacognitive bus** (`gate_mode=5/6/7`, `32 × 4608` F32, `~590 KB`, `< 0.05 ms`) firing at turn start (`pass0`), tool-loop return (`tool_return`), or thinking boundary (`end_thinking` / `</thought>`):
   - **`ch=15: phase_synthesize` (`tool_return`, `0.96875` CV AUC, `0/24` FP):** Detects when an agent finishes exploring and shifts to prose synthesis, automatically engaging a style cartridge (`humanwrite-v2`).
   - **`ch=16: needs_verify` (`end_thinking`, `1.00000` CV AUC, `24/24` TP, `0/24` FP):** Fires at `</thought>` when internal reasoning is uncertain on a checkable fact or calculation, triggering an optional external verifier sidecar before visible tokens stream.
   - **Optional Explicit Control (`/fok/session/cartridges`, `/fok/bus`, & MCP):** Subconscious autopilot stays primary, while agents or users can optionally inspect/layer/pin/release cartridges per session via REST or the zero-dependency stdio MCP server (`python3 -m looped_fok.mcp_cartridges`). See [`docs/capability_cartridges.md`](docs/capability_cartridges.md), [`docs/architecture.md`](docs/architecture.md), and [`server/README.md`](server/README.md).

---

## Live Observatory Dashboard (`--dashboard`)

Pass `--dashboard` to `looped-fok serve` (strictly opt-in; returns `404` when disabled) to launch a zero-dependency, airgap-safe live console at `/dashboard` (`--dashboard-redact` masks query previews and host filesystem paths):

![Looped FOK Live Observatory Dashboard](docs/assets/dashboard_preview.png)

- **3D Serpentine Inference Flow:** Live schematic of Inkling 2 Mini's 24 physical layers unrolled into 48 visits (`Pass 0 [h11; h17] → Pass 1 → Pass 2 → Coda MLP64 → Slots 0..3 → lm_head`), driven by real turn signals.
- **Interactive Cartridge Bay & Quadrant Harmonics:** Real-time per-slot hit counters, `(0,0)/(1,0)/(0,1)/(1,1)` distribution, probe latency, `[extractor]` / `[auto_explore]` write commit log, and (once unlocked via `OPS UNLOCKED`) live `.fokpkg` v2 shelf hot-swapping, reference mounting, skill arming/pinning, and per-slot scale sliders.
- **Memory Bank & Version Lineage:** Filter by scope, category, or search text, inspect full version history per memory, and optionally unlock write controls (`OPS LOCKED` read-only by default for both memory CRUD and cartridge mutations).

---

## Verified Benchmark Results

![Looped FOK Memory Verified Benchmarks](docs/assets/benchmarks_infographic.png)

### 1. General Personal Memory (`persona_test`, 12 Pos + 12 Hard Neg, 4-memory fixture)

| Arm (`0` text scent tokens) | Pos Deref & Grounded | Avg Memories Injected (gating) | Neg Hijacks | Silent Bit-Exact vs Base | Wall Time |
|---|---:|---:|---:|---:|---:|
| `base` (no memory) | `0/12` (`7/12` generic regex) | `0.00 / 4` | `0` | `12/12` | `135.2 s` |
| `always_on_rag` (all 4 dumped) | `12/12` | `4.00 / 4` | **`2`** | `1/12` (`8.3%`) | `139.0 s` |
| **`general_fok_mlp` (Looped FOK)** | **`11/12` deref & grounded** *(1 non-deref passed generic coffee regex)* | **`1.00 / 4`** | **`0`** | **`12/12` (`100%`)** | **`124.9 s`** |
| **`general_fok_fp_stress` (forced ON)** | n/a | — | **`0`** (`11/12 = 91.7%` rejected) | — | `57.7 s` |

### 2. Autonomous Coding Agent (`sentinel-telemetry`, 18-Turn Empty-Store Session, Single Model)

| Metric (`models_loaded = 1`, starts from `0` memories) | Result |
|---|---:|
| **Extra Write-FOK Model Pass** | **None (`0` extra tap model)** *(signal, replay, extraction, and disk persistence costs still apply on write turns)* |
| **Write-FOK Gate** (`add`/`update`/`delete` vs Q&A & transient variable renames) | **`5/5` TP, `0/11` FP** |
| **Read-FOK Gate** (On-GPU System-2 MLP64) | **`6/6` TP, `0/10` FP** |
| **Grounded Coding & Agentic Recalls** (`Podman`, `-tags=unit`/`9091`, Conventional Commit, `ClickHouse Local`/`9099`) | **`4/4` (`100%`)** |
| **Autonomous Memory Lifecycle** (`0 → 4 → 3` active memories, zero stale ghosting) | **`100%` exact** |
| **Silent Bit-Identity** (7 ephemeral/negative turns vs `base`) | **`7/7` (`100%`)** |
| **Multi-Repo Isolation** (`ScopePolicyFilter`: `other-repo` vs `sentinel-telemetry`) | **`2/2` (`100%`)** |

### 3. Production Scale, Long-Context KV+GDN Preservation & Cross-Session `dsh` Reasoning

- **10,000-Memory Scale Benchmark (`tests/test_sqlite_scale.py`):** `10,003` active memories across 10 repos — **`~0.8 ms`** bounded `read_top8` (`n_surfaced <= 8`) and **`~0.7 ms`** bounded `write_top12` via stdlib SQLite WAL + FTS5 BM25.
- **Loom Named Checkpoint Rewind (14K-token live benchmark, `v0.4.0`):** Preserved **`14,119 / 14,138` (`99.87%`)** cached tokens on Write-FOK `(0, 1)` replays and **`14,112 / 14,258` (`98.98%`)** on Read-FOK `(1, 0)` replays (`~180 ms` probe + `~180 ms` rewind) vs. rewinding to `8,192` tokens without checkpointing; confirmed live on `68K+`-char `dsh-web` sessions (`261 ms` probe + `217 ms` rewind).
- **6-Session Cross-Process `dsh headless` Reasoning (`meridian-ingest`):** Across 6 independent `dsh` invocations (zero shared harness history), learned runtime/security/schedule constraints (`S1`), stayed silent on ephemeral Q&A (`S2`), caught all 3 hidden violations in a teammate's PR (`S3`), synthesized 4 constraints (`S4`), atomically updated RAM (`256 MiB → 1 GiB`) and tombstoned the freeze (`S5`), and re-reasoned with zero stale ghosting (`S6`).

### 4. Stage H — FOK-Gated Capability Cartridges (`h=1024`, `28.3 MB` / slot & `.fokpkg` v2)

| Domain | Kind | Training / Reference Data | Held-Out Result (Oracle-Graded) | Pass-0 Router (Hard-Neg CV AUC) |
| :--- | :---: | :--- | :--- | :---: |
| **Rust Systems v2** | `skill` | 82 `PASS_ALL` Kimi K3.1 Pro (`37.3K` tok) | `n=25`: **`clippy_clean@1`: `64% → 92%` (`+28 pp`, beats K3.1 Pro `88%`)**; `test_pass@1`: **`76% → 96%`** | `0.9975` (`0` FP on iron `"rust"` & C++/Go) |
| **Three.js r160 v2 (Alpha)** | `skill` | 31/60 Kimi K3.1 Pro scenes (`294.5K` tok) | Val CE `1.47 → 0.93` (`Top1 88.5%`, `ValKL 0.20`); held-out casual campfire rendered cleanly (`409` lines, `0` JS errors) | `1.0000` (`305/306` cal TP, `0/186` FP) |
| **Z3 SMT** | `skill` | 38 `PASS_ALL` Kimi K3.1 Pro (`11.8K` tok) | `n=25`: **`verify_pass@1`: `60% → 80%` (`+20 pp`, 62.5% gap closed)** | `0.99997` (`0/405` FP) |
| **Analog SPICE (`ngspice-42`)** | `hybrid` | 20 SPICE cards + `h=1024` adapter | Held-out analog/power `ngspice-42` simulation & convergence oracle | `1.0000` + `CalibratedRefGate` |
| **RF & Microwave (`ngspice-42`)** | `hybrid` | 22 RF cards + 45 `PASS_ALL` traces | `n=20` live S-param oracle: **`C1 10% → C2 45% → C4b (sc=0.8) 60%` (`+50 pp` vs Base, `+15 pp` vs Ref, super-additive)** | `1.0000` (`0/10` FP) + `CalibratedRefGate` |
| **Small-Model Forge (WSP + LoRA)** | `hybrid` | 28 cards + 16 verified traces + `v0.7` `tok_gate.npz` | `n=12` (`high/16K`): **`BASE 16.7% → REF 66.7% → HYBRID 83.3%` (`+66.7 pp` vs Base, `4.27×` faster)** | `1.0000` (`72/72` TP, `0/72` FP) + `tok_gate` (`0.9957` AUC) |
| **Human-Writing / Anti-Slop v2** | `style` | 619 human posts + unlikelihood margin loss | `n=25` (`high/16K`): **`PASS_ALL` `7×` (`4% → 28%`), `voice_clean` `10×` (`4% → 40%`), `-63%` faster** | `1.0000` (Slot 13 Style partition) |
| **Cartridge Forge (Meta)** | `reference_only` | 20 operational recipe cards (`v1.2.0`) | `n=16` (`high/16K` live exec oracle): **`68.8% → 81.2%` (`+12.5 pp`, `-30.6%` wall, `49 KB` `.fokpkg`)** | `CalibratedRefGate` (`9/9` TP, `0/19` FP) |
| **Electronics Audits** | `reference_only` | 36 component datasheet cards (`v1.1.0`) | Datasheet-grounded PCB/circuit audits: **`44% → 88%` REF_ONLY** | `CalibratedRefGate` (`5/5` TP, `0/19` FP) |
| **Compiled RAG Boundary (`KestrelMesh`)** | *(ablation)* | 87 synthetic SDK QA pairs (`4.8K` tok) | **Clean negative:** Post-Coda `1/30 (3.3%)` vs. Top-2 BM25 RAG `21/30 (70.0%)` — confirms Post-Coda is for **skills**, while `[FOK_MEMORY]` is for **facts** | `1.0000` |

### 5. Generalized Metacognitive Probe Bus (`v0.6.0`, 32 Channels, Beelink AMDGPU Verified)

| Channel | Name | Sentinel | Trigger | 5-Fold CV AUC | Calibrated TP / FP | Orthogonality vs Existing Probes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ch=15`** | `phase_synthesize` | `<\|unused_200041\|>` | `tool_return` | **`0.96875`** | `16/24` TP, `0/24` FP | `\|cos\| <= 0.042` vs Read/Write/`humanwrite-v2` |
| **`ch=16`** | `needs_verify` | `<\|unused_200042\|>` | `end_thinking` (`</thought>`) | **`1.00000`** | `24/24` TP, `0/24` FP | `\|cos\| <= 0.026` vs Read/Write/`humanwrite-v2` (`4/4` unseen live) |

### 6. Cross-Platform Backend Parity (`v0.4.0–v0.6.0`: AMD ROCm Loom vs. Apple Silicon MLX)

| Backend & Hardware | Base Model Quant | Sidecars Used | `looped-fok parity --enable-skills` | Skill Dispatch Path | Prefix Reuse |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Loom 0.3.0** (`AMD Radeon 8060S / gfx1151`) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | `fok_bank_coding.gguf` + 4-slot bank | **`7/7 PASS`** | Sentinel token + checkpoint rewind (`~180 ms`) | `99%+` via `X-Loom-Checkpoint` |
| **Native MLX** (`MacBook M4 Pro 48 GB`, `17.43 GB` Metal) | `mlx-community/Inkling-2-Mini-4bit` | **Exact same `.gguf` sidecars (0 conversion)** | **`7/7 PASS`** (`8/8` zero-shot probe transfer) | **In-pass `0 ms` replay** (`Slot 1..3` activated before `lm_head`) | `0.09 ms` O(1) KV+Conv snapshot (`24,375×` vs cold prefill) |

### Known Limitations & Scaling Scope
- **Storage scaling:** Use `SQLiteMemoryStore` (`--store memories.db`, default) for production scale (`<1 ms` bounded top-k retrieval at `10,000` active memories; auto-migrates legacy `memories.json`).
- **Loom GDN checkpoint capacity:** For `99%+` KV+GDN cache reuse across FOK replays on long sessions with `--backend loom`, configure `"checkpoint_capacity": 4` and `"prefix_cache_capacity": 6` in your Loom deployment JSON (see [`server/README.md`](server/README.md)). If `checkpoint_capacity` is `0`, `LoomBackend` auto-disables checkpointing gracefully.
- **Direct client vs proxy extraction:** `looped-fok serve` (`looped_fok.proxy`) runs background Write-FOK and post-exploration auto-learn with a pending-write ordering barrier; direct `UnifiedFOKClient.chat_turn()` runs Write-FOK extraction synchronously.
- **Harness coverage:** End-to-end live integration has been verified with **`dsh`** (both `dsh headless` and `dsh web`) and OpenAI tool-calling JSON streams on both Loom and MLX; other OpenAI-compatible harnesses follow the same standard API.

---

## Security & Trust Model

> [!WARNING]
> **Trusted Localhost Default (Optional Bearer Auth):** `looped-fok serve` defaults to **single-user, trusted-local-caller** mode bound to `127.0.0.1`. Callers supply `X-FOK-Scope` / `X-FOK-Tenant` headers to isolate workspaces; `ScopePolicyFilter` is **fail-closed** when `context` is absent (returning `[]`). When exposing the proxy or `--dashboard` on a LAN, set `--api-key` (or `LOOPED_FOK_API_KEY`) and `--cors-origin` (or place an authenticated TLS reverse proxy in front). The dashboard defaults to read-only (`OPS LOCKED`) until explicitly unlocked in the UI.

---

## Quickstart

```bash
pip install -e ".[cartridges,dev]"
python3 -m unittest discover -s tests -v   # 45/45 unit & integration tests
```

### Option A — Linux / AMD ROCm (`--backend loom`)

```bash
looped-fok serve \
  --backend loom \
  --host 127.0.0.1 --port 8190 \
  --upstream http://127.0.0.1:8189 \
  --model inkling-stage-e \
  --public-model inkling-fok-memory \
  --store ~/.local/share/looped-fok/memories.db \
  --cartridge-dir ~/.local/share/looped-fok/cartridges \
  --loom-deploy-json /path/to/deploy_multislot_prod.json \
  --top-k 8 --write-top-k 12 \
  --default-temperature 1.0 --default-top-p 1.0 \
  --enable-skills \
  --dashboard          # optional: live observatory UI at http://127.0.0.1:8190/dashboard
  # --no-auto-learn    # optional: disable automatic post-exploration memory distillation
```

### Option B — Apple Silicon macOS (`--backend mlx`, Single-Process)

```bash
looped-fok serve \
  --backend mlx \
  --host 127.0.0.1 --port 8190 \
  --model mlx-community/Inkling-2-Mini-4bit \
  --fok-bank ./fok-sidecars/fok_bank_coding.gguf \
  --fok-adapter ./fok-sidecars/fok_coda_adapter.gguf \
  --cartridge-dir ~/.local/share/looped-fok/cartridges \
  --public-model inkling-fok-memory \
  --default-temperature 1.0 --default-top-p 1.0 \
  --enable-skills \
  --dashboard
```

*(Pass `--bank-manifest deploy/bank_4slot.example.json --verify-artifacts` for declarative slot definitions and fail-closed SHA-256 checks, and `--dashboard-redact` to hide query previews and host filesystem paths in the observatory UI.)*

### CLI Diagnostics, Cartridge Hot-Swapping & Memory Management

```bash
looped-fok doctor --url http://127.0.0.1:8190
looped-fok parity --url http://127.0.0.1:8190 --enable-skills
looped-fok cartridges list
looped-fok cartridges mount cartridge-forge                       # <2 ms reference hot-mount
looped-fok cartridges mount rf-microwave --slot 2 --scale 0.8     # ~3 s Loom / <15 ms MLX GPU hot-swap
looped-fok cartridges config --enable-skills true --pin auto
looped-fok mem list --store ~/.local/share/looped-fok/memories.db
looped-fok mem search "podman" --store ~/.local/share/looped-fok/memories.db
looped-fok mem history m_01 --store ~/.local/share/looped-fok/memories.db
looped-fok mem export ./backup.jsonl --store ~/.local/share/looped-fok/memories.db
looped-fok bank verify deploy/bank_4slot.example.json
```

Use `X-Fok-Skill: rust|threejs-v2|z3|rust+humanwrite-v2|off` (up to 3 simultaneous layers) and `X-FOK-Session: <id>` on any request to override, layer, or pin cartridges per session. Toggle Probe Bus channels live via `POST /fok/bus` (e.g. `{"channel": 15, "enabled": true}`), manage session pins via `/fok/session/cartridges`, or expose optional explicit control to any MCP-compatible agent via `python3 -m looped_fok.mcp_cartridges`. Service templates for Linux (`systemd`), macOS (`launchd`), and Windows (`PowerShell`) live in [`deploy/`](deploy/). See [`examples/quickstart_coding_agent.py`](examples/quickstart_coding_agent.py), [`examples/custom_policy_filter.py`](examples/custom_policy_filter.py), [`docs/architecture.md`](docs/architecture.md), [`docs/capability_cartridges.md`](docs/capability_cartridges.md), and [`server/README.md`](server/README.md) for full details.

### Zero-Training `L5` Sensory Audio Input Bus (`input_audio` & `.fokpkg` v2 `sensory_audio`)

Drop a `sensory_audio` `.fokpkg` v2 cartridge (containing a closed-form FP16 Ridge projection matrix into Inkling 2 Mini's **Layer 5** Prelude→3×Core boundary) into `~/.local/share/looped-fok/cartridges/`. It auto-mounts on startup with zero LLM training and zero startup RAM cost (the frozen audio encoder loads lazily on CPU only when an audio turn arrives), and lets standard OpenAI `input_audio` requests work directly against `/v1/chat/completions` (supporting 1-clip identification, 2-clip dual-span temporal comparison, and optional `X-FOK-Audio-Head: ast|wavlm` selection):

```python
import base64, requests

wav_b64 = base64.b64encode(open("clip.wav", "rb").read()).decode()
resp = requests.post("http://127.0.0.1:8190/v1/chat/completions", json={
    "model": "inkling-fok-memory",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
            {"type": "text", "text": "What sound is this?"},
        ],
    }],
})
print(resp.json()["choices"][0]["message"]["content"])
```

---

## Attributions

See [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md) for full research lineage and credits, including **Jackie (`@latakian_`)** (zero-training `L5` audio Ridge map on Inkling 2 Mini), **Hazy Research** (*Plato's Key*), and **Dimitris Papailiopoulos** (*Weight-Space Micromachines*).

---

## License

MIT — see [`LICENSE`](LICENSE).
