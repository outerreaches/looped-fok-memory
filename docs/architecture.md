# Architecture Deep Dive

This document specifies the on-GPU mechanics, GGUF bank ABI, 32-bit control word layout, and 11-token native signaling protocol behind **Looped FOK Memory**.

---

## 1. Looped Transformer Geometry (`inkling2_loop`)

Inkling 2 Mini unrolls 24 physical layers into 48 execution slots:
- **Prelude:** layers `0..5`
- **Pass 0:** layers `6..17` → bank `[l_out-11; l_out-17]` (`4608`-dim concatenation)
- **Pass 1:** layers `24..35` → bank `[l_out-29; l_out-35]`
- **Pass 2:** layers `36..47` → bank `[l_out-41; l_out-47]`
- **Coda:** layers `18..23` → `result_norm` (`2304`-dim)

### Key Empirical Findings
1. **Orthogonal Read & Write Directions:** Linear probes trained on `[l_out-11; l_out-17]` for Read-FOK (`y_read`) and Write-FOK (`y_write`) have cosine similarity **`cos(w_read_p0, w_write_p0) = -0.0124`**, enabling simultaneous conflict-free gating from a single Pass-0 read.
2. **Universal Memory-Priming Axis:** The Pass-0 oracle priming vector `v_oracle = mean(B0_oracle[pos] - B0_neutral[pos])` (norm-matched per half) transfers strongly across domains:
   - `cos(v_coding_oracle, v_general_oracle) = +0.7863`
   - `cos(v_general_oracle, v_tribe_a_oracle) = +0.5784`
3. **System-2 Verification in Coda:** Injecting prefill-only `+0.35 · v_oracle` at Pass `0→1` and Pass `1→2` reverses Coda collapse so a 64-unit SiLU MLP over `[l_out-41; l_out-47; result_norm]` (`6912` dims) rejects `86.7%–91.7%` of adversarial forced-positive false triggers.

---

## 2. 9-Tensor FOK Bank GGUF v3 ABI (`5.8 MB`, F32)

| Tensor Name | Shape | Role |
|---|---:|---|
| `fok.probe_w` | `[8, 4608]` | Row `0`: Pass-0 Read-FOK; Row `1`: Pass-0 Write-FOK; Rows `2..6`: 5-way category classifier |
| `fok.probe_b` | `[8]` | Biases for `fok.probe_w` |
| `fok.vecs` | `[16, 4608]` | Slot `1`: norm-matched `v_oracle` steering vector |
| `fok.r_w1` | `[192, 6912]` | System-2 Coda MLP layer-1 weights (3 slots × 64 hidden units, StandardScaler folded in) |
| `fok.r_b1` | `[192]` | System-2 Coda MLP layer-1 biases |
| `fok.r_w2` | `[192]` | System-2 Coda MLP layer-2 weights |
| `fok.r_b2` | `[3]` | System-2 Coda MLP layer-2 biases |
| `fok.r_lw` | `[3, 6912]` | Optional linear Coda reader weights (3 slots) |
| `fok.r_lb` | `[3]` | Optional linear Coda reader biases |

---

## 3. 32-Bit `fok_ctrl` Control Word (`magic = 0x6`)

```
Bits 31..28 : magic = 0x6 (Unified Stage D.2 / Stage H protocol)
Bits 27..24 : scope = 6   (span_last-only Pass 0->1 + Pass 1->2 steering; KV prefix-cache invariant)
Bits 23..20 : gate_mode   (0 = force Read ON; 1 = Read+Write; 7 = Write-Only; 9 = Read+Write+Skill; 15 = Write+Skill)
Bits 19..16 : vec_id = 1  (v_oracle slot)
Bits 15..14 : reader_slot (0..2)
Bit  13     : is_lin      (0 = 64-unit SiLU MLP; 1 = linear reader)
Bits 12..0  : alpha_q     (unsigned 13-bit fixed-point: alpha = alpha_q / 256.0)
```

---

## 4. Per-Span GPU Gate Word (`%fok_gate[span, 1]`) & 11-Token Alphabet

`@g_fok_bank_probe` latches all Pass-0 decisions into `%fok_gate[span, 1]`:
- Bits `0..3`: `vec_id`
- Bits `8..10`: `cat_id ∈ {0..4}` (`fact_constraint`, `project_state`, `revision_update`, `schedule_event`, `user_preference`)
- Bit `11` (`0x800`): `write_fired` (`probe_w[1] · B0 + probe_b[1] >= 0`, evaluated during prefill `span_len > 1`)
- Bit `30` (`0x40000000`): `read_fired` (Pass-0 Read-FOK, forced `0` when `gate_mode == 7`)

At the end of prefill, `@g_fok_coda_reader` combines `did_read` (System-2 Coda reader) and `did_write` (bit 11):

| Quadrant `(Read, Write)` | Emitted Token ID | Host Action |
|---|---|---|
| `(0, 0)` | *(untouched)* | Stream base reply directly (`0.0 ms` extra overhead, `100%` silent bit-exact) |
| `(1, 0)` | `200011 + cat_id` | Query `GeneralMemoryStore` with category + safety coupling; stream grounded reply |
| `(0, 1)` | `200016` | Stream normal reply (`fok_ctrl=None`) + run async post-turn `add` extractor |
| `(1, 1)` | `200017 + cat_id` | Query `GeneralMemoryStore` + stream grounded reply + run async `update`/`delete` extractor |

---

## 5. Stage E.2 FOK-Gated Post-Coda SwiGLU Residual Adapter (`14.15 MB`, `magic = 0x7`)

To make memory reads, writes, updates, and deletions feel completely natural without modifying any base weights of Inkling 2 Mini, Stage E.2 mounts a `hidden = 512` SwiGLU residual adapter (`3.54M` params, 3 F32 tensors: `fok.ad_wg [512, 2304]`, `fok.ad_wu [512, 2304]`, `fok.ad_wd [2304, 512]`, zero-initialized `W_down`) directly on-GPU via `@g_fok_coda_adapter`:

- **Placement:** Runs on `result_norm` (`%h`, `[tokens, 2304]`) right before `lm_head` (`output.weight`) in both `@llm_advance` (gated on `tok == span_last` for `~0.1 ms` prefill overhead even at 65K context) and `@llm_verify` (DSpark speculative decode).
- **Strict Runtime Gating (`magic = 0x7`):**
  - `magic != 0x7` (`(0, 0)` turns & `0x6` probe passes): returns immediately with zero writes → **`100.0%` silent bit-identity preserved**.
  - `magic == 0x7` (Memory-Active replays): applies `h[tok] += scale * W_down(SiLU(W_gate(h[tok])) * W_up(h[tok]))` in workgroup LDS (`2 KiB`).
- **KL-Regularized Length-Stratified Training:** Trained on `66,139` exact `Q4_K_XL` `result_norm` tokens (`480` dialogues, lengths up to `1,157` tokens `> 1,024` SWA window, with `dsh`-style multi-turn history and general fluency anchors) using `L = CE + 0.20·KL(p_base || p_ad) + 0.02·mean(||Δh||)` → `Val CE 2.9453 → 0.8313`, `Top-1 81.34% → 91.60%`, `Val KL = 0.3523`, `||Δh||/||h|| = 4.33%`.

---

## 6. Pluggable Backends, OpenAI Proxy & Automatic Post-Exploration Learning (`v0.4.0`)

`looped_fok/proxy.py` (`looped-fok serve`) exposes a standard OpenAI Chat Completions HTTP+SSE endpoint (`:8190/v1`) decoupled from any single inference engine via the `FOKBackend` interface (`looped_fok/backends/base.py`):

- **Loom 0.3.0 Backend (`LoomBackend`, AMD ROCm):**
  - Tracks each multi-turn conversation via deterministic `X-Loom-Session: fok-<hash>` headers while keeping auxiliary calls and background extractors `ephemeral=True`.
  - Before each multi-turn Pass-0 probe, pins Inkling 2 Mini's live GDN recurrent + KV frontier via `POST /v1/checkpoints/{name}` (`~0.3–0.5 ms`). On `(0, 0)`, releases the pin as token 1 streams; on `(1, 0)`, `(0, 1)`, `(1, 1)`, or Skill Dispatch, rewinds the same session via `X-Loom-Checkpoint` (`99%+` cached token reuse even at `100K+` context, with `409` busy-retire retry, `400` history-mismatch fallback, and auto-disable when `checkpoint_capacity=0`).
- **Native Apple Silicon Backend (`MLXBackend`, macOS arm64):**
  - Runs Inkling 2 Mini (`mlx-community/Inkling-2-Mini-4bit`) + the exact same `.gguf` FOK sidecars in a single process with zero conversion.
  - Taps raw unnormalized `[h11; h17]` after physical layers 11 and 17 and injects `+0.35 · v_oracle` **before** `unweighted_rms_norm` into the loop message bank for 100% zero-shot probe transfer (`8/8` probes, `7/7` live parity on M4 Pro 48 GB).
  - Applies Pass-0 skill slots (`Slot 1..3`) **in-pass before `lm_head`** (`0 ms` replay overhead) and clones immutable MLX KV+Conv caches (`0.09 ms` restore) for memory replays.
- **Harness Normalization & Agentic Safety:** Converts `role: "developer"` → `"system"`, preserves multimodal `image_url` content parts, handles `Transfer-Encoding: chunked`, bypasses auxiliary `session-title-llm` calls, reorders trailing harness runtime-context snapshots, and uses `scale=0.0` with `fok_prefill` on agentic/deep-context `(0, 1)` and deep-context `(1, 0)` turns to preserve memory awareness without Slot-0 CoT drift.
- **Automatic Post-Exploration Memory (`--auto-learn`, enabled by default):** While `role == "tool"` turns pass through without FOK probing, when a multi-step tool loop (`>= 2` tool results) ends with a clean substantial summary (`>= 240` chars, no `tool_calls`, `finish_reason == "stop"`), an ephemeral background distiller (`source: "auto_explore"`, `allow_delete=False`) extracts up to 4 deduplicated durable facts automatically.
- **Zero-Race Persistence & Observatory:** WAL-mode `SQLiteMemoryStore` + FTS5 BM25 (`<1 ms` bounded top-k retrieval at `10,000` active memories) with a pending-write ordering barrier, REST CRUD + version lineage endpoints, optional Bearer auth/CORS, and an opt-in NERV-styled live observatory dashboard (`--dashboard`).

---

## 7. 16-Slot Parallel Additive Layering & 32-Channel Probe Bus (`v0.6.0`)

`v0.6.0` expands the Post-Coda SwiGLU bank from 4 to **16 resident GPU slots** (`Slot 0 = Memory`, `Slots 1–12 = Domain Skills`, `Slots 13–15 = Style / Persona`, `h=1024`, `453.6 MB` F32) and generalizes the Pass-0 router into a **32-channel Generalized Metacognitive Probe Bus** (`fok.skill_probe_w [32, 4608]`, `fok.skill_probe_b [32]`).

### 7.1 `pack_adapter_ctrl` v2 (3-Layer Parallel Additive Composition, `magic = 0x7`)
Up to **3 orthogonal cartridges** (`Domain + Style + Memory`) compose simultaneously before `lm_head` with a `0.50 × ||h||` safety norm guard (`< 2 ms/tok`, `0` KV drop). The bit layout is 100% backward compatible with legacy single-layer control words (`slot_b == 0` & `slot_c == 0`):

```
Bits 31..28 : magic = 0x7
Bits 27..24 : slot_b (4-bit second layer, 0 = inactive)
Bits 23..20 : slot_c (4-bit third layer, 0 = inactive; bit 12 enables Slot 0 Memory as Layer C)
Bits 19..16 : slot_a (4-bit primary slot 0..15)
Bits 15..13 : scale_b_q (3-bit quantized scale for Layer B, step 0.2 -> 0.0..1.4)
Bit  12     : slot0_mem_en (when 1, Layer C forces Slot 0 Memory at scale_c)
Bits 11..9  : scale_c_q (3-bit quantized scale for Layer C, step 0.2 -> 0.0..1.4)
Bits  8..0  : scale_a_q (9-bit fixed-point scale for Layer A: scale_a = scale_a_q / 256.0)
```

Pairwise empirical orthogonality across 8 cartridges on 512 real `result_norm` tokens confirms `|cos(memory, skills)| <= 0.004`, `|cos(humanwrite-v2, coding/engineering)| <= 0.064`, and p95 layered `||0.8·a + 0.8·b|| / ||h|| <= 0.357` (well below the `0.50 × ||h||` norm guard).

### 7.2 32-Channel Metacognitive Probe Bus (`gate_mode = 4, 5, 6`)
- **Channel Map (`CHANNEL_TOKEN_IDS` in `looped_fok/manifest.py`):** 32 verified non-colliding `unused_` sentinel token IDs in `200025..200058` (skipping non-unused IDs `200028` and `200049`), plus `<|unused_200023|>` for targeted single-channel hits:
  - **Channels `0..14`:** Capability routing (`Slot 1..15`, active on `pass0` when `gate_mode = 9` (`1|8`) or `15` (`7|8`, Write-Only + Skill)).
  - **Channels `15..31`:** Generalized metacognitive signals (`ch=15: phase_synthesize` on `tool_return` — enabled by default; `ch=16: needs_verify` on `end_thinking` / `</thought>`; `ch=17..31` reserved for `needs_web_search`, `needs_code_exec`, `needs_clarify`, etc.).
- **`gate_mode = 6` (Bus Sweep):** Scans `ch=12..31` over a 1-token KV-cached boundary (`span_len >= 1`) and emits the highest-scoring sentinel token if its logit exceeds `0`.
- **`gate_mode = 4` / `12` (`4 | ((ch >> 4) << 3)`, Targeted Query):** Evaluates a specific channel `ch` (`0..31`) without colliding with Stage D.2 Write-Only (`gate_mode = 7` / `15`) and emits `<|unused_200023|>` on hit.
- **`</thought>` Boundary Interceptor (`_maybe_intercept_end_thinking`):** When any `end_thinking` channel (such as `ch=16: needs_verify`) is enabled via `POST /fok/bus`, the proxy halts generation at `</thought>`, runs a 1-token KV-cached `probe_bus(..., fok_prefill=...)` check, invokes any registered sidecar/layer action, and resumes visible output seamlessly.
- **Optional External Control:** `SessionCapabilityManager` (`/fok/session/cartridges`, `X-FOK-Session`) and the zero-dependency stdio MCP server (`looped_fok.mcp_cartridges`) allow explicit per-session layering/pinning/releasing while keeping subconscious Pass-0 autopilot as the default.

### 7.3 `CalibratedRefGate` (`ref_gate.npz`) & KV-Safe `fok_prefill`
Reference-only and hybrid `.fokpkg` v2 bundles embed a pure-NumPy calibrated TF-IDF + L2 logistic gate (`ref_gate.npz`, auto-trained with OOV-aware L2 normalization and word-priority vocabulary) that filters false-positive reference triggers (`cartridge-forge`: `9/9` TP, `0/19` FP; `electronics-audits`: `5/5` TP, `0/19` FP). Retrieved `[FOK_MEMORY]` payloads are injected via KV-cache-safe `fok_prefill` so prior conversation prefixes remain cached.

### 7.4 Optional Per-Token Learned Gate (`fok.ad_g_w / fok.ad_g_b`, `tok_gate.npz`, `v0.7.0`)
Inspired by GLM-5.4's gated progressive updates, each Post-Coda SwiGLU slot supports an optional `2,305`-parameter (`9.2 KB` F32) per-token logistic gate on `result_norm`: `g(h) = sigmoid(w_g · h + b_g)` (`fok.ad_g_w [16, 2304]`, `fok.ad_g_b [16]`, `147 KB` total across 16 slots). Legacy ungated `.fokpkg` bundles default to `w_g = 0, b_g = +10.0` (`g ≈ 1.0`, 100% backward compatible). On Loom AMDGPU, when `scale * g(h) <= 1e-3`, `@g_fok_coda_adapter` short-circuits and skips the 1024-neuron SwiGLU matmul entirely — eliminating off-domain interference on CoT prose, markdown explanations, and tool-call JSON tokens (`0.994–0.996` within-turn OOF AUC, `-100%` `tool_json` & prose KL).
