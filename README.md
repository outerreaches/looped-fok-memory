# Looped FOK Memory

**Unified Single-Pass On-GPU Read+Write Feeling-of-Knowing (FOK) Memory for Looped Transformers**

> Client, memory sidecar, pluggable policy layer, and OpenAI-compatible proxy for a Loom 0.3.0 **Inkling 2 Mini** (`inkling2_loop`) server running zero-text-token on-GPU Read+Write FOK gating and a `14.15 MB` FOK-gated Post-Coda SwiGLU adapter.
>
> **New here?** Start with the high-level narrative writeup: **[Teaching Small Local Models to Know What They Know (`docs/overview.md`)](docs/overview.md)**.

![Unified Single-Pass On-GPU Read+Write Looped FOK Architecture](docs/assets/architecture_overview.png)

---

## Scope & Architecture

> [!IMPORTANT]
> **Client/Proxy + Separately Deployed Loom Server:** This repository provides the standalone Python memory store (`GeneralMemoryStore`), policy layer (`PolicyFilter` / `ScopePolicyFilter`), direct client (`UnifiedFOKClient`), and OpenAI-compatible streaming proxy (`looped_fok.proxy`). Running the on-GPU FOK kernels requires a separately deployed Loom 0.3.0 `inkling-stage-e` server with the `19.95 MB` GGUF sidecars (`fok_bank_coding.gguf` + `fok_coda_adapter.gguf`); see [`server/README.md`](server/README.md) for pinned versions, SHA-256 checksums, and deployment commands.

**How Looped FOK works:**
1. **Orthogonal Pass-0 Metacognition:** Inside Inkling 2 Mini's Pass-0 bank `[l_out-11; l_out-17]`, linear probes for *"I need to look up a memory"* (`Read-FOK`, `probe_w[0]`) and *"The user stated a durable fact worth remembering"* (`Write-FOK`, `probe_w[1]`) are nearly orthogonal (**`cos = -0.0124`**).
2. **Prefill-Only Cross-Pass Steering (`+0.35 · v_oracle`):** When Pass-0 Read-FOK fires, prefill-only bank steering reverses Coda collapse so an on-GPU 64-unit SiLU System-2 Coda Reader can verify whether retrieval is genuinely needed (**`91.7%` forced-FP rejection**).
3. **11-Token Native Quadrant Protocol (`200011..200021`):** One single prefill pass on one model signals all four `(Read, Write)` quadrants with **zero extra Write-FOK model pass** (`0` text scent tokens):
   - `(0, 0)` **Untouched** → no replay, **`100%` silent bit-exact** to base Inkling 2 Mini.
   - `(1, 0)` **`200011..200015`** → Category-routed memory dereference (`0` write extractor calls).
   - `(0, 1)` **`200016`** → Memory-active replay + background `add` commit (works even when the store is empty via Write-Only `gate_mode = 7`).
   - `(1, 1)` **`200017..200021`** → Category-routed dereference + background `update`/`delete` commit in one signal token.
4. **FOK-Gated Post-Coda SwiGLU Adapter (`14.15 MB` GGUF, `magic = 0x7`):** Applied on-GPU to `result_norm` right before `lm_head` **only on Memory-Active replays** (`Val CE: 2.9453 → 0.8313`, `Teacher Top-1: 81.34% → 91.60%`, `Val KL = 0.3523`, `||Δh||/||h|| = 4.33%`). Produces natural, disclaimer-free write/update/read responses while keeping `(0, 0)` turns `100%` silent bit-exact.
5. **OpenAI-Compatible Proxy (`looped_fok.proxy`) + Production SQLite+FTS5 Backend (`SQLiteMemoryStore`):** Tested end-to-end with **`dsh` (DeepSeek Harness)** (`examples/fok-dsh.patch.yml`); supports automatic `role == "tool"` passthrough, WAL-mode SQLite + FTS5 BM25 bounded top-k retrieval (`0.94 ms` read top-8 / `0.72 ms` write top-12 across `10,000` active memories), ACID batch commits, and an explicit pending-write ordering barrier so an immediate follow-up recall always sees the prior turn's committed write.
6. **Stage H — Multi-Slot FOK-Gated Capability Cartridges (`--enable-skills`, `v0.3.0`):** Extends the same Post-Coda SwiGLU bank to **4 on-GPU slots** (`Slot 0 = Memory`, `Slots 1–3 = Domain Skills`, `h=1024`, `28.3 MB` each) routed directly on GPU by **Pass-0 linear skill probes** (`[l_out-11; l_out-17]`, sentinel tokens `200025..200027`, zero regex). General turns remain `100%` silent bit-exact; triggered skill turns replay against the warm KV prefix cache (`~42–46 ms` open) with `0` extra prompt tokens and full tool-calling compatibility. See [`docs/capability_cartridges.md`](docs/capability_cartridges.md) and [`server/README.md`](server/README.md).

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

### 3. Production Scale & Cross-Session `dsh` Reasoning (`v0.2.0`, `SQLiteMemoryStore`)
- **10,000-Memory Scale Benchmark (`tests/test_sqlite_scale.py`):** `10,003` active memories across 10 repos — **`1.03 ms`** bounded `read_top8` (`n_surfaced <= 8`) and **`0.73 ms`** bounded `write_top12` via stdlib SQLite WAL + FTS5 BM25.
- **6-Session Cross-Process `dsh headless` Reasoning (`meridian-ingest`):** Across 6 independent `dsh` invocations (zero shared harness history), the model learned runtime/security/schedule constraints (`S1`), stayed silent on an ephemeral security Q&A (`S2`), caught all 3 hidden violations in a teammate's PR (`GPLv3` crate, `/tmp` write on read-only rootfs, logging `X-API-Key`, `S3`), synthesized 4 separate constraints to reject a `400 MB` in-RAM GeoIP load + Friday freeze deploy (`S4`), atomically updated RAM (`256 MiB → 1 GiB`) and tombstoned the freeze (`S5`), and re-reasoned with the updated `~600 MB` headroom and zero stale ghosting (`S6`).

### 4. Stage H — FOK-Gated Capability Cartridges (`v0.3.0`, `h=1024`, `28.3 MB` / slot)

| Domain | Training Data | Held-Out Result (Oracle-Graded) | Pass-0 Router (Multi-Turn + Hard-Neg CV AUC) | Artifact |
| :--- | :--- | :--- | :---: | :--- |
| **Rust Systems v2 (`Slot 1`)** | 82 `PASS_ALL` Kimi K3.1 Pro (`37.3K` tok) | `n=25`: **`clippy_clean@1`: `64% → 92%` (`+28 pp`, beats K3.1 Pro `88%`)**; `test_pass@1`: **`76% → 96%`** (ties K3.1 Pro) | `0.9975` (`0` FP on iron `"rust"` & C++/Go) | [`fok_skill_rust_v2_h1024.gguf`](https://huggingface.co/outerreaches/inkling-2-mini-looped-fok-sidecars) |
| **Voxel Three.js (`Slot 2`)** | 31 DS4.1 Flash scenes (`248.8K` tok) | `12/12` zero-error first-shot generalization renders; Val CE `1.34 → 0.87` | `1.0000` (`0/450` FP) | *(reproducible via guide)* |
| **Z3 SMT (`Slot 3`)** | 38 `PASS_ALL` Kimi K3.1 Pro (`11.8K` tok) | `n=25`: **`verify_pass@1`: `60% → 80%` (`+20 pp`, 62.5% gap closed)** | `0.99997` (`0/405` FP) | *(reproducible via guide)* |
| **Compiled RAG Boundary (`KestrelMesh v3.4`)** | 87 synthetic SDK QA pairs (`4.8K` tok) | **Clean negative:** Post-Coda `1/30 (3.3%)` vs. Top-2 BM25 RAG `21/30 (70.0%)` — confirms Post-Coda is for **skills**, while Pass-0 FOK (`1.0000` AUC) + KV payload is for **facts** | `1.0000` | See [`docs/capability_cartridges.md`](docs/capability_cartridges.md) |

### Known Limitations & Scaling Scope
- **Storage scaling (`SQLiteMemoryStore` vs `GeneralMemoryStore`):** Use `SQLiteMemoryStore` (`--store memories.db`, default in `v0.2.0`) for production scale — stdlib SQLite WAL + FTS5 BM25 delivers **`O(log N)` incremental ACID writes** and **bounded `O(k)` top-k retrieval** (`0.94 ms` read top-8, `0.72 ms` write top-12 at `10,000` active memories in `tests/test_sqlite_scale.py`, auto-migrating legacy `memories.json`). The lightweight in-memory `GeneralMemoryStore` (`.json`) remains available for small-store prototyping.
- **Long harness system-prompt Read-FOK sensitivity:** Under `dsh`'s ~3.5K-token agent system prompt, a synthetic project named `zephyr-mesh` collided with the real-world Zephyr RTOS so Read-FOK stayed conservative (future improvement: include `dsh`-length system prompts in Read-FOK training).
- **Direct client vs proxy extraction:** `looped_fok.proxy` runs background extraction with a pending-write ordering barrier; direct `UnifiedFOKClient.chat_turn()` runs extraction synchronously.
- **Harness coverage:** End-to-end live integration has been verified with **`dsh`** (both `dsh headless` and `dsh web`); other OpenAI-compatible harnesses follow the same standard API but are untested.

---

## Security & Trust Model

> [!WARNING]
> **Trusted Localhost Default (Optional Bearer Auth):** `looped-fok serve` (`looped_fok.proxy`) defaults to **single-user, trusted-local-caller** mode bound to `127.0.0.1`. Callers supply `X-FOK-Scope` / `X-FOK-Tenant` headers to isolate workspaces; `ScopePolicyFilter` is **fail-closed** when `context` is absent (returning `[]`). When exposing the proxy on a LAN or browser tool, set `--api-key` (or `LOOPED_FOK_API_KEY`) and `--cors-origin` (or place an authenticated TLS reverse proxy in front).

---

## Quickstart

```bash
pip install -e ".[dev]"
python3 -m unittest discover -s tests -v
```

### Run the OpenAI-Compatible Memory Proxy (`looped-fok` CLI)

```bash
looped-fok serve \
  --backend loom \
  --host 127.0.0.1 --port 8190 \
  --upstream http://127.0.0.1:8189 \
  --model inkling-stage-e \
  --public-model inkling-fok-memory \
  --store ~/.local/share/looped-fok/memories.db \
  --top-k 8 --write-top-k 12 \
  --default-temperature 1.0 --default-top-p 1.0 \
  --enable-skills \  # optional: Stage H on-GPU Pass-0 skill routing (Slots 1-3)
  --dashboard        # optional: NERV-styled live observatory UI at http://127.0.0.1:8190/dashboard
```

*(Or pass `--bank-manifest deploy/bank_4slot.example.json --verify-artifacts` for declarative slot definitions and fail-closed SHA-256 activation checks, and `--dashboard-redact` to hide query previews in the UI.)*

### CLI Diagnostics, Memory Management & Cross-Backend Parity

```bash
looped-fok doctor --url http://127.0.0.1:8190
looped-fok parity --url http://127.0.0.1:8190 --enable-skills
looped-fok mem list --store ~/.local/share/looped-fok/memories.db
looped-fok mem export ./backup.jsonl --store ~/.local/share/looped-fok/memories.db
```

Use `X-Fok-Skill: rust|threejs|z3|off` on any request to force or bypass a capability slot. Service templates for Linux (`systemd`), macOS (`launchd`), and Windows (`PowerShell`) live in [`deploy/`](deploy/). See [`examples/quickstart_coding_agent.py`](examples/quickstart_coding_agent.py), [`examples/custom_policy_filter.py`](examples/custom_policy_filter.py), [`docs/architecture.md`](docs/architecture.md), [`docs/capability_cartridges.md`](docs/capability_cartridges.md), and [`server/README.md`](server/README.md) for full details.

---

## License

MIT — see [`LICENSE`](LICENSE).
