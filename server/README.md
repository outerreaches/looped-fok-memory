# Looped FOK Server Deployment & Artifact Manifest

This repository ships the **Python memory store, policy filter, client, and OpenAI-compatible proxy** (`looped_fok`). To run the full on-GPU Read+Write FOK loop, deploy a compatible **Loom 0.3.0** server hosting **Inkling 2 Mini** (`inkling2_loop`) with the two lightweight FOK sidecar GGUF artifacts below.

---

## Pinned Host Stack & Artifact Checksums

| Artifact | Size | SHA-256 | Role |
|---|---:|---|---|
| **Base model:** `unsloth/Inkling-2-Mini` (`loom-fun__unsloth-Inkling-2-Mini-loom-b5e33e1`, `Inkling-2-Mini-UD-Q4_K_XL.gguf`) | base | *(upstream Loom package)* | Frozen 3-pass looped MoE backbone |
| **Runtime:** Loom `0.3.0` (`loom-serve`) | binary | *(upstream Loom 0.3.0)* | GPU inference runtime (tested on AMD Radeon 8060S `gfx1151`) |
| **Sidecar 1:** `fok_bank_coding.gguf` | `5.84 MB` | `603a6eeccb7b504b93bcde7e8381aab3708d8e98406671524bf5ece3ca988ae6` | 9-tensor F32 GGUF: Pass-0 Read/Write/Category probes (`L0+L1+L2_DSH` 3.3K-tok trained, `scope=6` `span_last`-only steering — KV prefix-cache invariant), `v_oracle`, System-2 Coda MLP64 |
| **Sidecar 2:** `fok_coda_adapter.gguf` | `14.16 MB` | `e7841bdb313b89ee3f8ab74ddf2ebca650f2777583644b635b068079cb96430e` | 3-tensor F32 GGUF: Stage E.2 KL-regularized Post-Coda SwiGLU Residual Adapter (`hidden=512`, `magic=0x7`, Slot 0) |
| **Capability Cartridge (Optional):** `fok_skill_rust_v2_h1024.gguf` | `28.31 MB` | `8799fafdb2df982e8df23ef8d1589dee5d022e67582598b4ebf79f15d3eb1244` | 3-tensor F32 GGUF: Rust Systems v2 Post-Coda SwiGLU Cartridge (`hidden=1024`, `92%` `clippy_clean@1`, `96%` `test_pass@1`, Slot 1) |

*(Core memory sidecars: **`19.95 MB`**; optional Rust v2 capability cartridge: **`+28.31 MB`**.)*

### Download Sidecars

- **Hugging Face (primary):** [`outerreaches/inkling-2-mini-looped-fok-sidecars`](https://huggingface.co/outerreaches/inkling-2-mini-looped-fok-sidecars)
  ```bash
  hf download outerreaches/inkling-2-mini-looped-fok-sidecars \
    fok_bank_coding.gguf fok_coda_adapter.gguf fok_skill_rust_v2_h1024.gguf SHA256SUMS.txt \
    --local-dir ./fok-sidecars
  sha256sum -c ./fok-sidecars/SHA256SUMS.txt
  ```
- **GitHub Releases (mirror):** Core memory sidecars attached to [`v0.1.0`](https://github.com/outerreaches/looped-fok-memory/releases).

---

## Stage H / v0.6.0 — 4-Slot & 16-Slot Layered Bank + 32-Ch Probe Bus

To serve **Slot 0 (Memory)** alongside up to **3 slots (4-slot bank, `113.3 MB`)** or **15 slots (16-slot layered bank, `453.6 MB`, 3-layer parallel additive + 32-channel Probe Bus)** in one Loom 0.3.0 server with native on-GPU Pass-0 routing (zero regex):

> [!NOTE]
> **Linux `mlock` Ceiling (`15.6 GiB`):** When serving the **16-slot F32 bank (`453.6 MB`)** alongside the `17.6 GB` base model + DSpark drafter, omit `--pool_backing=fixed` from `loom-serve` (use `--parameter_mode=file` alone) to avoid `RESOURCE_EXHAUSTED(8)` on systems with a `16 GiB` `RLIMIT_MEMLOCK` ceiling. On Beelink (128 GB unified RAM), dropping `--pool_backing=fixed` loads cleanly in `~6 s` and leaves `~105 GiB` available RAM.

1. **Train joint Pass-0 skill probes** (`server/train_skill_router.py`) against a Pass-0 tap server (`inkling-fok-tap`) with hard negatives and multi-turn continuations/topic switches.
2. **Pack the 4-slot bank & patch `llm.loom` + `tokenizer.json`** (`server/build_multislot_bank.py`):
   ```bash
   python3 server/build_multislot_bank.py \
     --slot0 ./fok-sidecars/fok_coda_adapter.gguf \
     --slot1 ./fok-sidecars/fok_skill_rust_v2_h1024.gguf \
     --probes ./joint_skill_router.npz \
     --out-gguf ./fok_skill_bank_4slot_h1024.gguf \
     --src-loom /path/to/single_slot_h1024/llm.loom \
     --dst-loom ./multislot_pkg/program/llm.loom \
     --src-tokenizer /path/to/tokenizer.json \
     --dst-tokenizer ./multislot_pkg/tokenizer.json
   ```
3. **Launch `looped_fok.proxy` with `--enable-skills`:**
   - Pass-0 probe (`magic=0x6`): `gate_mode = 9` (`1|8`, Read+Write+Skill) or `15` (`7|8`, Write+Skill) emits reserved sentinel tokens `200025` (Slot 1 Rust), `200026` (Slot 2 Three.js), or `200027` (Slot 3 Z3) when `(R=0, W=0)`.
   - Adapter replay (`magic=0x7`): `(0x7 << 28) | ((slot & 0x3) << 16) | round(scale * 256)`.
   - Per-request override: `X-Fok-Skill: rust|threejs|z3|off`.
   - Recommended Loom `definition` settings in your deploy JSON for long agentic sessions (`dsh` / Hermes):
     - `"prefill_capacity": 8192` (handles long agent system prompts cleanly),
     - `"checkpoint_capacity": 4` (enables `LoomBackend` automatic `POST /v1/checkpoints/{name}` pin + `X-Loom-Checkpoint` rewind, preserving **`99%+` KV+GDN recurrent cache hits** across FOK replays even at `100K+` context),
     - `"prefix_cache_capacity": 6` (retains multiple intermediate GDN prefix checkpoints instead of sticking on the first `8,192`-token boundary).

See [`../docs/capability_cartridges.md`](../docs/capability_cartridges.md) for the full cartridge distillation cookbook.

---

## Minimal End-to-End Reproduction

```bash
# 1. Start the Loom 0.3.0 server on loopback :8189
loom-serve \
  --device=amdgpu://?completion_spin_ns=4294967295 \
  --pool_backing=fixed --parameter_mode=file \
  --listen=127.0.0.1:8189 \
  --model=/path/to/deploy_multislot_prod.json

# 2. Start the OpenAI-compatible Looped FOK proxy on loopback :8190
looped-fok serve \
  --backend loom \
  --host 127.0.0.1 --port 8190 \
  --upstream http://127.0.0.1:8189 \
  --model inkling-stage-e \
  --public-model inkling-fok-memory \
  --store ~/.local/share/looped-fok/memories.db \
  --top-k 8 --write-top-k 12 \
  --default-temperature 1.0 --default-top-p 1.0 \
  --dashboard \
  --enable-skills   # omit for memory-only mode; pass --no-auto-learn to disable post-exploration distillation

# 3. Qualify the deployment with doctor + isolated cross-backend parity checks
looped-fok doctor --url http://127.0.0.1:8190
looped-fok parity --url http://127.0.0.1:8190 --enable-skills

# 4. Verify Write -> Ephemeral -> Cross-Session Recall (e.g. via dsh headless)
dsh --profile headless --patch examples/fok-dsh.patch.yml \
  "Remember for my project nova-edge: Go 1.23 with Podman rootless (never Docker), tests use -tags=unit against 127.0.0.1:9091."
dsh --profile headless --patch examples/fok-dsh.patch.yml \
  "Explain TCP FIN vs RST in 2 sentences."
dsh --profile headless --patch examples/fok-dsh.patch.yml \
  "What container runtime and test command should my coding agent use for nova-edge?"
```

---

## Apple Silicon Native MLX Deployment (Single-Process, Zero-Replay Skills)

On Apple Silicon Macs (`>= 32 GB` unified memory; verified on **MacBook M4 Pro 48 GB**, `17.43 GB` active Metal memory), `--backend mlx` runs **Inkling 2 Mini** + the exact same Hugging Face `.gguf` sidecars directly in-process via MLX with **zero Loom dependency**, **zero weight conversion**, and **zero replay round-trip** on Pass-0 skill hits:

```bash
# 1. Create a Python 3.12 venv and install MLX + mlx-lm (inkling2 support) + looped-fok-memory
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx gguf "git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head"
uv pip install --python .venv/bin/python -e .

# 2. Download the Hugging Face sidecars (exact same files as Linux/AMD Loom!)
hf download outerreaches/inkling-2-mini-looped-fok-sidecars \
  fok_bank_coding.gguf fok_coda_adapter.gguf fok_skill_rust_v2_h1024.gguf SHA256SUMS.txt \
  --local-dir ./fok-sidecars

# 3. Serve locally on :8190 (single process!)
.venv/bin/looped-fok serve \
  --backend mlx \
  --host 127.0.0.1 --port 8190 \
  --model mlx-community/Inkling-2-Mini-4bit \
  --fok-bank ./fok-sidecars/fok_bank_coding.gguf \
  --fok-adapter ./fok-sidecars/fok_coda_adapter.gguf \
  --public-model inkling-fok-memory \
  --default-temperature 1.0 --default-top-p 1.0 \
  --dashboard \
  --enable-skills

# 4. Verify end-to-end parity (7/7 PASS on M4 Pro 48 GB)
.venv/bin/looped-fok doctor --url http://127.0.0.1:8190
.venv/bin/looped-fok parity --url http://127.0.0.1:8190 --enable-skills
```

*(For a multi-slot bank with Rust/Three.js/Z3, pass `--fok-adapter ./fok_skill_bank_4slot_h1024.gguf`. See [`../deploy/launchd/com.outerreaches.looped-fok-proxy.plist`](../deploy/launchd/com.outerreaches.looped-fok-proxy.plist) for a macOS `launchd` service template.)*
