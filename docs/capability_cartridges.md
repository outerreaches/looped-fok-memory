# FOK-Gated Capability Cartridges (16-Slot Layered Bank & `.fokpkg` v2 Guide)

In addition to **Slot 0 (Memory)**, Inkling 2 Mini's Post-Coda SwiGLU bank supports up to **15 additional on-GPU capability slots** on Loom 0.3.0 (`Slots 1–12` Domain Skills, `Slots 13–15` Style / Persona; up to `31` on MLX) — each a `28.3 MB` (`h=1024`, `7.08M` param) residual adapter gated by **Pass-0 FOK linear probes** on `[l_out-11; l_out-17]` (`0` extra prompt tokens, `100%` bit-identical base model when silent), plus **3-layer parallel additive composition** (`Domain + Style + Memory`) with a `0.50 × ||h||` norm guard.

Cartridges are distributed as SHA-256 verified **`.fokpkg` v2** bundles (`skill`, `style`, `hybrid`, or `reference_only`) and hot-swapped live via `looped-fok cartridges mount` or the `/dashboard` Cartridge Bay. Reference-only and hybrid bundles embed an auto-trained pure-NumPy **`CalibratedRefGate` (`ref_gate.npz`)** to prevent lexical false-positive triggers.

---

## 1. Pre-Flight Decision Gate (When to Use a Capability Cartridge)

Before distilling a new cartridge, classify the target domain:

| Goal | Recommended Mechanism | Why (Empirical Evidence) |
| :--- | :--- | :--- |
| **Coding, formal syntax, API idioms, visual style** (e.g. Rust `clippy -D warnings`, Z3 SMT, Three.js) | **Post-Coda Capability Cartridge (`h=1024`, `28.3 MB`)** | Rust v2: **`64% → 92%` `clippy_clean@1`** (`+28 pp`, beats Kimi K3.1 Pro `88%`); Z3 SMT: **`60% → 80%`** (`+20 pp`). |
| **Private / unseen / mutable factual knowledge** (docs, APIs, IPs, specs) | **Pass-0 FOK Gate + KV-Cache RAG / `[FOK_MEMORY]` Payload** | Controlled synthetic SDK test (`KestrelMesh v3.4`): Post-Coda scored **`1/30 (3.3%)`** live vs. Top-2 BM25 RAG **`21/30 (70.0%)`**, while Pass-0 FOK hit **`1.0000` AUC** as a zero-latency corpus trigger. |
| **Domain rules + formal skill together** | **KV-Cache `[FOK_MEMORY]` Payload** (Slot 0) | On held-out Helios-7 CubeSat benchmarks, a `210`-token `[FOK_MEMORY]` payload alone lifted SciPy `24%→100%` and `std`-only Rust `6.7%→80%`. |

---

## 2. End-to-End Replication Pipeline

### Stage 1 — Verified Teacher Trajectories
Generate `40–90` disjoint training problems and verify every teacher trajectory with an **executable oracle** (`cargo clippy -- -D warnings && cargo test`, `python3` + `z3-solver`, or headless renderer). Keep only `PASS_ALL` traces (`10K–40K` tokens is sufficient for `h=1024`).

### Stage 2 — Exact Quantized `result_norm` Feature Tapping
Tap the frozen `Q4_K_XL` backbone's `result_norm` stream (`2304-d` float32) over each `PASS_ALL` trajectory via Loom `/v1/sequences`. Training on exact quantized residuals prevents any FP16→Q4 distribution shift at serving time.

### Stage 3 — KL-Anchored Post-Coda SwiGLU Training (`h=1024`)
Train a 3-tensor SwiGLU residual adapter (`fok.ad_wg [1024, 2304]`, `fok.ad_wu [1024, 2304]`, `fok.ad_wd [2304, 1024]`, `28.3 MB` F32) directly before the frozen `lm_head`:

$$\mathcal{L} = \text{CE}(\text{logits}_{\text{ad}}, y_{\text{teacher}}) + \lambda_{\text{KL}}\,\text{KL}(p_{\text{base}} \,\|\, p_{\text{ad}}) + \lambda_{\text{norm}}\,\|\Delta h\|_2$$

**Proven hyperparameters (`Inkling-2-Mini-UD-Q4_K_XL`):**
- `hidden = 1024`, `lr = 1e-3` (cosine decay), `epochs = 12–18`, `kl_w = 0.05` (`0.10` for `<15K`-token datasets), `norm_w = 0.01`, `weight_decay = 1e-4`.
- **Target diagnostics:** `||Δh|| / ||h|| ≈ 6–8%`, `Val KL ≈ 0.25–0.50`, `||W_down||_F ≈ 2.3–4.2`.

### Stage 4 — Agent-Agnostic Pass-0 Skill Router (`server/train_skill_router.py`)
Train skill probes against **cross-domain negatives, homonym/hard negatives** (e.g., iron corrosion *"rust"*, C++/Go/Zig, SymPy), and **multi-turn continuations + topic switches** across the **4-regime agent-agnostic envelope matrix** (`E0` bare, `E1` short assistant, `E2` generic tool-agent system + JSON tools + workspace rules, `E3` multi-turn). By default, `train_skill_router.py` checks positive phrasing diversity (flagging repetitive prefix templates) and applies **cross-slot negative-margin calibration** (aligning max hard-negative OOF logit to `-1.5` and median positive OOF logit to `+4.0` without changing ROC AUC) so independently trained `.fokpkg` cartridges compose cleanly when hot-swapped into any GPU slot:

```bash
python3 server/train_skill_router.py \
  --dataset ./skill_router_dataset.json \
  --tokenizer /path/to/tokenizer.json \
  --tap-url http://127.0.0.1:8196 \
  --regimes E0,E1,E2 \
  --export-probes-dir ./probes \
  --out ./joint_skill_router.npz
```

### Stage 5 — Pack 4-Slot Stage H Bank & Deploy (`server/build_multislot_bank.py`)
Pack Slot 0 (Memory) + Slots 1–3 (Skills) + `joint_skill_router.npz` into a single `113.3 MB` GGUF bank, patch `llm.loom` for Stage H (`200025..200027`), and patch `tokenizer.json`:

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

Start the proxy with `--enable-skills`:

```bash
python3 -m looped_fok.proxy \
  --host 127.0.0.1 --port 8190 \
  --upstream http://127.0.0.1:8189 \
  --model inkling-stage-e \
  --public-model inkling-fok-memory \
  --store ~/.local/share/looped-fok/memories.db \
  --top-k 8 --write-top-k 12 \
  --default-temperature 1.0 --default-top-p 1.0 \
  --enable-skills
```

---

## 3. Verification Checklist
1. **Silent bit-identity:** `fok_ctrl = 0` matches base Inkling 2 Mini bit-for-bit.
2. **Hard-negative immunity:** Homonyms (e.g. *"how rust forms on iron"*) and near-domain languages (C++/Go/SymPy) stay `skill=None`.
3. **Multi-turn continuity & topic switch:** Follow-up turns stay in-slot; unrelated topic switches drop to `skill=None` immediately.
4. **Executable held-out gain (uncapped):** Verify `pass@1` improvement on a disjoint, oracle-graded held-out suite (`n >= 20`) at `reasoning_effort="high"` and `max_tokens >= 16384`.
5. **Tool-call & Read-FOK composition:** Verify valid `tool_calls` JSON when `tools` schemas are passed alongside an active skill slot, and verify pinned / `X-Fok-Skill` cartridges compose with Read-FOK `[FOK_MEMORY]` payloads rather than being overridden by Slot 0.
