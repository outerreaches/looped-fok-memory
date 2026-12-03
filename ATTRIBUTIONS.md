# Attributions & Research Lineage

`looped-fok-memory` builds directly on open research in looped/recurrent language models, cross-model linear alignment, and modular weight-space implants. We gratefully acknowledge the following foundational work:

---

## 1. Zero-Training `L5` Audio Ridge Map on Inkling 2 Mini

- **Author:** Jackie (`@latakian_`)
- **Date:** December 1–2, 2026
- **Source:** [https://x.com/latakian_/status/2127635696760271007](https://x.com/latakian_/status/2127635696760271007)
- **Contribution & Relation to This Repo:**
  Demonstrated that a single closed-form linear Ridge projection from a frozen off-the-shelf audio encoder (e.g., AST, WavLM, Whisper) injected into **Layer 5** (the Prelude → 3× Recurrent Core boundary) of a completely frozen **Inkling 2 Mini** gives the model hearing, multi-clip temporal reasoning, acoustic/reverb perception, and zero-shot compositionality with **zero LLM training**. This directly inspired our `fok_l5_patch` wire protocol (`looped_fok/sensory.py`), Loom/MLX `L5` injection hooks, and `.fokpkg` v2 `sensory_audio` cartridges.

---

## 2. Plato's Key — Closed-Form Cross-Model Hidden-State Alignment

- **Authors:** Hazy Research (Stanford University)
- **Date:** November 25, 2026
- **Source:** [https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- **Contribution & Relation to This Repo:**
  Introduced closed-form linear mappings between frozen model hidden spaces, showing that semantic representations across independently trained models share linearly recoverable geometry without gradient-based fine-tuning. This underpins the Ridge-regression hidden-state projection used in our `L5` sensory input bus.

---

## 3. Weight-Space Micromachines (Modular Implants for Frozen LLMs)

- **Author:** Dimitris Papailiopoulos (and collaborators)
- **Date:** November 2026
- **Source:** [https://papail.io/papers/wsm/](https://papail.io/papers/wsm/)
- **Contribution & Relation to This Repo:**
  Demonstrated modular, parallel weight-space "implants" (such as tiny perceptual modules attached to a frozen LLM) that inject specialized capabilities without modifying base model weights. This directly informs our parallel-additive Post-Coda SwiGLU cartridge architecture (16-slot `.fokpkg` v2) and our parallel `L5` sensory input bus.

---

## 4. Base Models, Inference Engines & Frozen Encoders

- **Inkling 2 Mini** & **Loom** inference runtime (hybrid GDN + attention, looped 3× Core architecture).
- **MLX** & **mlx-lm** (Apple Silicon native execution backend).
- **Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`)**, **WavLM (`microsoft/wavlm-base-plus`)**, and **Whisper (`openai/whisper-small`)** for optional frozen audio feature extraction in `sensory_audio` cartridges.
