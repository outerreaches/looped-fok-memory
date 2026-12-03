"""Zero-training L5 Sensory Input Bus (`fok_l5_patch`) and `.fokpkg` v2 `sensory_audio` runtime.

Implements per-request continuous hidden-state injection at Inkling 2 Mini Layer 5
(the Prelude -> 3x Recurrent Core boundary) using closed-form linear Ridge maps from
frozen off-the-shelf audio encoders (AST, WavLM, Whisper).

Attribution & Lineage:
  - Jackie (@latakian_, Dec 2026): closed-form Ridge map from frozen audio encoders into
    Inkling 2 Mini Layer 5 (K=4..8 placeholder slots, zero LLM backprop).
  - Hazy Research (Nov 2026): Plato's Key (closed-form cross-model hidden-state alignment).
  - Dimitris Papailiopoulos (Nov 2026): Weight-Space Micromachines (modular implants for frozen LLMs).
"""

from __future__ import annotations

import base64
import io
import logging
import struct
import threading
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np

LOG = logging.getLogger("looped_fok.sensory")

L5_PATCH_MAGIC_BASE = 0x4C350000
L5_MAX_K = 16
D_MODEL = 2304


def pack_l5_patch(
    vecs: np.ndarray,
    pos0: int,
    *,
    layer_sel: int = 5,
    pos1: int = 0,
    k1: int = 0,
) -> str:
    """Pack `[K, 2304]` float vectors into the hex `"fok_l5_patch"` wire format for Loom & MLX.

    Wire layout (little-endian):
      - 16-byte header `<4i`:
          hdr[0] = 0x4C350000 | (layer_sel & 0xFFFF)
          hdr[1] = pos0   (start token offset of span 0 in prompt)
          hdr[2] = k0     (number of f16[2304] slots in span 0)
          hdr[3] = ((pos1 & 0xFFFF) << 16) | (k1 & 0xFFFF)
      - Body: `(k0 + k1) * 2304 * 2` bytes of contiguous IEEE-754 float16 vectors.
    """
    arr = np.asarray(vecs, dtype=np.float16)
    if arr.ndim != 2 or arr.shape[1] != D_MODEL:
        raise ValueError(f"Expected shape [K, {D_MODEL}], got {arr.shape}")
    total_k = int(arr.shape[0])
    if total_k < 1 or total_k > L5_MAX_K:
        raise ValueError(f"Total L5 patch slots K must be in 1..{L5_MAX_K}, got {total_k}")
    k0 = total_k - int(k1)
    if k0 < 0 or k1 < 0:
        raise ValueError(f"Invalid span split k0={k0}, k1={k1} for total_k={total_k}")
    packed1 = ((int(pos1) & 0xFFFF) << 16) | (int(k1) & 0xFFFF)
    hdr = struct.pack("<4i", L5_PATCH_MAGIC_BASE | (int(layer_sel) & 0xFFFF), int(pos0), int(k0), packed1)
    return (hdr + np.ascontiguousarray(arr, dtype="<f2").tobytes()).hex()


def unpack_l5_patch(hex_str: str) -> tuple[int, int, int, int, int, np.ndarray]:
    """Decode `"fok_l5_patch"` hex string -> `(layer_sel, pos0, k0, pos1, k1, vecs_f32[K, 2304])`."""
    raw = bytes.fromhex(hex_str.strip())
    if len(raw) < 16:
        raise ValueError("fok_l5_patch payload shorter than 16-byte header")
    magic_lyr, pos0, k0, packed1 = struct.unpack("<4i", raw[:16])
    if (magic_lyr & 0xFFFF0000) != L5_PATCH_MAGIC_BASE:
        raise ValueError(f"Invalid fok_l5_patch magic: 0x{magic_lyr:08x}")
    layer_sel = magic_lyr & 0xFFFF
    pos1 = (packed1 >> 16) & 0xFFFF
    k1 = packed1 & 0xFFFF
    total_k = k0 + k1
    expected = 16 + total_k * D_MODEL * 2
    if len(raw) < expected:
        raise ValueError(f"fok_l5_patch truncated: got {len(raw)} bytes, need {expected}")
    vecs = np.frombuffer(raw[16:expected], dtype="<f2").reshape(total_k, D_MODEL).astype(np.float32)
    return layer_sel, int(pos0), int(k0), int(pos1), int(k1), vecs


def decode_wav_bytes_16k(wav_bytes: bytes) -> np.ndarray:
    """Decode PCM WAV bytes to 16 kHz mono float32 without torchaudio/torchcodec dependencies."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    if sr != 16000:
        try:
            from scipy.signal import resample_poly
            arr = resample_poly(arr, 16000, sr).astype(np.float32)
        except ImportError:
            # Pure-NumPy linear resampling fallback when scipy is absent
            new_len = max(1, int(round(len(arr) * 16000.0 / sr)))
            xp = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
            x = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
            arr = np.interp(x, xp, arr).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


@dataclass
class RidgeHead:
    """Closed-form Ridge projection matrix `[d_in, k*2304]` with RMS norm calibration."""
    name: str
    encoder_id: str
    encoder_kind: str  # "ast" | "wavlm" | "whisper"
    k_slots: int
    inject_layer: int
    w: np.ndarray          # [d_in, k * 2304] float32
    z_mean: np.ndarray     # [1, d_in] float32
    z_std: np.ndarray      # [1, d_in] float32
    h_mean: np.ndarray     # [1, k * 2304] float32
    target_rms: float

    def project(self, z: np.ndarray) -> np.ndarray:
        """Project encoder feature vector `[d_in]` or `[1, d_in]` -> `[k_slots, 2304]` float32."""
        z2 = np.asarray(z, dtype=np.float32).reshape(1, -1)
        if z2.shape[1] != self.w.shape[0]:
            raise ValueError(f"RidgeHead {self.name!r}: feature dim {z2.shape[1]} != {self.w.shape[0]}")
        zn = (z2 - self.z_mean) / self.z_std
        pred = (zn @ self.w + self.h_mean).reshape(self.k_slots, D_MODEL)
        rms = float(np.sqrt(np.mean(pred ** 2))) + 1e-8
        return (pred * (self.target_rms / rms)).astype(np.float32)


class SensoryAudioEngine:
    """Lazy-loading frozen audio encoder + mounted `.fokpkg` `ridge_l5.npz` projector.

    Zero RAM or startup cost until a request actually includes an `input_audio` part.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._heads: dict[str, RidgeHead] = {}       # mode/name -> RidgeHead
        self._encoders: dict[str, tuple[Any, Any]] = {}  # encoder_id -> (feature_extractor, model)

    @property
    def mounted_heads(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "name": h.name,
                    "encoder_id": h.encoder_id,
                    "encoder_kind": h.encoder_kind,
                    "k_slots": h.k_slots,
                    "inject_layer": h.inject_layer,
                    "d_in": int(h.w.shape[0]),
                }
                for h in self._heads.values()
            ]

    def load_ridge_npz_bytes(self, name: str, raw_bytes: bytes) -> dict[str, Any]:
        """Load one or more Ridge heads from a verified `.fokpkg` v2 `ridge_l5.npz` payload."""
        z = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        loaded: list[str] = []
        with self._lock:
            # Support multi-head bundles (e.g., `ast_env__*` + `wavlm_sideband__*`) or single-head
            prefixes = sorted({k.split("__", 1)[0] for k in z.files if "__w" in k})
            if not prefixes and "w" in z.files:
                prefixes = [""]
            for pref in prefixes:
                p = f"{pref}__" if pref else ""
                head_name = f"{name}:{pref}" if pref else name
                enc_id = str(z[f"{p}encoder_id"].item()) if f"{p}encoder_id" in z.files else "MIT/ast-finetuned-audioset-10-10-0.4593"
                enc_kind = str(z[f"{p}encoder_kind"].item()) if f"{p}encoder_kind" in z.files else (
                    "wavlm" if "wavlm" in enc_id.lower() else ("whisper" if "whisper" in enc_id.lower() else "ast")
                )
                k_slots = int(z[f"{p}k_slots"].item()) if f"{p}k_slots" in z.files else 4
                inject_layer = int(z[f"{p}inject_layer"].item()) if f"{p}inject_layer" in z.files else 5
                target_rms = float(z[f"{p}target_rms"].item()) if f"{p}target_rms" in z.files else 6.0
                head = RidgeHead(
                    name=head_name,
                    encoder_id=enc_id,
                    encoder_kind=enc_kind,
                    k_slots=k_slots,
                    inject_layer=inject_layer,
                    w=np.asarray(z[f"{p}w"], dtype=np.float32),
                    z_mean=np.asarray(z[f"{p}z_mean"], dtype=np.float32).reshape(1, -1),
                    z_std=np.asarray(z[f"{p}z_std"], dtype=np.float32).reshape(1, -1),
                    h_mean=np.asarray(z[f"{p}h_mean"], dtype=np.float32).reshape(1, -1),
                    target_rms=target_rms,
                )
                self._heads[head_name] = head
                loaded.append(head_name)
        LOG.info("Mounted sensory audio ridge cartridge %s -> heads=%s", name, loaded)
        return {"status": "mounted", "name": name, "heads": loaded}

    def unmount_cartridge(self, name: str) -> dict[str, Any]:
        removed = []
        with self._lock:
            for k in [k for k in self._heads if k == name or k.startswith(f"{name}:")]:
                self._heads.pop(k, None)
                removed.append(k)
        return {"status": "unmounted" if removed else "not_mounted", "name": name, "removed": removed}

    def select_head(self, preference: str | None = None) -> RidgeHead | None:
        with self._lock:
            if not self._heads:
                return None
            if preference:
                pref_l = preference.strip().lower()
                for k, h in self._heads.items():
                    if pref_l in k.lower() or pref_l == h.encoder_kind:
                        return h
            return next(iter(self._heads.values()))

    def _get_encoder(self, encoder_id: str) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        device = "cpu"  # Safe default (zero ROCm/Loom GPU contention, ~50-150ms per single clip!)
        with self._lock:
            cached = self._encoders.get(encoder_id)
            if cached is not None:
                return cached[0], cached[1], device
        fe = AutoFeatureExtractor.from_pretrained(encoder_id)
        mdl = AutoModel.from_pretrained(encoder_id, output_hidden_states=True).to(device).eval()
        with self._lock:
            self._encoders[encoder_id] = (fe, mdl)
        return fe, mdl, device

    def encode_and_project(self, wav_16k: np.ndarray, *, preference: str | None = None) -> tuple[RidgeHead, np.ndarray]:
        """Run frozen audio encoder on 16 kHz mono float32 waveform and project to `[K, 2304]` L5 states."""
        import torch

        head = self.select_head(preference)
        if head is None:
            raise RuntimeError("No sensory_audio cartridge is mounted (mount an audio .fokpkg first).")
        fe, mdl, device = self._get_encoder(head.encoder_id)
        with torch.no_grad():
            inp = fe([wav_16k], sampling_rate=16000, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            out = mdl(**inp)
            if head.encoder_kind == "ast":
                hs = out.last_hidden_state
                z = torch.cat([hs[:, 0, :], hs[:, 1:, :].mean(dim=1)], dim=-1).float().cpu().numpy()[0]
            elif head.encoder_kind == "wavlm":
                hs = out.hidden_states
                z = torch.cat([
                    hs[6].mean(dim=1),
                    hs[9].mean(dim=1),
                    hs[12].mean(dim=1),
                    hs[12].std(dim=1),
                ], dim=-1).float().cpu().numpy()[0]
            else:
                z = out.last_hidden_state.mean(dim=1).float().cpu().numpy()[0]
        return head, head.project(z)


def has_input_audio(messages: list[dict[str, Any]]) -> bool:
    """Fast check whether any OpenAI chat message contains an `input_audio` content part."""
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    return True
    return False


def decode_input_audio_part(part: dict[str, Any]) -> np.ndarray:
    """Decode an OpenAI `{"type": "input_audio", "input_audio": {"data": "<b64>", "format": "wav"}}` part."""
    ia = part.get("input_audio") or {}
    fmt = str(ia.get("format") or "wav").strip().lower()
    if fmt not in ("wav", "pcm16"):
        raise ValueError(f"Unsupported input_audio format {fmt!r} (supported: 'wav')")
    b64 = str(ia.get("data") or "").strip()
    if not b64:
        raise ValueError("input_audio.data is empty")
    raw = base64.b64decode(b64)
    if fmt == "pcm16":
        return (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0).copy()
    return decode_wav_bytes_16k(raw)
