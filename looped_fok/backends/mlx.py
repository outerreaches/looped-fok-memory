"""
Native Apple Silicon MLX Backend (`looped_fok.backends.mlx`).

Implements `FOKBackend` directly in-process on macOS Apple Silicon using `mlx` and
`mlx-lm` (`inkling2` looped MoE model), loading our exact Hugging Face `.gguf` FOK
sidecars straight into `mx.array` with zero weight conversion:

  1. Pass-0 Tap (`span_last` after physical layers 11 & 17): evaluates linear
     Read-FOK, Write-FOK, 5-way Category, and optional Stage H Skill probes on
     raw unnormalized `[h11; h17]` (`4608` f32) — matching Loom `llm.loom` bit-for-bit.
  2. Prefill-Only Priming (`span_last` only): if Pass-0 Read-FOK fires, adds
     `+alpha * v_oracle` to raw `[h11; h17]` BEFORE `unweighted_rms_norm` into
     the loop message bank on Pass `0->1` and Pass `1->2`.
  3. System-2 Coda Reader (`span_last` only): evaluates the 64-unit SiLU MLP
     on `[l_out-41; l_out-47; result_norm]` (`6912` f32) to verify Read-FOK.
  4. Post-Coda SwiGLU Residual Cartridge (`Slot 0..3`): applies
     `h += scale * W_down(SiLU(W_gate(h)) * W_up(h))` right before `lm_head`.

Apple Silicon Advantages:
  - **Zero-Replay Skill Dispatch:** On `(0, 0)` turns where Pass-0 selects a skill
    slot (`Rust` / `Three.js` / `Z3`), the SwiGLU adapter is applied in-pass before
    `lm_head` on `<|message_model|>` and kept active through decode (`0 ms` replay!).
  - **Instant Prefix KV-Cache Snapshot:** Prefills the prompt up to `<|end_message|>`,
    snapshots the immutable MLX `CacheList` (`KVCache`/`RotatingKVCache`/`ArraysCache`),
    and reuses it on memory replays so only the short `[Relevant user memories...]`
    prefix is prefilled (`<1 ms` snapshot restore!).
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ..manifest import BankManifest, SkillSlotSpec
from ..store import CATEGORY_LIST
from .base import (
    BackendCapabilities,
    ByteLineStream,
    FOKBackend,
    FOKSignal,
    ProbeStreamResult,
)

LOG = logging.getLogger("looped_fok.backends.mlx")

PF_MM = "<|message_model|>"
TOK_THINK = "<|content_thinking|>"
TOK_TEXT = "<|content_text|>"
TOK_TOOL = "<|content_invoke_tool_json|>"
TOK_END_MSG = "<|end_message|>"
TOK_EOS = "<|content_model_end_sampling|>"


def _require_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx_lm
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
        from mlx_lm.models.inkling2.layers import unweighted_rms_norm
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:
        raise RuntimeError(
            "MLXBackend requires Apple Silicon with `mlx`, `mlx-lm` (with inkling2 support), and `gguf`. "
            "Install with: pip install mlx gguf 'git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head'"
        ) from exc
    return mx, nn, mlx_lm, ArraysCache, CacheList, KVCache, RotatingKVCache, unweighted_rms_norm, make_sampler


def _load_gguf_tensors(path: str | Path) -> dict[str, np.ndarray]:
    try:
        import gguf
    except ImportError as exc:
        raise RuntimeError("Loading `.gguf` FOK sidecars requires `gguf` (`pip install gguf`).") from exc
    r = gguf.GGUFReader(str(Path(path).expanduser()))
    return {t.name: np.asarray(t.data, dtype=np.float32).copy() for t in r.tensors}


@dataclass
class FOKSidecarTensors:
    """Loaded FOK bank + multi-slot Post-Coda SwiGLU tensors resident on Apple Silicon GPU (`mx.array`)."""

    probe_w: Any            # (8, 4608) f32
    probe_b: Any            # (8,) f32
    vecs: Any               # (16, 4608) f32
    r_w1: Any               # (192, 6912) f32
    r_b1: Any               # (192,) f32
    r_w2: Any               # (192,) f32
    r_b2: Any               # (3,) f32
    r_lw: Any               # (3, 6912) f32
    r_lb: Any               # (3,) f32
    ad_wg: Any | None       # (S, H, 2304) f32 (or None)
    ad_wu: Any | None       # (S, H, 2304) f32 (or None)
    ad_wd: Any | None       # (S, 2304, H) f32 (or None)
    skill_probe_w: Any | None  # (K, 4608) f32 (or None)
    skill_probe_b: Any | None  # (K,) f32 (or None)
    ad_g_w: Any | None = None  # (S, 2304) f32 optional per-token gate weights
    ad_g_b: Any | None = None  # (S,) f32 optional per-token gate biases
    num_slots: int = 0
    adapter_hidden: int = 0

    @classmethod
    def load(
        cls,
        bank_path: str | Path,
        adapter_path: str | Path | None = None,
        *,
        dtype: Any | None = None,
    ) -> "FOKSidecarTensors":
        mx = _require_mlx()[0]
        bt = _load_gguf_tensors(bank_path)
        ad_wg = ad_wu = ad_wd = sp_w = sp_b = ad_g_w = ad_g_b = None
        num_slots = 0
        ad_h = 0

        if adapter_path is not None:
            at = _load_gguf_tensors(adapter_path)
            wg = at["fok.ad_wg"]
            wu = at["fok.ad_wu"]
            wd = at["fok.ad_wd"]
            if wg.ndim == 2:
                # Single-slot adapter (H, 2304) -> promote to (1, H, 2304)
                wg = wg[None, :, :]
                wu = wu[None, :, :]
                wd = wd[None, :, :]
            num_slots, ad_h, _ = wg.shape
            ad_dtype = dtype if dtype is not None else mx.float32
            ad_wg = mx.array(wg, dtype=ad_dtype)
            ad_wu = mx.array(wu, dtype=ad_dtype)
            ad_wd = mx.array(wd, dtype=ad_dtype)
            if "fok.skill_probe_w" in at and "fok.skill_probe_b" in at:
                sp_w = mx.array(at["fok.skill_probe_w"], dtype=mx.float32)
                sp_b = mx.array(at["fok.skill_probe_b"], dtype=mx.float32)
            if "fok.ad_g_w" in at and "fok.ad_g_b" in at:
                ad_g_w = mx.array(at["fok.ad_g_w"], dtype=mx.float32)
                ad_g_b = mx.array(at["fok.ad_g_b"], dtype=mx.float32)

        obj = cls(
            probe_w=mx.array(bt["fok.probe_w"], dtype=mx.float32),
            probe_b=mx.array(bt["fok.probe_b"], dtype=mx.float32),
            vecs=mx.array(bt["fok.vecs"], dtype=mx.float32),
            r_w1=mx.array(bt["fok.r_w1"], dtype=mx.float32),
            r_b1=mx.array(bt["fok.r_b1"], dtype=mx.float32),
            r_w2=mx.array(bt["fok.r_w2"], dtype=mx.float32),
            r_b2=mx.array(bt["fok.r_b2"], dtype=mx.float32),
            r_lw=mx.array(bt["fok.r_lw"], dtype=mx.float32),
            r_lb=mx.array(bt["fok.r_lb"], dtype=mx.float32),
            ad_wg=ad_wg,
            ad_wu=ad_wu,
            ad_wd=ad_wd,
            skill_probe_w=sp_w,
            skill_probe_b=sp_b,
            ad_g_w=ad_g_w,
            ad_g_b=ad_g_b,
            num_slots=num_slots,
            adapter_hidden=ad_h,
        )
        # Materialize sidecar tensors onto unified GPU memory immediately
        arrs = [obj.probe_w, obj.probe_b, obj.vecs, obj.r_w1, obj.r_b1, obj.r_w2, obj.r_b2, obj.r_lw, obj.r_lb]
        for a in (obj.ad_wg, obj.ad_wu, obj.ad_wd, obj.skill_probe_w, obj.skill_probe_b, obj.ad_g_w, obj.ad_g_b):
            if a is not None:
                arrs.append(a)
        mx.eval(*arrs)
        return obj


def _clone_cache_list(cache: list[Any]) -> list[Any]:
    """O(1) shallow snapshot of MLX `CacheList` (arrays are functional/copy-on-write; Python lists copied)."""
    _, _, _, ArraysCache, CacheList, KVCache, RotatingKVCache, _, _ = _require_mlx()
    cloned: list[Any] = []
    for cl in cache:
        if isinstance(cl, CacheList):
            sub_copies = []
            for sub in cl.caches:
                if isinstance(sub, RotatingKVCache):
                    nc = RotatingKVCache(max_size=sub.max_size, keep=sub.keep)
                    nc.keys = sub.keys
                    nc.values = sub.values
                    nc.offset = sub.offset
                    nc._idx = sub._idx
                    sub_copies.append(nc)
                elif isinstance(sub, KVCache):
                    nc = KVCache()
                    nc.keys = sub.keys
                    nc.values = sub.values
                    nc.offset = sub.offset
                    sub_copies.append(nc)
                elif isinstance(sub, ArraysCache):
                    nc = ArraysCache(len(sub.cache))
                    nc.cache = list(sub.cache)
                    nc.left_padding = sub.left_padding
                    nc.lengths = sub.lengths
                    sub_copies.append(nc)
                else:
                    raise TypeError(f"Unsupported cache leaf type: {type(sub).__name__}")
            cloned.append(CacheList(*sub_copies))
        else:
            raise TypeError(f"Unsupported cache entry type: {type(cl).__name__}")
    return cloned


def _canonicalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Inkling 2's chat_template.jinja expects tool call `arguments` as parsed dicts, not JSON strings."""
    out: list[dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            tcs = []
            for tc in nm["tool_calls"]:
                ntc = dict(tc)
                fn = dict(ntc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"raw": parsed}
                    except Exception:
                        fn["arguments"] = {"raw": args}
                elif args is None:
                    fn["arguments"] = {}
                ntc["function"] = fn
                tcs.append(ntc)
            nm["tool_calls"] = tcs
        out.append(nm)
    return out


DEFAULT_MLX_MAX_TOKENS = 32768


def _resolve_max_tokens(payload: dict[str, Any], default: int = DEFAULT_MLX_MAX_TOKENS) -> int:
    """Resolve OpenAI `max_tokens` / `max_completion_tokens` without silently capping CoT at 1024."""
    val = payload.get("max_tokens")
    if val is None:
        val = payload.get("max_completion_tokens")
    try:
        n = int(val) if val is not None else 0
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else int(default)


def _infer_initial_parser_mode(fok_prefill: str | None) -> str:
    """Determine initial MLX token parser mode from the last content delimiter in `fok_prefill`."""
    if not fok_prefill:
        return "header"
    pos_think = fok_prefill.rfind(TOK_THINK)
    pos_text = fok_prefill.rfind(TOK_TEXT)
    pos_tool = fok_prefill.rfind(TOK_TOOL)
    pos_end = fok_prefill.rfind(TOK_END_MSG)
    best_pos = max(pos_think, pos_text, pos_tool, pos_end)
    if best_pos < 0 or best_pos == pos_end:
        return "header"
    if best_pos == pos_text:
        return "text"
    if best_pos == pos_tool:
        return "tool"
    return "thinking"


class _MLXGenerationStream(ByteLineStream):
    """Streaming SSE generator backed by MLX GPU decode with exact token-ID state machine and immediate cancellation."""

    def __init__(
        self,
        backend: "MLXBackend",
        *,
        first_logits: Any,
        cache: list[Any],
        model_name: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_strings: list[str] | None,
        adapter_slot: int | None,
        adapter_scale: float,
        initial_parser_mode: str,
        prompt_tokens_count: int,
        adapter_layers: list[tuple[int, float]] | None = None,
    ) -> None:
        self._backend = backend
        self._first_logits = first_logits
        self._cache = cache
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._stop_strings = list(stop_strings or [])
        self._adapter_slot = adapter_slot
        self._adapter_scale = adapter_scale
        self._adapter_layers = list(adapter_layers) if adapter_layers is not None else (
            [(adapter_slot, adapter_scale)] if (adapter_slot is not None and adapter_scale > 0.0) else []
        )
        self._mode = initial_parser_mode  # "header" | "thinking" | "text" | "tool"
        self._prompt_tokens_count = prompt_tokens_count
        self._closed = False
        self._cid = f"chatcmpl-mlx-{uuid.uuid4().hex[:12]}"
        self._created = int(time.time())
        self._gen = self._iterate()

    def _sse_chunk(self, delta: dict[str, Any], finish_reason: str | None = None, usage: dict[str, int] | None = None) -> bytes:
        obj: dict[str, Any] = {
            "id": self._cid,
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self._model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            obj["usage"] = usage
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

    def _iterate(self) -> Iterator[bytes]:
        mx, _, _, _, _, _, _, _, make_sampler = _require_mlx()
        sampler = make_sampler(temp=self._temperature, top_p=self._top_p)
        tok_wrap = self._backend.tokenizer
        detok = tok_wrap.detokenizer
        detok.reset()

        ids = self._backend._special_ids
        id_mm = ids[PF_MM]
        id_think = ids[TOK_THINK]
        id_text = ids[TOK_TEXT]
        id_tool = ids[TOK_TOOL]
        id_end_msg = ids[TOK_END_MSG]
        eos_ids = set(getattr(tok_wrap, "eos_token_ids", set()) or {200006})
        eos_ids.add(ids[TOK_EOS])

        logits = self._first_logits
        n_gen = 0
        finish_reason = "stop"
        acc_content = ""
        tool_buf = ""
        tool_idx = 0
        emitted_tool_call = False
        mode = self._mode

        def _flush_detok_piece() -> bytes | None:
            nonlocal acc_content, tool_buf
            detok.finalize()
            tail = detok.last_segment
            detok.reset()
            if not tail:
                return None
            if mode == "thinking":
                return self._sse_chunk({"reasoning_content": tail})
            if mode == "text":
                acc_content += tail
                return self._sse_chunk({"content": tail})
            if mode == "tool":
                tool_buf += tail
            return None

        with self._backend._gpu_lock:
            while not self._closed and n_gen < self._max_tokens:
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                y = sampler(logprobs)
                mx.eval(y)
                tok_id = int(y.item())
                n_gen += 1

                if tok_id in eos_ids:
                    break

                if tok_id == id_think:
                    chunk = _flush_detok_piece()
                    if chunk:
                        yield chunk
                    mode = "thinking"
                elif tok_id == id_text:
                    chunk = _flush_detok_piece()
                    if chunk:
                        yield chunk
                    mode = "text"
                elif tok_id == id_tool:
                    chunk = _flush_detok_piece()
                    if chunk:
                        yield chunk
                    mode = "tool"
                    tool_buf = ""
                elif tok_id == id_end_msg:
                    chunk = _flush_detok_piece()
                    if chunk:
                        yield chunk
                    if mode == "tool":
                        raw_tc = tool_buf.strip()
                        tool_buf = ""
                        if raw_tc:
                            try:
                                obj = json.loads(raw_tc)
                                name = str(obj.get("name", ""))
                                args = obj.get("args", obj.get("arguments", {}))
                                args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                                yield self._sse_chunk({
                                    "tool_calls": [{
                                        "index": tool_idx,
                                        "id": f"call_{uuid.uuid4().hex[:12]}",
                                        "type": "function",
                                        "function": {"name": name, "arguments": args_str},
                                    }]
                                })
                                tool_idx += 1
                                emitted_tool_call = True
                            except Exception:
                                yield self._sse_chunk({"content": raw_tc})
                    mode = "header"
                elif tok_id == id_mm:
                    chunk = _flush_detok_piece()
                    if chunk:
                        yield chunk
                    mode = "header"
                elif mode in ("thinking", "text", "tool"):
                    detok.add_token(tok_id)
                    piece = detok.last_segment
                    if piece:
                        if mode == "thinking":
                            yield self._sse_chunk({"reasoning_content": piece})
                        elif mode == "text":
                            acc_content += piece
                            yield self._sse_chunk({"content": piece})
                            if self._stop_strings and any(s in acc_content for s in self._stop_strings):
                                finish_reason = "stop"
                                self._closed = True
                                break
                        elif mode == "tool":
                            tool_buf += piece
                # else mode == "header": ignore inter-block header tokens (e.g., tool name before TOK_TOOL)

                if self._closed or n_gen >= self._max_tokens:
                    if n_gen >= self._max_tokens:
                        finish_reason = "length"
                    break

                next_in = mx.array([[tok_id]], dtype=mx.int32)
                logits = self._backend._forward_logits(
                    next_in,
                    self._cache,
                    adapter_slot=self._adapter_slot,
                    adapter_scale=self._adapter_scale,
                    adapter_layers=self._adapter_layers,
                )
            mx.clear_cache()

        # GPU lock is now released BEFORE yielding final summary and `[DONE]`!
        if not self._closed:
            chunk = _flush_detok_piece()
            if chunk:
                yield chunk
            if emitted_tool_call and finish_reason == "stop":
                finish_reason = "tool_calls"
            usage = {
                "prompt_tokens": self._prompt_tokens_count,
                "completion_tokens": n_gen,
                "total_tokens": self._prompt_tokens_count + n_gen,
            }
            yield self._sse_chunk({}, finish_reason=finish_reason, usage=usage)
            yield b"data: [DONE]\n\n"

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        try:
            return next(self._gen)
        except StopIteration:
            self.close()
            raise

    def close(self) -> None:
        self._closed = True
        try:
            self._gen.close()
        except Exception:
            pass


class MLXBackend(FOKBackend):
    """In-process Apple Silicon MLX backend for Inkling 2 Mini + Looped FOK + Multi-Slot Cartridges."""

    def __init__(
        self,
        model_path: str = "mlx-community/Inkling-2-Mini-4bit",
        fok_bank_path: str | Path | None = None,
        fok_adapter_path: str | Path | None = None,
        *,
        alpha: float = 0.35,
        reader: str = "mlp",
        prefill_step_size: int = 2048,
        model_name: str | None = None,
        **_ignored: Any,
    ) -> None:
        mx, _, mlx_lm, _, _, _, _, _, _ = _require_mlx()
        self.model_path = str(model_path)
        self.model_name = model_name or self.model_path
        self.alpha = float(alpha)
        self.reader = reader
        self.prefill_step_size = int(prefill_step_size)
        self._gpu_lock = threading.RLock()

        t0 = time.perf_counter()
        LOG.info("Loading MLX Inkling 2 Mini model from %s ...", self.model_path)
        self.model, self.tokenizer = mlx_lm.load(self.model_path)
        if getattr(self.model.model.language_model.args, "loop_config", None) is None:
            raise ValueError(f"Model {self.model_path!r} does not have `loop_config` (not an inkling2_loop model).")

        self.sidecars: FOKSidecarTensors | None = None
        if fok_bank_path is not None:
            self.sidecars = FOKSidecarTensors.load(fok_bank_path, fok_adapter_path)
            LOG.info(
                "Loaded FOK sidecars onto Apple Silicon GPU (slots=%d, h=%d, skill_probes=%s)",
                self.sidecars.num_slots,
                self.sidecars.adapter_hidden,
                self.sidecars.skill_probe_w is not None,
            )

        # Single-entry snapshotted prefix cache right before PF_MM for instant memory replay
        self._cached_prefix_ids: tuple[int, ...] | None = None
        self._cached_prefix_state: list[Any] | None = None

        # Pre-encode special Inkling 2 delimiter token IDs cleanly from tokenizer
        self._special_ids: dict[str, int] = {}
        for tok_str, fallback in (
            (PF_MM, 200001),
            (TOK_THINK, 200008),
            (TOK_TEXT, 200004),
            (TOK_TOOL, 200049),
            (TOK_END_MSG, 200010),
            (TOK_EOS, 200006),
        ):
            enc = self._encode_raw(tok_str)
            self._special_ids[tok_str] = enc[0] if len(enc) == 1 else fallback
        self._pf_mm_ids: list[int] = [self._special_ids[PF_MM]]
        LOG.info("MLXBackend ready in %.2f s (device=%s, special_ids=%s)", time.perf_counter() - t0, mx.default_device(), self._special_ids)

    def _encode_raw(self, text: str) -> list[int]:
        raw_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        return list(raw_tok.encode(text, add_special_tokens=False))

    def _render_prompt_ids(self, payload: dict[str, Any]) -> list[int]:
        raw_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        msgs = _canonicalize_messages_for_template(payload.get("messages") or [])
        tpl_kwargs: dict[str, Any] = dict(payload.get("chat_template_kwargs") or {})
        if payload.get("reasoning_effort") is not None:
            tpl_kwargs.setdefault("reasoning_effort", payload["reasoning_effort"])
        if payload.get("tools"):
            tpl_kwargs["tools"] = payload["tools"]
        prompt_str = raw_tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
            **tpl_kwargs,
        )
        return list(raw_tok.encode(prompt_str, add_special_tokens=False))

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="mlx",
            supports_native_skill_activation=True,
            supports_sentinel_protocol=False,
            supports_multimodal=True,
            supports_prefix_cache=True,
            supports_hot_swap=bool(self.sidecars is not None),
            extra={
                "model_path": self.model_path,
                "slots": self.sidecars.num_slots if self.sidecars else 0,
                "max_slots": 32,
                "num_probe_channels": int(self.sidecars.skill_probe_w.shape[0]) if (self.sidecars and self.sidecars.skill_probe_w is not None) else 0,
                "supports_layering": True,
                "supports_probe_bus": True,
                "supports_l5_patch": True,
                "skill_probes": bool(self.sidecars and self.sidecars.skill_probe_w is not None),
            },
        )

    def hot_swap_slot(
        self,
        slot: int,
        *,
        name: str,
        wg: Any,
        wu: Any,
        wd: Any,
        probe_w: Any | None = None,
        probe_b: float | None = None,
        scale: float = 1.0,
        tok_gate_w: Any | None = None,
        tok_gate_b: float | None = None,
    ) -> dict[str, Any]:
        """Hot-swap a Post-Coda SwiGLU cartridge & Pass-0 probe directly in unified Metal GPU RAM (<15ms)."""
        mx = _require_mlx()[0]
        if self.sidecars is None:
            raise RuntimeError("MLXBackend has no FOK sidecars loaded; pass --fok-bank to enable hot-swap.")
        if slot < 1 or slot >= 32:
            raise ValueError(f"MLX hot-swap slot must be in 1..31, got {slot}")

        wg_np = np.asarray(wg, dtype=np.float32)
        wu_np = np.asarray(wu, dtype=np.float32)
        wd_np = np.asarray(wd, dtype=np.float32)
        h = int(wg_np.shape[0])

        t0 = time.perf_counter()
        with self._gpu_lock:
            sc = self.sidecars
            cur_slots = sc.num_slots
            cur_h = sc.adapter_hidden or h
            if h != cur_h:
                raise ValueError(f"Adapter hidden dim {h} != active bank hidden dim {cur_h}")
            new_slots = max(cur_slots, slot + 1)

            if sc.ad_wg is None:
                bank_wg = np.zeros((new_slots, cur_h, 2304), dtype=np.float32)
                bank_wu = np.zeros((new_slots, cur_h, 2304), dtype=np.float32)
                bank_wd = np.zeros((new_slots, 2304, cur_h), dtype=np.float32)
            else:
                old_wg = np.array(sc.ad_wg, dtype=np.float32)
                old_wu = np.array(sc.ad_wu, dtype=np.float32)
                old_wd = np.array(sc.ad_wd, dtype=np.float32)
                if new_slots > cur_slots:
                    bank_wg = np.zeros((new_slots, cur_h, 2304), dtype=np.float32)
                    bank_wu = np.zeros((new_slots, cur_h, 2304), dtype=np.float32)
                    bank_wd = np.zeros((new_slots, 2304, cur_h), dtype=np.float32)
                    bank_wg[:cur_slots] = old_wg
                    bank_wu[:cur_slots] = old_wu
                    bank_wd[:cur_slots] = old_wd
                else:
                    bank_wg, bank_wu, bank_wd = old_wg, old_wu, old_wd

            bank_wg[slot] = wg_np
            bank_wu[slot] = wu_np
            bank_wd[slot] = wd_np
            sc.ad_wg = mx.array(bank_wg, dtype=mx.float32)
            sc.ad_wu = mx.array(bank_wu, dtype=mx.float32)
            sc.ad_wd = mx.array(bank_wd, dtype=mx.float32)
            sc.num_slots = new_slots
            sc.adapter_hidden = cur_h

            # Update Pass-0 skill probes (indexed by slot - 1)
            k_needed = new_slots - 1
            if sc.skill_probe_w is None or sc.skill_probe_b is None:
                pw_all = np.zeros((k_needed, 4608), dtype=np.float32)
                pb_all = np.full((k_needed,), -10.0, dtype=np.float32)
            else:
                old_pw = np.array(sc.skill_probe_w, dtype=np.float32)
                old_pb = np.array(sc.skill_probe_b, dtype=np.float32)
                if k_needed > old_pw.shape[0]:
                    pw_all = np.zeros((k_needed, 4608), dtype=np.float32)
                    pb_all = np.full((k_needed,), -10.0, dtype=np.float32)
                    pw_all[: old_pw.shape[0]] = old_pw
                    pb_all[: old_pb.shape[0]] = old_pb
                else:
                    pw_all, pb_all = old_pw, old_pb

            if probe_w is not None and probe_b is not None:
                pw_all[slot - 1] = np.asarray(probe_w, dtype=np.float32).reshape(4608)
                pb_all[slot - 1] = float(probe_b)
            else:
                pw_all[slot - 1] = 0.0
                pb_all[slot - 1] = -10.0

            sc.skill_probe_w = mx.array(pw_all, dtype=mx.float32)
            sc.skill_probe_b = mx.array(pb_all, dtype=mx.float32)

            # Update optional per-token logistic gate (default w=0, b=+10.0 -> g~=1.0 for legacy cartridges)
            if sc.ad_g_w is not None or (tok_gate_w is not None and tok_gate_b is not None):
                if sc.ad_g_w is None or sc.ad_g_b is None:
                    tg_w_all = np.zeros((new_slots, 2304), dtype=np.float32)
                    tg_b_all = np.full((new_slots,), 10.0, dtype=np.float32)
                else:
                    old_tgw = np.array(sc.ad_g_w, dtype=np.float32)
                    old_tgb = np.array(sc.ad_g_b, dtype=np.float32)
                    if new_slots > old_tgw.shape[0]:
                        tg_w_all = np.zeros((new_slots, 2304), dtype=np.float32)
                        tg_b_all = np.full((new_slots,), 10.0, dtype=np.float32)
                        tg_w_all[: old_tgw.shape[0]] = old_tgw
                        tg_b_all[: old_tgb.shape[0]] = old_tgb
                    else:
                        tg_w_all, tg_b_all = old_tgw, old_tgb
                if tok_gate_w is not None and tok_gate_b is not None:
                    tg_w_all[slot] = np.asarray(tok_gate_w, dtype=np.float32).reshape(2304)
                    tg_b_all[slot] = float(tok_gate_b)
                else:
                    tg_w_all[slot] = 0.0
                    tg_b_all[slot] = 10.0
                sc.ad_g_w = mx.array(tg_w_all, dtype=mx.float32)
                sc.ad_g_b = mx.array(tg_b_all, dtype=mx.float32)
                mx.eval(sc.ad_wg, sc.ad_wu, sc.ad_wd, sc.skill_probe_w, sc.skill_probe_b, sc.ad_g_w, sc.ad_g_b)
            else:
                mx.eval(sc.ad_wg, sc.ad_wu, sc.ad_wd, sc.skill_probe_w, sc.skill_probe_b)

        return {
            "mode": "mlx_in_memory",
            "slot": slot,
            "name": name,
            "num_slots": new_slots,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def clear_slots(self, slots: list[int]) -> dict[str, Any]:
        """Zero one or more non-memory GPU slots (1..31) and disarm their Pass-0 probes in Metal RAM (<10ms)."""
        mx = _require_mlx()[0]
        if self.sidecars is None:
            raise RuntimeError("MLXBackend has no FOK sidecars loaded; pass --fok-bank to enable hot-swap.")
        uniq_slots = sorted({int(s) for s in slots})
        if not uniq_slots:
            return {"mode": "mlx_noop", "cleared_slots": [], "elapsed_ms": 0.0}
        for s in uniq_slots:
            if s < 1 or s >= 32:
                raise ValueError(f"MLX clear slot must be in 1..31 (Slot 0 is Memory), got {s}")

        t0 = time.perf_counter()
        with self._gpu_lock:
            sc = self.sidecars
            if sc.ad_wg is None or sc.ad_wu is None or sc.ad_wd is None:
                return {"mode": "mlx_noop", "cleared_slots": [], "elapsed_ms": 0.0}
            bank_wg = np.array(sc.ad_wg, dtype=np.float32)
            bank_wu = np.array(sc.ad_wu, dtype=np.float32)
            bank_wd = np.array(sc.ad_wd, dtype=np.float32)
            pw_all = np.array(sc.skill_probe_w, dtype=np.float32) if sc.skill_probe_w is not None else None
            pb_all = np.array(sc.skill_probe_b, dtype=np.float32) if sc.skill_probe_b is not None else None
            tg_w_all = np.array(sc.ad_g_w, dtype=np.float32) if sc.ad_g_w is not None else None
            tg_b_all = np.array(sc.ad_g_b, dtype=np.float32) if sc.ad_g_b is not None else None

            cleared: list[int] = []
            for s in uniq_slots:
                if s < bank_wg.shape[0]:
                    bank_wg[s] = 0.0
                    bank_wu[s] = 0.0
                    bank_wd[s] = 0.0
                    cleared.append(s)
                if pw_all is not None and pb_all is not None and (s - 1) < pw_all.shape[0]:
                    pw_all[s - 1] = 0.0
                    pb_all[s - 1] = -10.0
                if tg_w_all is not None and tg_b_all is not None and s < tg_w_all.shape[0]:
                    tg_w_all[s] = 0.0
                    tg_b_all[s] = 10.0

            sc.ad_wg = mx.array(bank_wg, dtype=mx.float32)
            sc.ad_wu = mx.array(bank_wu, dtype=mx.float32)
            sc.ad_wd = mx.array(bank_wd, dtype=mx.float32)
            to_eval = [sc.ad_wg, sc.ad_wu, sc.ad_wd]
            if pw_all is not None and pb_all is not None:
                sc.skill_probe_w = mx.array(pw_all, dtype=mx.float32)
                sc.skill_probe_b = mx.array(pb_all, dtype=mx.float32)
                to_eval.extend([sc.skill_probe_w, sc.skill_probe_b])
            if tg_w_all is not None and tg_b_all is not None:
                sc.ad_g_w = mx.array(tg_w_all, dtype=mx.float32)
                sc.ad_g_b = mx.array(tg_b_all, dtype=mx.float32)
                to_eval.extend([sc.ad_g_w, sc.ad_g_b])
            mx.eval(*to_eval)

        return {
            "mode": "mlx_in_memory_clear",
            "cleared_slots": cleared,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        mx = _require_mlx()[0]
        return {
            "ok": True,
            "backend": "mlx",
            "device": str(mx.default_device()),
            "model_path": self.model_path,
            "slots": self.sidecars.num_slots if self.sidecars else 0,
            "active_memory_gb": round(mx.get_active_memory() / 1e9, 2),
        }

    def count_input_tokens(self, messages: list[dict[str, Any]]) -> int | None:
        """Return exact prompt token count (matching Loom's `/input_tokens` inclusive of `<|end_message|>`)."""
        try:
            return len(self._render_prompt_ids({"messages": messages}))
        except Exception as exc:
            LOG.debug("MLX count_input_tokens failed: %s", exc)
            return None

    def _apply_swiglu_layers(self, hidden_last: Any, layers: list[tuple[int, float]], *, norm_cap_ratio: float = 0.50) -> Any:
        """Apply 1..N parallel additive Post-Coda SwiGLU adapters with `norm_cap_ratio * ||h||` safety L2 guard."""
        mx, nn, _, _, _, _, _, _, _ = _require_mlx()
        if self.sidecars is None or self.sidecars.ad_wg is None or not layers:
            return hidden_last
        valid = [(int(sl), float(sc)) for sl, sc in layers if 0 <= int(sl) < self.sidecars.num_slots and float(sc) > 0.0]
        if not valid:
            return hidden_last
        orig_dtype = hidden_last.dtype
        x = hidden_last.astype(mx.float32)  # (B, 1, 2304)
        total_delta = None
        for slot, scale in valid:
            eff_scale: Any = float(scale)
            if self.sidecars.ad_g_w is not None and self.sidecars.ad_g_b is not None and slot < int(self.sidecars.ad_g_w.shape[0]):
                gw = self.sidecars.ad_g_w[slot]
                gb = self.sidecars.ad_g_b[slot]
                g_tok = mx.sigmoid(mx.sum(x * gw, axis=-1, keepdims=True) + gb)
                eff_scale = eff_scale * g_tok
            wg = self.sidecars.ad_wg[slot]
            wu = self.sidecars.ad_wu[slot]
            wd = self.sidecars.ad_wd[slot]
            d = eff_scale * ((nn.silu(x @ wg.T) * (x @ wu.T)) @ wd.T)
            total_delta = d if total_delta is None else (total_delta + d)
        if norm_cap_ratio > 0.0 and total_delta is not None:
            dh_norm = mx.sqrt(mx.sum(total_delta * total_delta, axis=-1, keepdims=True) + 1e-8)
            h_norm = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-8)
            max_dh = float(norm_cap_ratio) * h_norm
            guard = mx.minimum(mx.array(1.0, dtype=mx.float32), max_dh / dh_norm)
            total_delta = total_delta * guard
        return (x + total_delta).astype(orig_dtype)

    def _apply_swiglu_adapter(self, hidden_last: Any, slot: int, scale: float) -> Any:
        """Apply single Post-Coda SwiGLU residual adapter to `hidden_last` ([1, 1, 2304]) in float32."""
        return self._apply_swiglu_layers(hidden_last, [(slot, scale)])

    def _project_logits(self, hidden_last: Any) -> Any:
        mx = _require_mlx()[0]
        logits = self.model.lm_head(hidden_last)
        text = self.model.args.text
        softcap = text.final_logit_softcapping
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        return logits[:, -1, : text.unpadded_vocab_size]

    def _prefill_chunks(self, token_ids: list[int], cache: list[Any]) -> Any:
        """Prefill `token_ids` in bounded chunks and return last-token logits."""
        mx = _require_mlx()[0]
        if not token_ids:
            raise ValueError("Cannot prefill empty token list")
        step = self.prefill_step_size
        pos = 0
        n = len(token_ids)
        while pos + step < n:
            chunk = mx.array([token_ids[pos : pos + step]], dtype=mx.int32)
            _ = self.model.model.language_model(chunk, cache=cache)
            mx.eval([c.state for c in cache])
            pos += step
        tail = mx.array([token_ids[pos:]], dtype=mx.int32)
        h = self.model.model.language_model(tail, cache=cache)
        logits = self._project_logits(h[:, -1:, :])
        mx.eval(logits, [c.state for c in cache])
        return logits

    def _forward_logits(
        self,
        inputs: Any,
        cache: list[Any],
        *,
        adapter_slot: int | None = None,
        adapter_scale: float = 1.0,
        adapter_layers: list[tuple[int, float]] | None = None,
    ) -> Any:
        """Run one forward step with optional 1..N parallel Post-Coda SwiGLU adapters right before `lm_head`."""
        h = self.model.model.language_model(inputs, cache=cache)
        h_last = h[:, -1:, :]
        layers = adapter_layers if adapter_layers is not None else (
            [(adapter_slot, adapter_scale)] if (adapter_slot is not None and adapter_scale > 0.0) else []
        )
        if layers:
            h_last = self._apply_swiglu_layers(h_last, layers)
        return self._project_logits(h_last)

    def _forward_fok_probe_step(
        self,
        pf_mm_tokens: list[int],
        cache: list[Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> tuple[Any, FOKSignal, dict[str, Any]]:
        """Run exact 4-hook Inkling 2 looped forward pass on `pf_mm_tokens` (`<|message_model|>`).

        Returns `(logits, FOKSignal, diagnostics)`.
        """
        mx, nn, _, _, _, _, _, unweighted_rms_norm, _ = _require_mlx()
        t0 = time.perf_counter()
        lm = self.model.model.language_model
        inputs = mx.array([pf_mm_tokens], dtype=mx.int32)
        hidden_states = lm.embed(inputs)
        dtype = hidden_states.dtype

        conv_mask = cache[0][1].make_mask(hidden_states.shape[1]) if cache[0] is not None else None
        core = lm.args.loop_core
        caches = iter(cache)

        def _run_segment(layers, hs, bs, bank=None, capture_core: bool = False):
            h_mid_raw = None
            for i, layer in enumerate(layers):
                messages = None if bank is None else lm.message_input(bank, i)
                hs, bs = layer(hs, bs, cache=next(caches), conv_mask=conv_mask, messages=messages)
                if capture_core and i == 5:
                    # Physical layer 11 (`core.start + 5`): exact `l_out-11` / `l_out-41`!
                    h_mid_raw = hs
            return hs, bs, h_mid_raw

        # 1. Prelude (layers 0..5)
        prelude_h, prelude_bs, _ = _run_segment(lm.layers[: core.start], hidden_states, None)
        prelude = (prelude_h, prelude_bs)
        hidden_states, block_states = prelude

        sc = self.sidecars
        read_p0 = False
        did_write = False
        routed_cat: str | None = None
        chosen_skill: SkillSlotSpec | None = None
        chosen_style: SkillSlotSpec | None = None
        bus_hits: dict[int, float] = {}
        read_score = write_score = coda_score = 0.0
        skill_scores_list: list[float] = []
        v_oracle_11 = sc.vecs[1, :2304] if sc is not None else None
        v_oracle_17 = sc.vecs[1, 2304:] if sc is not None else None

        h11_p2_raw = None
        h17_p2_raw = None
        h11_prev_raw = None
        h17_prev_raw = None

        # 2. Three looped core passes (Pass 0, Pass 1, Pass 2)
        num_passes = lm.args.loop_config["num_passes"]
        for loop_pass in range(num_passes):
            bank = None
            if loop_pass > 0:
                if read_p0 and sc is not None and h11_prev_raw is not None and h17_prev_raw is not None:
                    # Exact Loom parity: inject +alpha * v_oracle into RAW [h11; h17] on span_last BEFORE unweighted_rms_norm!
                    h11_p = h11_prev_raw.astype(mx.float32)
                    h17_p = h17_prev_raw.astype(mx.float32)
                    a = self.alpha
                    if h11_p.shape[1] == 1:
                        h11_p = h11_p + a * v_oracle_11
                        h17_p = h17_p + a * v_oracle_17
                    else:
                        h11_p = mx.concatenate([h11_p[:, :-1, :], h11_p[:, -1:, :] + a * v_oracle_11], axis=1)
                        h17_p = mx.concatenate([h17_p[:, :-1, :], h17_p[:, -1:, :] + a * v_oracle_17], axis=1)
                    bank = (
                        unweighted_rms_norm(h11_p)[None],
                        unweighted_rms_norm(h17_p),
                    )
                else:
                    bank = (
                        block_states[prelude[1].shape[0] + 1 :],
                        unweighted_rms_norm(hidden_states.astype(mx.float32)),
                    )
                hidden_states, block_states = prelude

            hidden_states, block_states, h_mid_raw = _run_segment(
                lm.layers[core.start : core.stop], hidden_states, block_states, bank=bank, capture_core=True
            )
            h11_prev_raw = h_mid_raw
            h17_prev_raw = hidden_states

            if loop_pass == 0 and sc is not None:
                b0 = mx.concatenate(
                    [h_mid_raw[0, -1, :].astype(mx.float32), hidden_states[0, -1, :].astype(mx.float32)],
                    axis=0,
                )
                scores = b0 @ sc.probe_w.T + sc.probe_b  # (8,)
                sk_scores = (b0 @ sc.skill_probe_w.T + sc.skill_probe_b) if (enable_skill_gate and sc.skill_probe_w is not None) else None
                if sk_scores is not None:
                    mx.eval(scores, sk_scores)
                    skill_scores_list = [float(x) for x in sk_scores.tolist()]
                else:
                    mx.eval(scores)
                sc_list = [float(x) for x in scores.tolist()]
                read_score = sc_list[0]
                write_score = sc_list[1]
                cat_idx = int(np.argmax(sc_list[2:7]))
                routed_cat = CATEGORY_LIST[cat_idx]
                read_p0 = bool(has_memories and (read_score >= 0.0))
                did_write = bool(write_score >= 0.0)

                if skill_scores_list:
                    # Generalized Probe Bus hits (Rows 15..31)
                    for ch_idx in range(15, len(skill_scores_list)):
                        if skill_scores_list[ch_idx] >= 0.0:
                            bus_hits[ch_idx] = round(skill_scores_list[ch_idx], 4)

                    if not read_p0 and not did_write:
                        # Separate Domain (Rows 0..11 -> Slots 1..12) and Style (Rows 12..14 -> Slots 13..15)
                        dom_scores = skill_scores_list[: min(12, len(skill_scores_list))]
                        sty_scores = skill_scores_list[12 : min(15, len(skill_scores_list))] if len(skill_scores_list) > 12 else []
                        if dom_scores:
                            best_d = int(np.argmax(dom_scores))
                            if dom_scores[best_d] >= 0.0:
                                target_slot = best_d + 1
                                for sp in manifest.slots.values():
                                    if sp.slot == target_slot and sp.name != "memory":
                                        chosen_skill = sp
                                        break
                        if sty_scores:
                            best_s = int(np.argmax(sty_scores))
                            if sty_scores[best_s] >= 0.0:
                                target_slot = 12 + best_s + 1
                                for sp in manifest.slots.values():
                                    if sp.slot == target_slot and sp.name != "memory":
                                        chosen_style = sp
                                        break
                        if chosen_skill is None and chosen_style is not None:
                            chosen_skill, chosen_style = chosen_style, None

            if loop_pass == num_passes - 1:
                h11_p2_raw = h_mid_raw
                h17_p2_raw = hidden_states

        # 3. Coda (layers 18..23) -> final_input -> norm (`result_norm`)
        hidden_states, block_states, _ = _run_segment(lm.layers[core.stop :], hidden_states, block_states)
        normed_states = unweighted_rms_norm(hidden_states.astype(mx.float32))
        hidden_states = lm.final_input(block_states, normed_states)[..., 0, :]
        result_norm = lm.norm(hidden_states).astype(dtype)

        # 4. System-2 Coda Reader verification (when Pass-0 Read-FOK fired)
        did_read = False
        if read_p0 and sc is not None and h11_p2_raw is not None and h17_p2_raw is not None:
            coda_feat = mx.concatenate(
                [
                    h11_p2_raw[0, -1, :].astype(mx.float32),
                    h17_p2_raw[0, -1, :].astype(mx.float32),
                    result_norm[0, -1, :].astype(mx.float32),
                ],
                axis=0,
            )
            if self.reader == "lin":
                c_sc = mx.sum(coda_feat * sc.r_lw[0]) + sc.r_lb[0]
            else:
                h1 = nn.silu(coda_feat @ sc.r_w1[:64].T + sc.r_b1[:64])
                c_sc = mx.sum(h1 * sc.r_w2[:64]) + sc.r_b2[0]
            mx.eval(c_sc)
            coda_score = float(c_sc.item())
            did_read = coda_score >= 0.0

        # 5. Zero-replay Skill Cartridge (and optional parallel Style layer) activation right before lm_head!
        h_last = result_norm[:, -1:, :]
        skill_applied = False
        in_pass_layers: list[tuple[int, float]] = []
        if not did_read and not did_write and chosen_skill is not None:
            in_pass_layers.append((chosen_skill.slot, chosen_skill.scale))
            if chosen_style is not None and chosen_style.slot != chosen_skill.slot:
                in_pass_layers.append((chosen_style.slot, chosen_style.scale))
            h_last = self._apply_swiglu_layers(h_last, in_pass_layers)
            skill_applied = True

        logits = self._project_logits(h_last)
        mx.eval(logits, [c.state for c in cache])
        dt_ms = (time.perf_counter() - t0) * 1000.0

        sig = FOKSignal(
            did_read=did_read,
            did_write=did_write,
            routed_category=routed_cat if did_read else None,
            skill=chosen_skill if (not did_read and not did_write) else None,
            style_skill=chosen_style if (not did_read and not did_write) else None,
            skill_applied_in_pass=skill_applied,
            bus_hits=bus_hits,
            raw_token=None,
            latency_ms=dt_ms,
        )
        diag = {
            "read_score": round(read_score, 4),
            "write_score": round(write_score, 4),
            "read_p0": read_p0,
            "coda_score": round(coda_score, 4),
            "routed_cat_raw": routed_cat,
            "skill_scores": [round(x, 4) for x in skill_scores_list],
        }
        return logits, sig, diag

    def _prefill_l5_patched(self, token_ids: list[int], cache: list[Any], fok_l5_patch: str) -> Any:
        """Prefill `token_ids` while injecting continuous `fok_l5_patch` vectors right after Prelude (Layer 5)."""
        from ..sensory import unpack_l5_patch

        mx, _, _, _, _, _, _, unweighted_rms_norm, _ = _require_mlx()
        layer_sel, pos0, k0, pos1, k1, vecs = unpack_l5_patch(fok_l5_patch)
        lm = self.model.model.language_model
        inputs = mx.array([token_ids], dtype=mx.int32)
        hidden_states = lm.embed(inputs)
        dtype = hidden_states.dtype
        t_len = int(hidden_states.shape[1])
        conv_mask = cache[0][1].make_mask(t_len) if cache[0] is not None else None
        core = lm.args.loop_core
        caches = iter(cache)

        def _run_seg(layers, hs, bs, bank=None):
            for i, layer in enumerate(layers):
                messages = None if bank is None else lm.message_input(bank, i)
                hs, bs = layer(hs, bs, cache=next(caches), conv_mask=conv_mask, messages=messages)
            return hs, bs

        # 1. Prelude (layers 0..5)
        prelude_h, prelude_bs = _run_seg(lm.layers[: core.start], hidden_states, None)
        if layer_sel == 5 and t_len > 1:
            ph_np = np.array(prelude_h.astype(mx.float32), copy=True)  # [1, T, 2304]
            if k0 > 0 and 0 <= pos0 and pos0 + k0 <= t_len:
                ph_np[0, pos0 : pos0 + k0, :] = vecs[:k0]
            if k1 > 0 and 0 <= pos1 and pos1 + k1 <= t_len:
                ph_np[0, pos1 : pos1 + k1, :] = vecs[k0 : k0 + k1]
            prelude_h = mx.array(ph_np, dtype=dtype)
        prelude = (prelude_h, prelude_bs)
        hs, bs = prelude

        # 2. Three recurrent Core passes
        for lp in range(lm.args.loop_config["num_passes"]):
            bank = None
            if lp > 0:
                bank = (bs[prelude[1].shape[0] + 1 :], unweighted_rms_norm(hs.astype(mx.float32)))
                hs, bs = prelude
            hs, bs = _run_seg(lm.layers[core.start : core.stop], hs, bs, bank=bank)

        # 3. Coda (layers 18..23) + final norm
        hs, _ = _run_seg(lm.layers[core.stop :], hs, bs)
        hs = lm.norm(hs)
        mx.eval([c.state for c in cache])
        return self._project_logits(hs[:, -1:, :])

    def _prefill_with_snapshot(self, prefix_ids: list[int], fok_l5_patch: str | None = None) -> list[Any]:
        """Prefill `prefix_ids` (or reuse identical snapshotted prefix cache) and return a fresh mutable cache."""
        if fok_l5_patch:
            cache = self.model.make_cache()
            self._prefill_l5_patched(prefix_ids, cache, fok_l5_patch)
            return cache
        prefix_key = tuple(prefix_ids)
        if self._cached_prefix_ids == prefix_key and self._cached_prefix_state is not None:
            return _clone_cache_list(self._cached_prefix_state)
        cache = self.model.make_cache()
        self._prefill_chunks(prefix_ids, cache)
        self._cached_prefix_ids = prefix_key
        self._cached_prefix_state = _clone_cache_list(cache)
        return cache

    def open_passthrough(self, payload: dict[str, Any], *, ephemeral: bool = False) -> ByteLineStream:
        l5_patch = payload.get("fok_l5_patch")
        pf_raw = payload.get("fok_prefill")
        pf_ids = self._encode_raw(str(pf_raw)) if pf_raw else self._pf_mm_ids
        init_mode = _infer_initial_parser_mode(str(pf_raw)) if pf_raw else "header"
        with self._gpu_lock:
            prefix_ids = self._render_prompt_ids(payload)
            if ephemeral:
                full_ids = prefix_ids + pf_ids
                cache = self.model.make_cache()
                if l5_patch:
                    logits = self._prefill_l5_patched(full_ids, cache, str(l5_patch))
                else:
                    logits = self._prefill_chunks(full_ids, cache)
            else:
                cache = self._prefill_with_snapshot(prefix_ids, fok_l5_patch=str(l5_patch) if l5_patch else None)
                logits = self._prefill_chunks(pf_ids, cache)
            prompt_tokens_count = len(prefix_ids) + len(pf_ids)
        return _MLXGenerationStream(
            self,
            first_logits=logits,
            cache=cache,
            model_name=str(payload.get("model") or self.model_name),
            max_tokens=_resolve_max_tokens(payload),
            temperature=float(payload.get("temperature") if payload.get("temperature") is not None else 1.0),
            top_p=float(payload.get("top_p") if payload.get("top_p") is not None else 1.0),
            stop_strings=payload.get("stop") if isinstance(payload.get("stop"), list) else ([payload["stop"]] if isinstance(payload.get("stop"), str) else None),
            adapter_slot=None,
            adapter_scale=1.0,
            initial_parser_mode=init_mode,
            prompt_tokens_count=prompt_tokens_count,
        )

    def probe_turn(
        self,
        base_payload: dict[str, Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> ProbeStreamResult:
        with self._gpu_lock:
            t_total = time.perf_counter()
            prefix_ids = self._render_prompt_ids(base_payload)
            l5_patch = base_payload.get("fok_l5_patch")
            # 1. Prefill unsteered prompt up to `<|end_message|>` and snapshot cache!
            cache = self._prefill_with_snapshot(prefix_ids, fok_l5_patch=str(l5_patch) if l5_patch else None)
            # 2. Run 1-token `<|message_model|>` FOK Pass-0 + Coda + native Skill probe!
            logits, sig, diag = self._forward_fok_probe_step(
                self._pf_mm_ids,
                cache,
                has_memories=has_memories,
                enable_skill_gate=enable_skill_gate,
                manifest=manifest,
            )
            # If Pass-0 fired Read-FOK (injecting v_oracle) but System-2 Coda REJECTED it,
            # restore the clean prefix snapshot and re-run 1-token PF_MM unsteered for 100% bit-exactness!
            if diag["read_p0"] and not sig.did_read and not sig.did_write:
                cache = _clone_cache_list(self._cached_prefix_state)
                logits = self._prefill_chunks(self._pf_mm_ids, cache)
            sig.latency_ms = (time.perf_counter() - t_total) * 1000.0
            LOG.debug("MLX FOK probe diag: %s", diag)

        active_layers: list[tuple[int, float]] = []
        if sig.skill is not None and sig.skill_applied_in_pass:
            active_layers.append((sig.skill.slot, sig.skill.scale))
            if sig.style_skill is not None and sig.style_skill.slot != sig.skill.slot:
                active_layers.append((sig.style_skill.slot, sig.style_skill.scale))
        stream = _MLXGenerationStream(
            self,
            first_logits=logits,
            cache=cache,
            model_name=str(base_payload.get("model") or self.model_name),
            max_tokens=_resolve_max_tokens(base_payload),
            temperature=float(base_payload.get("temperature") if base_payload.get("temperature") is not None else 1.0),
            top_p=float(base_payload.get("top_p") if base_payload.get("top_p") is not None else 1.0),
            stop_strings=base_payload.get("stop") if isinstance(base_payload.get("stop"), list) else ([base_payload["stop"]] if isinstance(base_payload.get("stop"), str) else None),
            adapter_slot=sig.skill.slot if (sig.skill is not None and sig.skill_applied_in_pass) else None,
            adapter_scale=sig.skill.scale if (sig.skill is not None and sig.skill_applied_in_pass) else 1.0,
            adapter_layers=active_layers,
            initial_parser_mode="header",
            prompt_tokens_count=len(prefix_ids) + len(self._pf_mm_ids),
        )
        return ProbeStreamResult(signal=sig, prebuffered_sse=[], stream=stream)

    def open_adapter_replay(
        self,
        base_payload: dict[str, Any],
        *,
        slot: int,
        scale: float = 1.0,
        fok_prefill: str | None = None,
        slot_b: int | None = None,
        scale_b: float = 0.0,
        mem_scale: float = 0.0,
    ) -> ByteLineStream:
        layers: list[tuple[int, float]] = []
        if scale > 0.0:
            layers.append((int(slot), float(scale)))
        if slot_b is not None and scale_b > 0.0:
            layers.append((int(slot_b), float(scale_b)))
        if mem_scale > 0.0:
            layers.append((0, float(mem_scale)))
        with self._gpu_lock:
            prefix_ids = self._render_prompt_ids(base_payload)
            l5_patch = base_payload.get("fok_l5_patch")
            cache = self._prefill_with_snapshot(prefix_ids, fok_l5_patch=str(l5_patch) if l5_patch else None)
            suffix_text = fok_prefill if fok_prefill is not None else PF_MM
            suffix_ids = self._encode_raw(suffix_text)
            # Prefill suffix up to last-1 token cleanly, then last token with parallel Post-Coda SwiGLU layers!
            mx = _require_mlx()[0]
            if len(suffix_ids) > 1:
                self._prefill_chunks(suffix_ids[:-1], cache)
            last_in = mx.array([[suffix_ids[-1]]], dtype=mx.int32)
            logits = self._forward_logits(last_in, cache, adapter_slot=slot, adapter_scale=scale, adapter_layers=layers)
            mx.eval(logits, [c.state for c in cache])

        init_mode = _infer_initial_parser_mode(fok_prefill)
        return _MLXGenerationStream(
            self,
            first_logits=logits,
            cache=cache,
            model_name=str(base_payload.get("model") or self.model_name),
            max_tokens=_resolve_max_tokens(base_payload),
            temperature=float(base_payload.get("temperature") if base_payload.get("temperature") is not None else 1.0),
            top_p=float(base_payload.get("top_p") if base_payload.get("top_p") is not None else 1.0),
            stop_strings=base_payload.get("stop") if isinstance(base_payload.get("stop"), list) else ([base_payload["stop"]] if isinstance(base_payload.get("stop"), str) else None),
            adapter_slot=slot,
            adapter_scale=scale,
            adapter_layers=layers,
            initial_parser_mode=init_mode,
            prompt_tokens_count=len(prefix_ids) + len(suffix_ids),
        )

    def probe_bus(
        self,
        base_payload: dict[str, Any],
        *,
        channel: int | None = None,
        fok_prefill: str | None = None,
    ) -> dict[int, float]:
        """Run a KV-cached Probe Bus evaluation on Apple Silicon GPU (< 0.1 ms)."""
        if self.sidecars is None or self.sidecars.skill_probe_w is None:
            return {}
        with self._gpu_lock:
            prefix_ids = self._render_prompt_ids(base_payload)
            l5_patch = base_payload.get("fok_l5_patch")
            cache = self._prefill_with_snapshot(prefix_ids, fok_l5_patch=str(l5_patch) if l5_patch else None)
            probe_ids = self._encode_raw(fok_prefill) if fok_prefill is not None else self._pf_mm_ids
            if len(probe_ids) > 1:
                self._prefill_chunks(probe_ids[:-1], cache)
            _, _, diag = self._forward_fok_probe_step(
                probe_ids[-1:],
                cache,
                has_memories=False,
                enable_skill_gate=True,
                manifest=BankManifest.memory_only(),
            )
        scores = diag.get("skill_scores") or []
        if channel is not None:
            if 0 <= channel < len(scores) and scores[channel] >= 0.0:
                return {channel: round(float(scores[channel]), 4)}
            return {}
        return {ch: round(float(scores[ch]), 4) for ch in range(12, len(scores)) if scores[ch] >= 0.0}

    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        content, reasoning = "", ""
        finish_reason = "stop"
        usage = None
        with self.open_passthrough(payload, ephemeral=True) as stream:
            for line in stream:
                s = line.decode("utf-8", "ignore").strip()
                if not s.startswith("data:"):
                    continue
                ds = s[5:].strip()
                if ds == "[DONE]":
                    break
                obj = json.loads(ds)
                if obj.get("usage"):
                    usage = obj["usage"]
                ch = (obj.get("choices") or [None])[0]
                if not ch:
                    continue
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning += d["reasoning_content"]
                if d.get("content"):
                    content += d["content"]
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning
        out: dict[str, Any] = {
            "id": f"chatcmpl-mlx-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(payload.get("model") or self.model_name),
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        }
        if usage:
            out["usage"] = usage
        return out

    def diagnose_probe(
        self,
        messages: list[dict[str, Any]],
        *,
        has_memories: bool = True,
        enable_skill_gate: bool = True,
        manifest: BankManifest | None = None,
    ) -> dict[str, Any]:
        """Diagnostic helper for cross-backend Loom vs. MLX probe/score parity checks."""
        with self._gpu_lock:
            prefix_ids = self._render_prompt_ids({"messages": messages})
            cache = self._prefill_with_snapshot(prefix_ids)
            _, sig, diag = self._forward_fok_probe_step(
                self._pf_mm_ids,
                cache,
                has_memories=has_memories,
                enable_skill_gate=enable_skill_gate,
                manifest=manifest or BankManifest.default(),
            )
            return {
                "did_read": sig.did_read,
                "did_write": sig.did_write,
                "routed_category": sig.routed_category,
                "skill": sig.skill.name if sig.skill else None,
                "latency_ms": round(sig.latency_ms, 2),
                **diag,
            }
