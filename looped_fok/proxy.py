#!/usr/bin/env python3
"""
OpenAI-Compatible Streaming Proxy for Unified On-GPU Read+Write Looped FOK (`looped_fok.proxy`).

Sits in front of any `FOKBackend` (Loom 0.3.0, MLX on Apple Silicon, or patched llama.cpp) and
exposes a standard OpenAI Chat Completions API (`127.0.0.1:8190/v1`) for memory-less harnesses
like `dsh`, Hermes, Aider, Cline, or OpenCode.

Features:
  - Engine-agnostic `FOKBackend` seam (`LoomBackend` default; zero-replay native skill support
    for Phase 2 `MLXBackend`, plus Phase 3 `LlamaCppBackend`).
  - Declarative `BankManifest` (`--bank-manifest`) with optional fail-closed SHA-256 verification.
  - Agentic tool-loop guard: only fresh user turns (`messages[-1].role == "user"`) engage FOK;
    tool-result turns (`role == "tool"`) and multimodal images pass through cleanly.
  - Zero-copy SSE streaming on `(0, 0)` turns with immediate TCP cancellation on client disconnect.
  - Background async Write-FOK extraction guarded by `write_lock` + previous-write -> next-read
    ordering barrier + graceful drain & SQLite WAL checkpoint on shutdown.
  - Admin & telemetry endpoints:
      GET /health[?deep=1], GET /readyz, GET /v1/models, GET /fok/stats,
      GET/POST/DELETE /fok/memories, PATCH/DELETE /fok/memories/{id}, GET /fok/memories/{id}/history
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
import hashlib
import json
import logging
import os
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .backends import (
    FOKBackend,
    LoomBackend,
    PF_MM,
    UNIFIED_TOKENS,
    UpstreamHTTPError,
    create_backend,
    inspect_delta_signal,
    pack_adapter_ctrl,
    pack_ctrl,
    strip_leading_thinking_tag,
)
from .backends.loom import inspect_skill_token as _inspect_skill_token_manifest
from .cartridges import CartridgeManager
from .client import EXTRACTOR_SYS
from .manifest import BankManifest, SkillSlotSpec, load_config_file
from .probe_bus import ProbeBusRegistry, SessionCapabilityManager, parse_layered_skill_header
from .sensory import decode_input_audio_part, has_input_audio, pack_l5_patch
from .sqlite_store import SQLiteMemoryStore
from .store import CATEGORY_LIST, GeneralMemoryStore, MemoryItem, ScopePolicyFilter

LOG = logging.getLogger("looped_fok.proxy")
MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB

# Backward-compatible default slot tables derived from BankManifest.default()
_DEFAULT_MANIFEST = BankManifest.default()
SKILL_SLOTS: dict[str, tuple[int, float]] = {
    sp.name: (sp.slot, sp.scale) for sp in _DEFAULT_MANIFEST.slots.values()
}
SKILL_TOKENS: dict[str, tuple[str, int, float]] = {
    tok: (sp.name, sp.slot, sp.scale) for tok, sp in _DEFAULT_MANIFEST.skill_tokens().items()
}


def inspect_skill_token(delta: dict[str, Any]) -> tuple[str, int, float] | None:
    """Detect default on-GPU Pass-0 skill sentinel token emitted at token 0 (Stage H)."""
    spec = _inspect_skill_token_manifest(delta, _DEFAULT_MANIFEST.skill_tokens())
    return (spec.name, spec.slot, spec.scale) if spec is not None else None


def extract_user_text(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text", "")))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return str(content)


def _has_multimodal_parts(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    for p in content:
        if isinstance(p, dict) and p.get("type") not in (None, "text"):
            return True
    return False


_HARNESS_WRAPPER_PREFIXES = (
    "<system-reminder>",
    "<environment_context>",
    "<workspace_context>",
    "<user_instructions>",
    "<agents_md>",
    "<attached_context>",
    "current runtime context",
    "workspace instructions:",
    "# agents.md",
)


def is_harness_wrapper_text(text: str) -> bool:
    """Detect generic agent-harness metadata messages appended after the human prompt.

    Agent-agnostic: catches standard wrapper markers used across coding harnesses
    (dsh, Claude Code, Cursor, Codex, OpenCode) without hardcoding any single agent.
    """
    t = (text or "").strip().lower()
    if not t:
        return True
    return any(t.startswith(p) for p in _HARNESS_WRAPPER_PREFIXES)


def normalize_loom_payload(
    req_body: dict[str, Any],
    upstream_model: str,
    default_temperature: float | None = None,
    default_top_p: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Normalize OpenAI/agent-harness request payloads while preserving multimodal image parts.

    Returns (normalized_payload, is_aux_title_call).
    """
    raw_msgs = req_body.get("messages") or []
    norm_msgs: list[dict[str, Any]] = []
    sys_texts: list[str] = []
    for m in raw_msgs:
        nm = dict(m)
        role = nm.get("role", "user")
        if role == "developer":
            role = "system"
            nm["role"] = "system"
        content = nm.get("content")
        if isinstance(content, list):
            if not _has_multimodal_parts(content):
                nm["content"] = extract_user_text(nm)
        elif content is None and role != "assistant":
            nm["content"] = ""
        if role == "system":
            sys_txt = extract_user_text(nm)
            if sys_txt:
                sys_texts.append(sys_txt.lower())
        norm_msgs.append(nm)

    # Agent-agnostic trailing-wrapper guard (dsh, Claude Code, Cursor, Codex, etc.):
    # If the harness appends one or more synthetic metadata `user` messages (e.g.
    # `<system-reminder>` AGENTS.md, `Current runtime context`) AFTER the real human
    # request, promote those wrappers to `system` messages placed AHEAD of the real
    # human `user` message(s) so Pass-0 (`<|message_model|>`) taps the actual intent!
    if len(norm_msgs) >= 2 and norm_msgs[-1].get("role") == "user":
        start = len(norm_msgs) - 1
        while start > 0 and norm_msgs[start - 1].get("role") == "user":
            start -= 1
        tail = norm_msgs[start:]
        if len(tail) >= 2 and is_harness_wrapper_text(extract_user_text(tail[-1])):
            wrappers = [m for m in tail if is_harness_wrapper_text(extract_user_text(m))]
            humans = [m for m in tail if not is_harness_wrapper_text(extract_user_text(m))]
            if wrappers and humans:
                promoted = []
                for w in wrappers:
                    wc = dict(w)
                    wc["role"] = "system"
                    promoted.append(wc)
                norm_msgs = norm_msgs[:start] + promoted + humans

    out: dict[str, Any] = {"model": upstream_model, "messages": norm_msgs, "stream": True}
    for k in (
        "temperature",
        "top_p",
        "max_tokens",
        "reasoning_effort",
        "tools",
        "tool_choice",
        "stop",
        "stream_options",
        "chat_template_kwargs",
        "response_format",
        "seed",
        "fok_l5_patch",
    ):
        if k in req_body and req_body[k] is not None:
            out[k] = req_body[k]
    if "max_tokens" not in out and req_body.get("max_completion_tokens") is not None:
        out["max_tokens"] = req_body["max_completion_tokens"]
    if "temperature" not in out and default_temperature is not None:
        out["temperature"] = default_temperature
    if "top_p" not in out and default_top_p is not None:
        out["top_p"] = default_top_p

    # Detect harness auxiliary metadata calls (e.g. dsh session-title-llm: max_tokens <= 64 + title prompt)
    max_tok = out.get("max_tokens")
    is_aux = bool(max_tok is not None and int(max_tok) <= 64 and any("title" in s for s in sys_texts))
    return out, is_aux


SENSORY_DIRECT_PREFILL = "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"


def _prepare_sensory_audio_request(
    state: "FOKProxyState",
    req_body: dict[str, Any],
    base_payload: dict[str, Any],
    *,
    head_preference: str | None = None,
) -> dict[str, Any] | None:
    """If the request contains OpenAI `input_audio` part(s), encode & pack an L5 Ridge patch.

    Mutates `base_payload` in place (rewriting the `input_audio` parts into `K` neutral `" ."`
    placeholder slots and attaching `"fok_l5_patch"`). Returns telemetry metadata, or `None`
    immediately with zero overhead when no `input_audio` parts are present.
    """
    msgs = base_payload.get("messages") or []
    if not has_input_audio(msgs):
        return None

    import numpy as np

    t0 = time.perf_counter()
    # Find the last message containing `input_audio` parts; flatten any older audio turns to text.
    target_idx = -1
    for i, m in enumerate(msgs):
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "input_audio" for p in c):
            target_idx = i
    if target_idx < 0:
        return None

    for i in range(target_idx):
        c = msgs[i].get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "input_audio" for p in c):
            txt = extract_user_text(msgs[i]).strip()
            msgs[i] = dict(msgs[i], content=f"[audio clip]\n{txt}" if txt else "[audio clip]")

    target_msg = msgs[target_idx]
    audio_parts: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for p in target_msg.get("content") or []:
        if isinstance(p, dict) and p.get("type") == "input_audio":
            audio_parts.append(p)
        elif isinstance(p, dict) and p.get("type") == "text":
            t = str(p.get("text") or "").strip()
            if t:
                text_parts.append(t)
        elif isinstance(p, str) and p.strip():
            text_parts.append(p.strip())

    if not audio_parts:
        return None
    if len(audio_parts) > 2:
        LOG.warning("Received %d input_audio clips; L5 patch supports up to 2 spans, using first 2.", len(audio_parts))
        audio_parts = audio_parts[:2]

    user_q = "\n".join(text_parts).strip()
    encoded: list[tuple[Any, Any]] = []
    for part in audio_parts:
        wav_16k = decode_input_audio_part(part)
        head, vecs = state.cartridges.sensory.encode_and_project(wav_16k, preference=head_preference)
        encoded.append((head, vecs))

    prior_msgs = msgs[:target_idx]
    role = target_msg.get("role", "user")

    if len(encoded) == 1:
        head0, vecs0 = encoded[0]
        k0 = int(vecs0.shape[0])
        k1 = 0
        pos1 = 0
        prefix0 = "Sound: ["
        placeholder0 = " ." * k0
        suffix = f"]\n{user_q}" if user_q else "]\nDescribe what you hear."
        rewritten = f"{prefix0}{placeholder0}{suffix}"
        tok0 = state.backend.count_input_tokens(prior_msgs + [{"role": role, "content": prefix0}])
        pos0 = max(0, tok0 - 1) if tok0 is not None else max(2, len(prefix0.split()))
        patch_hex = pack_l5_patch(vecs0, pos0, layer_sel=head0.inject_layer)
        layer_sel = head0.inject_layer
        head_names = [head0.name]
    else:
        (head0, vecs0), (head1, vecs1) = encoded[0], encoded[1]
        k0 = int(vecs0.shape[0])
        k1 = int(vecs1.shape[0])
        prefix0 = "Sound 1: ["
        placeholder0 = " ." * k0
        between = "]\nSound 2: ["
        placeholder1 = " ." * k1
        suffix = f"]\n{user_q}" if user_q else "]\nDescribe and compare the two sounds."
        rewritten = f"{prefix0}{placeholder0}{between}{placeholder1}{suffix}"
        tok0 = state.backend.count_input_tokens(prior_msgs + [{"role": role, "content": prefix0}])
        pos0 = max(0, tok0 - 1) if tok0 is not None else max(2, len(prefix0.split()))
        tok1 = state.backend.count_input_tokens(prior_msgs + [{"role": role, "content": f"{prefix0}{placeholder0}{between}"}])
        pos1 = max(pos0 + k0, tok1 - 1) if tok1 is not None else (pos0 + k0 + 4)
        all_vecs = np.concatenate([vecs0, vecs1], axis=0)
        patch_hex = pack_l5_patch(all_vecs, pos0, layer_sel=head0.inject_layer, pos1=pos1, k1=k1)
        layer_sel = head0.inject_layer
        head_names = [head0.name, head1.name]

    msgs[target_idx] = dict(target_msg, content=rewritten)
    base_payload["messages"] = msgs
    base_payload["fok_l5_patch"] = patch_hex

    # Inkling 2 Mini's CoT quotes literal prompt tokens from blk_bank[0] (" . . . ."),
    # overriding L5 unless direct-answer prefill is used when reasoning_effort is unset/"none".
    req_re = str(req_body.get("reasoning_effort") or "").strip().lower()
    if req_re in ("", "none"):
        base_payload["reasoning_effort"] = "none"
        base_payload["fok_prefill"] = SENSORY_DIRECT_PREFILL

    return {
        "clips": len(encoded),
        "heads": head_names,
        "layer": layer_sel,
        "pos0": pos0,
        "k0": k0,
        "pos1": pos1,
        "k1": k1,
        "encode_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


AUTO_LEARN_SYS = (
    "You are a selective, high-precision long-term memory distiller for an AI coding assistant. "
    "The assistant just completed a multi-step tool exploration or engineering task and presented a summary to the user. "
    "Given the currently active memories, the user's request, and the assistant's final summary, output ONLY a valid JSON array "
    "of memory operations (`add` or `update`) for genuinely DURABLE cross-session knowledge worth remembering in future sessions.\n"
    "Rules:\n"
    "- Output ONLY a JSON array — no prose, no explanation.\n"
    "- Emit at most 4 concise, 1-sentence operations (often 0-2 is best).\n"
    "- Store ONLY lasting facts: repository architecture/tech stack, key entry-point files/modules, ports/URLs/DB paths, "
    "build/test/deploy commands, hard engineering/safety constraints, or concrete architectural decisions/fixes just completed.\n"
    "- Do NOT store transient status (git status, temporary test failures, minor line numbers, generic advice, or speculative ideas).\n"
    "- Deduplicate strictly against `Currently active memories`: if a fact is already accurately captured, DO NOT re-add it. "
    "Use `update` with the exact existing `target_id` ONLY when an existing memory changed or gained important new concrete details.\n"
    "- Never emit `delete` during automatic post-exploration learning.\n"
    "- Each object MUST have keys: `op` (\"add\"|\"update\"), `target_id` (existing id for update, else null), "
    "`category` (one of \"project_state\", \"fact_constraint\", \"user_preference\", \"schedule_event\"), "
    "`key` (short snake_case), `value` (concise exact factual summary preserving exact versions, paths, ports, commands), "
    "`tags` (array of 3-6 lowercase keywords).\n"
    "- If nothing new and durable should be stored, output `[]`."
)


_WORKSPACE_PATH_RES = (
    re.compile(r'session workspace:\s*"([^"]+)"', re.IGNORECASE),
    re.compile(r"your working directory is\s+([^\n.]+)", re.IGNORECASE),
    re.compile(r"(?:current\s+)?working directory[:=]\s*([^\n,;]+)", re.IGNORECASE),
    re.compile(r"\bworkspace[:=]\s*([^\n,;]+)", re.IGNORECASE),
    re.compile(r"\bcwd[:=]\s*([^\n,;]+)", re.IGNORECASE),
)


def derive_workspace_scope(norm_msgs: list[dict[str, Any]]) -> str | None:
    """Derive a clean `repo:<slug>` scope from standard workspace/cwd hints in system messages."""
    for m in norm_msgs:
        if m.get("role") != "system":
            continue
        txt = extract_user_text(m)
        if not txt:
            continue
        for pat in _WORKSPACE_PATH_RES:
            hit = pat.search(txt)
            if hit:
                raw_path = hit.group(1).strip().strip("\"'`.,;)")
                base = Path(raw_path).name.strip()
                slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
                if slug:
                    return f"repo:{slug[:48]}"
    return None


def extract_effective_user_text(norm_msgs: list[dict[str, Any]]) -> str:
    """Return the latest real human user message, skipping trailing harness wrapper blocks."""
    if not norm_msgs:
        return ""
    # Walk backward across the trailing contiguous run of user messages first
    idx = len(norm_msgs) - 1
    fallback = ""
    while idx >= 0 and norm_msgs[idx].get("role") == "user":
        txt = extract_user_text(norm_msgs[idx]).strip()
        if not fallback and txt:
            fallback = txt
        if txt and not is_harness_wrapper_text(txt):
            return txt
        idx -= 1
    return fallback


def analyze_tool_exploration(norm_msgs: list[dict[str, Any]]) -> tuple[int, str, list[str]]:
    """Count tool results since the last user turn and extract the triggering user text + invoked tool names."""
    if not norm_msgs or norm_msgs[-1].get("role") != "tool":
        return 0, "", []
    tool_count = 0
    tool_names: list[str] = []
    seen_tools: set[str] = set()
    trigger_user = ""
    fallback_user = ""
    for m in reversed(norm_msgs):
        role = m.get("role")
        if role == "user":
            txt = extract_user_text(m).strip()
            if not fallback_user and txt:
                fallback_user = txt
            if txt and not is_harness_wrapper_text(txt):
                trigger_user = txt
                break
            continue
        if role == "tool":
            tool_count += 1
            nm = str(m.get("name") or "").strip()
            if nm and nm not in seen_tools:
                seen_tools.add(nm)
                tool_names.append(nm)
        elif role == "assistant":
            if fallback_user:
                break
            for tc in m.get("tool_calls") or []:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                nm = str(fn.get("name") or "").strip()
                if nm and nm not in seen_tools:
                    seen_tools.add(nm)
                    tool_names.append(nm)
    tool_names.reverse()
    return tool_count, trigger_user or fallback_user, tool_names


def build_write_context(
    norm_msgs: list[dict[str, Any]],
    max_prev_chars: int = 3200,
    max_user_chars: int = 4000,
) -> str:
    """Build recent conversation context for Write-FOK extraction (bounded for fast background extraction)."""
    user_text = extract_effective_user_text(norm_msgs) if norm_msgs else ""
    if len(user_text) > max_user_chars:
        head = max_user_chars * 3 // 5
        tail = max_user_chars - head
        user_text = user_text[:head] + "\n...[truncated]...\n" + user_text[-tail:]
    prev_asst = ""
    for m in reversed(norm_msgs[:-1]):
        if m.get("role") == "assistant":
            txt = extract_user_text(m).strip()
            if txt:
                prev_asst = txt[:max_prev_chars]
                break
    if prev_asst:
        return (
            f"Immediately preceding assistant summary (context if referenced by user):\n{prev_asst}\n\n"
            f"Latest user message:\n{user_text}"
        )
    return f"Latest user message:\n{user_text}"


def parse_ops_resilient(raw: str) -> list[dict[str, Any]]:
    """Parse JSON array of memory ops, falling back to per-object decoding on minor syntax glitches."""
    s = raw.strip()
    m = re.search(r"\[.*\]", s, flags=re.DOTALL)
    candidate = m.group(0) if m else s
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass
    try:
        py_cand = re.sub(r"\bnull\b", "None", re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", candidate)))
        parsed = ast.literal_eval(py_cand)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass
    dec = json.JSONDecoder()
    ops: list[dict[str, Any]] = []
    idx = 0
    while idx < len(s):
        pos = s.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = dec.raw_decode(s, pos)
            if isinstance(obj, dict) and "op" in obj:
                ops.append(obj)
            idx = end
        except Exception:
            idx = pos + 1
    return ops


class ProxyTelemetry:
    """Thread-safe lightweight in-memory counters and recent turn/write ring buffers."""

    def __init__(self, max_events: int = 24) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self._seq = 0
        self.total_requests = 0
        self.passthrough_requests = 0
        self.quadrants: dict[str, int] = {"(0,0)": 0, "(1,0)": 0, "(0,1)": 0, "(1,1)": 0}
        self.skill_dispatches: dict[str, int] = {}
        self.memory_slot_dispatches = 0
        self.probe_count = 0
        self.probe_latency_ms_sum = 0.0
        self.upstream_errors = 0
        self.client_disconnects = 0
        self.recent_writes: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.recent_turns: deque[dict[str, Any]] = deque(maxlen=max_events)

    def record_passthrough(
        self,
        reason: str = "tool",
        scope: str = "default",
        *,
        skill: str | None = None,
        skill_slot: int | None = None,
        skill_source: str | None = None,
        query_preview: str = "",
    ) -> int:
        with self._lock:
            self._seq += 1
            self.total_requests += 1
            self.passthrough_requests += 1
            if skill:
                self.skill_dispatches[skill] = self.skill_dispatches.get(skill, 0) + 1
            self.recent_turns.append({
                "seq": self._seq,
                "ts": round(time.time(), 2),
                "kind": "passthrough",
                "reason": reason,
                "quadrant": None,
                "did_read": False,
                "did_write": False,
                "category": None,
                "skill": skill,
                "skill_slot": skill_slot,
                "skill_source": skill_source,
                "in_pass": False,
                "surfaced_ids": [],
                "probe_ms": 0.0,
                "scope": scope,
                "query_preview": query_preview,
            })
            return self._seq

    def record_probe(
        self,
        quadrant: str,
        latency_ms: float,
        skill_name: str | None = None,
        *,
        did_read: bool = False,
        did_write: bool = False,
        category: str | None = None,
        skill_slot: int | None = None,
        skill_source: str | None = None,
        in_pass: bool = False,
        scope: str = "default",
        query_preview: str = "",
    ) -> int:
        with self._lock:
            self._seq += 1
            self.total_requests += 1
            self.probe_count += 1
            self.probe_latency_ms_sum += latency_ms
            self.quadrants[quadrant] = self.quadrants.get(quadrant, 0) + 1
            if did_read or did_write:
                self.memory_slot_dispatches += 1
            if skill_name:
                self.skill_dispatches[skill_name] = self.skill_dispatches.get(skill_name, 0) + 1
            self.recent_turns.append({
                "seq": self._seq,
                "ts": round(time.time(), 2),
                "kind": "probe",
                "reason": None,
                "quadrant": quadrant,
                "did_read": did_read,
                "did_write": did_write,
                "category": category,
                "skill": skill_name,
                "skill_slot": skill_slot if skill_name else (0 if (did_read or did_write) else None),
                "skill_source": skill_source if skill_name else None,
                "in_pass": in_pass,
                "surfaced_ids": [],
                "probe_ms": round(latency_ms, 1),
                "scope": scope,
                "query_preview": query_preview,
            })
            return self._seq

    def attach_surfaced(self, seq: int, surfaced_ids: list[str]) -> None:
        with self._lock:
            for ev in reversed(self.recent_turns):
                if ev["seq"] == seq:
                    ev["surfaced_ids"] = list(surfaced_ids)
                    break

    def record_write_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.recent_writes.append(event)

    def record_error(self, kind: str = "upstream") -> None:
        with self._lock:
            if kind == "disconnect":
                self.client_disconnects += 1
            else:
                self.upstream_errors += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = (self.probe_latency_ms_sum / self.probe_count) if self.probe_count else 0.0
            return {
                "uptime_s": round(time.time() - self.started_at, 1),
                "seq": self._seq,
                "total_requests": self.total_requests,
                "passthrough_requests": self.passthrough_requests,
                "quadrants": dict(self.quadrants),
                "memory_slot_dispatches": self.memory_slot_dispatches,
                "skill_dispatches": dict(self.skill_dispatches),
                "avg_probe_latency_ms": round(avg_ms, 2),
                "upstream_errors": self.upstream_errors,
                "client_disconnects": self.client_disconnects,
                "recent_writes": list(self.recent_writes),
                "recent_turns": list(self.recent_turns),
            }


class FOKProxyState:
    def __init__(
        self,
        upstream_url: str,
        upstream_model: str,
        public_model: str,
        store_path: str | Path,
        alpha: float = 0.35,
        reader: str = "mlp",
        top_k: int = 8,
        write_top_k: int = 12,
        default_temperature: float | None = None,
        default_top_p: float | None = None,
        enable_skills: bool = False,
        *,
        backend: FOKBackend | None = None,
        manifest: BankManifest | None = None,
        api_key: str | None = None,
        cors_origin: str | None = None,
        enable_dashboard: bool = False,
        dashboard_redact_queries: bool = False,
        auto_learn: bool = True,
        auto_learn_min_tools: int = 2,
        auto_learn_min_chars: int = 240,
        cartridge_dir: str | Path | None = None,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.upstream_model = upstream_model
        self.public_model = public_model
        self.store_path = Path(store_path)
        self.top_k = top_k
        self.write_top_k = write_top_k
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.enable_skills = enable_skills
        self.manifest = manifest or BankManifest.default()
        self.api_key = api_key
        self.cors_origin = cors_origin
        self.enable_dashboard = enable_dashboard
        self.dashboard_redact_queries = dashboard_redact_queries
        self.auto_learn = bool(auto_learn)
        self.auto_learn_min_tools = max(1, int(auto_learn_min_tools))
        self.auto_learn_min_chars = max(1, int(auto_learn_min_chars))
        self._health_cache: tuple[float, dict[str, Any]] | None = None
        self._prefix_lock = threading.Lock()
        self._last_msg_sigs: list[tuple[str, str, int]] = []
        self._sticky_skill_lock = threading.Lock()
        self._sticky_turn_skills: dict[str, tuple[str, str]] = {}
        self.probe_bus = ProbeBusRegistry()
        self.session_caps = SessionCapabilityManager()
        self.telemetry = ProxyTelemetry()

        if backend is not None:
            self.backend = backend
        else:
            self.backend = LoomBackend(
                base_url=self.upstream_url,
                model=self.upstream_model,
                alpha=alpha,
                reader=reader,
                scope=self.manifest.scope,
            )

        if self.store_path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            self.store = SQLiteMemoryStore(self.store_path, policy=ScopePolicyFilter(), default_top_k=top_k)
            legacy_json = self.store_path.with_suffix(".json")
            if legacy_json.exists():
                n_mig = self.store.migrate_from_json(legacy_json)
                if n_mig:
                    LOG.info("Migrated %d memories from %s -> %s", n_mig, legacy_json, self.store_path)
            max_num = self.store.max_numeric_id()
        else:
            self.store = GeneralMemoryStore(policy=ScopePolicyFilter(), persist_path=self.store_path)
            max_num = 0
            for it in self.store._items.values():
                m = re.match(r"m_(\d+)$", it.item_id)
                if m:
                    max_num = max(max_num, int(m.group(1)))

        mem_slot = self.manifest.memory_slot()
        self.memory_slot_id = mem_slot.slot
        self.memory_slot_scale = mem_slot.scale

        # Preserve control-word attributes for inspection/backward compatibility
        is_lin = 1 if reader == "lin" else 0
        self.ctrl_rw = pack_ctrl(alpha, vec_id=1, gate_mode=1, scope=self.manifest.scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_write_only = pack_ctrl(0.0, vec_id=1, gate_mode=7, scope=self.manifest.scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_rw_skill = pack_ctrl(alpha, vec_id=1, gate_mode=9, scope=self.manifest.scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_write_only_skill = pack_ctrl(0.0, vec_id=1, gate_mode=15, scope=self.manifest.scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_adapter = pack_adapter_ctrl(self.memory_slot_scale, slot=self.memory_slot_id)

        self.write_lock = threading.Lock()
        self._pending_cond = threading.Condition()
        self._pending_writes = 0
        self._write_threads: list[threading.Thread] = []
        self._id_lock = threading.Lock()
        self._next_id = max_num + 1
        self.cartridges = CartridgeManager(
            manifest=self.manifest,
            cartridge_dir=cartridge_dir,
            backend=self.backend,
        )
        # Restore persisted runtime toggles when CLI did not explicitly force --enable-skills
        if not self.enable_skills and self.cartridges.restored_enable_skills is True:
            self.enable_skills = True
        mem_slot_after = self.manifest.memory_slot()
        self.memory_slot_scale = mem_slot_after.scale

    def set_sticky_turn_skill(self, scope: str, skill_name: str | None, user_text: str) -> None:
        """Remember the active skill for a fresh user turn so subsequent tool-loop turns inherit it."""
        key = scope or "default"
        norm_q = " ".join((user_text or "").split())[:2000]
        with self._sticky_skill_lock:
            if skill_name and norm_q:
                self._sticky_turn_skills[key] = (skill_name.strip().lower(), norm_q)
            else:
                self._sticky_turn_skills.pop(key, None)

    def get_sticky_turn_skill(self, scope: str, trigger_user_text: str) -> SkillSlotSpec | None:
        """Return carried-over live SkillSlotSpec if `trigger_user_text` matches the active turn in `scope`."""
        key = scope or "default"
        norm_q = " ".join((trigger_user_text or "").split())[:2000]
        if not norm_q:
            return None
        with self._sticky_skill_lock:
            rec = self._sticky_turn_skills.get(key)
        if rec is None or rec[1] != norm_q:
            return None
        return self.manifest.skill_by_name(rec[0])

    def begin_pending_write(self) -> None:
        with self._pending_cond:
            self._pending_writes += 1

    def end_pending_write(self) -> None:
        with self._pending_cond:
            self._pending_writes = max(0, self._pending_writes - 1)
            if self._pending_writes == 0:
                self._pending_cond.notify_all()

    def wait_for_pending_writes(self, timeout: float = 60.0) -> bool:
        with self._pending_cond:
            return self._pending_cond.wait_for(lambda: self._pending_writes == 0, timeout=timeout)

    def drain_pending_writes(self, timeout: float = 60.0) -> None:
        self.wait_for_pending_writes(timeout=timeout)
        for th in list(self._write_threads):
            if th.is_alive():
                th.join(timeout=timeout)
        self._write_threads = [th for th in self._write_threads if th.is_alive()]

    def close(self) -> None:
        self.drain_pending_writes()
        self.cartridges.close()
        if hasattr(self.store, "checkpoint"):
            self.store.checkpoint()
        if hasattr(self.store, "close"):
            self.store.close()
        self.backend.close()

    def start_background_extractor(self, write_ctx: str, ctx: dict[str, Any], write_meta: dict[str, Any]) -> None:
        """Spawn a non-daemon extractor thread; caller MUST have already called begin_pending_write()."""
        def _worker() -> None:
            try:
                self.run_write_extractor(write_ctx, ctx, write_meta)
            finally:
                self.end_pending_write()

        th = threading.Thread(target=_worker, daemon=False)
        self._write_threads = [t for t in self._write_threads if t.is_alive()] + [th]
        th.start()

    def start_background_auto_learn(
        self,
        trigger_user_text: str,
        assistant_summary: str,
        tool_count: int,
        tool_names: list[str],
        ctx: dict[str, Any],
        write_meta: dict[str, Any],
    ) -> None:
        """Spawn a non-daemon post-exploration distillation thread; caller MUST have called begin_pending_write()."""
        def _worker() -> None:
            try:
                self.run_auto_learn(trigger_user_text, assistant_summary, tool_count, tool_names, ctx, write_meta)
            finally:
                self.end_pending_write()

        th = threading.Thread(target=_worker, daemon=False)
        self._write_threads = [t for t in self._write_threads if t.is_alive()] + [th]
        th.start()

    def next_mem_id(self) -> str:
        with self._id_lock:
            nid = f"m_{self._next_id:02d}"
            self._next_id += 1
            return nid

    def log_prefix_diff(self, norm_msgs: list[dict[str, Any]], scope: str) -> int:
        """Log prefix match/divergence across long multi-turn harness sessions to diagnose KV cache misses."""
        sigs: list[tuple[str, str, int]] = []
        total_chars = 0
        for m in norm_msgs:
            raw = json.dumps(m, sort_keys=True, ensure_ascii=False)
            total_chars += len(raw)
            sigs.append((str(m.get("role", "")), hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10], len(raw)))
        if len(sigs) >= 4 and total_chars >= 12000:
            with self._prefix_lock:
                prev = self._last_msg_sigs
                self._last_msg_sigs = sigs
            if prev:
                matched = 0
                matched_chars = 0
                lim = min(len(prev), len(sigs))
                while matched < lim and prev[matched] == sigs[matched]:
                    matched_chars += sigs[matched][2]
                    matched += 1
                if matched < len(prev):
                    p_item = prev[matched]
                    c_item = sigs[matched] if matched < len(sigs) else ("<eof>", "-", 0)
                    LOG.info(
                        "Prefix diff [%s]: matched %d/%d msgs (~%d/%d chars) | first_diff=msg[%d] prev=(%s,%s,%dc) -> cur=(%s,%s,%dc)",
                        scope, matched, len(sigs), matched_chars, total_chars,
                        matched, p_item[0], p_item[1], p_item[2], c_item[0], c_item[1], c_item[2],
                    )
                else:
                    LOG.info(
                        "Prefix match [%s]: full %d/%d prior msgs matched (~%d/%d chars)",
                        scope, matched, len(sigs), matched_chars, total_chars,
                    )
        return total_chars

    def run_write_extractor(self, write_context: str, ctx: dict[str, Any], write_meta: dict[str, Any]) -> None:
        with self.write_lock:
            t0 = time.perf_counter()
            if hasattr(self.store, "query_for_write"):
                active_dump = self.store.query_for_write(write_context, ctx, top_k=self.write_top_k)
            else:
                active_dump = self.store.dump_all_active(ctx)
            prompt = (
                f"Currently active memories:\n{json.dumps(active_dump, indent=2)}\n\n"
                f"{write_context}\n\n"
                "Rules: emit at most 4 concise, 1-sentence operations; output STRICT valid JSON using double quotes for all keys and string delimiters (use backticks inside text values instead of quotes). "
                "If the latest user message states durable facts OR asks to remember/learn/save/update/delete facts from the "
                "immediately preceding assistant summary, output ONLY the valid JSON array of memory operations:"
            )
            payload = {
                "model": self.upstream_model,
                "messages": [
                    {"role": "system", "content": EXTRACTOR_SYS},
                    {"role": "user", "content": prompt},
                ],
                "reasoning_effort": "none",
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 1280,
                "stream": False,
            }
            try:
                obj = self.backend.run_completion(payload)
                ch0 = (obj.get("choices") or [{}])[0]
                msg0 = ch0.get("message") or {}
                raw = msg0.get("content") or ""
                rc = msg0.get("reasoning_content") or ""
                finish_reason = ch0.get("finish_reason")
                ops = parse_ops_resilient(raw)
                if finish_reason == "length" or (not ops and (raw.strip() not in ("", "[]") or (not raw.strip() and rc))):
                    LOG.warning(
                        "Write extractor diag: ops=%d finish=%s reasoning_chars=%d content_chars=%d preview=%r",
                        len(ops), finish_reason, len(rc), len(raw), raw[:300],
                    )
            except Exception as e:
                LOG.warning("Write extractor failed: %s", e)
                self.telemetry.record_write_event({
                    "ts": round(time.time(), 2),
                    "source": "extractor",
                    "error": str(e)[:200],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                })
                return
            self.commit_ops(ops, ctx, write_meta, source="extractor", elapsed_ms=(time.perf_counter() - t0) * 1000)

    def run_auto_learn(
        self,
        trigger_user_text: str,
        assistant_summary: str,
        tool_count: int,
        tool_names: list[str],
        ctx: dict[str, Any],
        write_meta: dict[str, Any],
    ) -> None:
        """Distill durable cross-session memories asynchronously after a multi-step tool exploration turn."""
        with self.write_lock:
            t0 = time.perf_counter()
            user_snip = trigger_user_text.strip()
            if len(user_snip) > 1000:
                user_snip = user_snip[:600] + "\n...[truncated]...\n" + user_snip[-400:]
            summary_snip = assistant_summary.strip()
            if len(summary_snip) > 3600:
                summary_snip = summary_snip[:2400] + "\n...[truncated]...\n" + summary_snip[-1200:]
            query_blob = f"{user_snip}\n{summary_snip}"
            if hasattr(self.store, "query_for_write"):
                active_dump = self.store.query_for_write(query_blob, ctx, top_k=self.write_top_k)
            else:
                active_dump = self.store.dump_all_active(ctx)
            tools_str = ", ".join(tool_names[:10]) if tool_names else f"{tool_count} tool calls"
            prompt = (
                f"Currently active memories:\n{json.dumps(active_dump, indent=2)}\n\n"
                f"User request:\n{user_snip or '(implicit continuation)'}\n\n"
                f"Tools used ({tool_count} step(s)): {tools_str}\n\n"
                f"Assistant final summary:\n{summary_snip}\n\n"
                "Rules: emit at most 4 concise, 1-sentence `add`/`update` operations ONLY for new durable project/architecture/tooling "
                "facts not already covered by currently active memories; output STRICT valid JSON using double quotes (use backticks "
                "inside text values instead of quotes). Output ONLY the JSON array (or `[]` if nothing new and durable):"
            )
            payload = {
                "model": self.upstream_model,
                "messages": [
                    {"role": "system", "content": AUTO_LEARN_SYS},
                    {"role": "user", "content": prompt},
                ],
                "reasoning_effort": "none",
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 1280,
                "stream": False,
            }
            try:
                obj = self.backend.run_completion(payload)
                ch0 = (obj.get("choices") or [{}])[0]
                msg0 = ch0.get("message") or {}
                raw = msg0.get("content") or ""
                rc = msg0.get("reasoning_content") or ""
                finish_reason = ch0.get("finish_reason")
                ops = parse_ops_resilient(raw)
                if finish_reason == "length" or (not ops and (raw.strip() not in ("", "[]") or (not raw.strip() and rc))):
                    LOG.warning(
                        "Auto-learn diag: ops=%d finish=%s reasoning_chars=%d content_chars=%d preview=%r",
                        len(ops), finish_reason, len(rc), len(raw), raw[:300],
                    )
            except Exception as e:
                LOG.warning("Auto-learn failed: %s", e)
                self.telemetry.record_write_event({
                    "ts": round(time.time(), 2),
                    "source": "auto_explore",
                    "error": str(e)[:200],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "scope": write_meta.get("scope", "default"),
                })
                return
            self.commit_ops(
                ops,
                ctx,
                write_meta,
                source="auto_explore",
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                allow_delete=False,
            )

    def commit_ops(
        self,
        ops: list[dict[str, Any]],
        ctx: dict[str, Any],
        write_meta: dict[str, Any],
        source: str = "inline",
        elapsed_ms: float = 0.0,
        allow_delete: bool = True,
    ) -> list[str]:
        """Commit parsed memory operations as one atomic batch (caller holds `write_lock`)."""
        applied: list[str] = []
        active_ids = {it.item_id for it in self.store.active_items(ctx)}
        with self.store.batch():
            for op in ops:
                if not isinstance(op, dict):
                    continue
                kind = str(op.get("op", "")).lower().strip()
                cat = str(op.get("category", "project_state")).strip()
                if cat not in CATEGORY_LIST:
                    cat = "project_state"
                key = str(op.get("key") or "").strip()
                val = str(op.get("value") or op.get("content") or "").strip()
                if not key and val:
                    words = [w for w in re.sub(r"[^a-z0-9]+", " ", val.lower()).split() if len(w) >= 3][:4]
                    key = "_".join(words) or "memory_note"
                tags = [str(t).lower() for t in (op.get("tags") or []) if isinstance(t, str)]
                if not tags and key:
                    tags = [w for w in key.split("_") if len(w) >= 3][:5]
                tid = op.get("target_id")

                if kind == "add" and val:
                    nid = self.next_mem_id()
                    self.store.add(MemoryItem(nid, cat, key, val, tags, dict(write_meta)))
                    active_ids.add(nid)
                    applied.append(f"add:{nid}({key})")
                elif kind == "update" and tid in active_ids and val:
                    nid = self.next_mem_id()
                    self.store.update(tid, MemoryItem(nid, cat, key, val, tags, dict(write_meta)))
                    active_ids.discard(tid)
                    active_ids.add(nid)
                    applied.append(f"upd:{tid}->{nid}({key})")
                elif kind == "delete" and allow_delete and tid in active_ids:
                    self.store.delete(tid)
                    active_ids.discard(tid)
                    applied.append(f"del:{tid}")
        LOG.info("Write-FOK [%s] committed %s in %.1f ms (active=%d)", source, applied, elapsed_ms, len(self.store.active_items(ctx)))
        self.telemetry.record_write_event({
            "ts": round(time.time(), 2),
            "source": source,
            "applied": applied,
            "elapsed_ms": round(elapsed_ms, 1),
            "scope": write_meta.get("scope", "default"),
        })
        return applied


def make_handler(state: FOKProxyState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            LOG.debug("%s - " + fmt, self.address_string(), *args)

        def _send_cors_headers(self) -> None:
            if state.cors_origin:
                self.send_header("Access-Control-Allow-Origin", state.cors_origin)
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-FOK-Scope, X-FOK-Tenant, X-Fok-Skill")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")

        def _check_auth(self, path: str) -> bool:
            if not state.api_key or path in ("/health", "/v1/health", "/readyz"):
                return True
            if state.enable_dashboard and path in ("/", "/dashboard", "/dashboard/"):
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            if auth == f"Bearer {state.api_key}":
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def _send_html(self, code: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(code)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any] | None:
            """Read JSON body supporting both Content-Length and Transfer-Encoding: chunked."""
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            chunks: list[bytes] = []
            total = 0
            try:
                if "chunked" in te:
                    while True:
                        size_line = self.rfile.readline(64)
                        if not size_line:
                            break
                        size_hex = size_line.split(b";", 1)[0].strip()
                        chunk_len = int(size_hex, 16)
                        if chunk_len == 0:
                            # Consume trailing CRLF/trailers
                            while True:
                                trailer = self.rfile.readline(1024)
                                if not trailer or trailer in (b"\r\n", b"\n"):
                                    break
                            break
                        total += chunk_len
                        if total > MAX_REQUEST_BODY_BYTES:
                            self._send_json(413, {"error": "payload_too_large"})
                            return None
                        data = self.rfile.read(chunk_len)
                        chunks.append(data)
                        self.rfile.readline(4)  # trailing CRLF
                else:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > MAX_REQUEST_BODY_BYTES:
                        self._send_json(413, {"error": "payload_too_large"})
                        return None
                    if length > 0:
                        chunks.append(self.rfile.read(length))
                raw = b"".join(chunks).decode("utf-8")
                obj = json.loads(raw) if raw.strip() else {}
                if not isinstance(obj, dict):
                    self._send_json(400, {"error": "json_body_must_be_object"})
                    return None
                return obj
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json_body: {exc}"})
                return None

        def _ctx_from_headers(self) -> tuple[dict[str, Any], dict[str, Any]]:
            scope = self.headers.get("X-FOK-Scope", "default").strip() or "default"
            tenant = self.headers.get("X-FOK-Tenant", "default").strip() or "default"
            ctx = {"tenant_id": tenant, "allowed_scopes": [scope, "global"]}
            meta = {"tenant_id": tenant, "scope": scope}
            return ctx, meta

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if not self._check_auth(parsed.path):
                return
            if state.enable_dashboard and parsed.path == "/":
                self.send_response(302)
                self.send_header("Location", "/dashboard")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if state.enable_dashboard and parsed.path in ("/dashboard", "/dashboard/"):
                from .dashboard import render_dashboard_html
                self._send_html(200, render_dashboard_html(require_auth=bool(state.api_key)))
                return
            if parsed.path in ("/health", "/v1/health", "/readyz"):
                qs = parse_qs(parsed.query)
                n_act = state.store.count_active() if hasattr(state.store, "count_active") else len(state.store.all_active_unfiltered())
                caps = state.backend.capabilities()
                info: dict[str, Any] = {
                    "status": "ok",
                    "public_model": state.public_model,
                    "upstream_model": state.upstream_model,
                    "backend": type(state.store).__name__,
                    "engine_backend": caps.name,
                    "enable_skills": state.enable_skills,
                    "auto_learn": state.auto_learn,
                    "mounted_skills": state.manifest.skill_names(),
                    "active_memories": n_act,
                    "pending_writes": state._pending_writes,
                }
                if not (state.api_key or state.dashboard_redact_queries):
                    info["store_path"] = str(state.store_path)
                code = 200
                if qs.get("deep", ["0"])[0] == "1":
                    up = state.backend.health()
                    info["upstream"] = up
                    if not up.get("ok"):
                        info["status"] = "degraded"
                        code = 503
                self._send_json(code, info)
                return

            redact_paths = bool(state.api_key or state.dashboard_redact_queries)

            if parsed.path == "/fok/stats":
                caps = state.backend.capabilities()
                self._send_json(200, {
                    "engine": {
                        "name": caps.name,
                        "supports_native_skill_activation": caps.supports_native_skill_activation,
                        "supports_multimodal": caps.supports_multimodal,
                        "supports_prefix_cache": caps.supports_prefix_cache,
                        "supports_hot_swap": caps.supports_hot_swap,
                    },
                    "manifest": state.manifest.to_dict(),
                    "cartridges": state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths),
                    "telemetry": state.telemetry.snapshot(),
                })
                return

            if parsed.path == "/fok/cartridges":
                self._send_json(200, state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths))
                return

            if parsed.path == "/fok/session/cartridges":
                qs = parse_qs(parsed.query)
                sid = qs.get("session", [None])[0] or self.headers.get("X-FOK-Session")
                if sid:
                    st = state.session_caps.get(sid)
                    self._send_json(200, {"session": sid, "override": st.to_dict() if st else None, "mode": "explicit" if st else "autopilot"})
                else:
                    self._send_json(200, {"sessions": state.session_caps.snapshot()})
                return

            if parsed.path == "/fok/bus":
                caps = state.backend.capabilities()
                self._send_json(200, {
                    "supports_probe_bus": bool(caps.extra.get("supports_probe_bus", False)),
                    "num_probe_channels": int(caps.extra.get("num_probe_channels", 0)),
                    "supports_layering": bool(caps.extra.get("supports_layering", False)),
                    **state.probe_bus.snapshot(),
                })
                return

            if parsed.path == "/fok/dashboard/snapshot":
                now = time.time()
                if state._health_cache is None or (now - state._health_cache[0]) > 2.5:
                    state._health_cache = (now, state.backend.health(timeout=3.0))
                up = state._health_cache[1]
                caps = state.backend.capabilities()
                all_active = state.store.all_active_unfiltered()
                cat_counts: dict[str, int] = {c: 0 for c in CATEGORY_LIST}
                scopes_set: set[str] = set()
                mem_list = []
                for it in all_active:
                    sc = str(it.metadata.get("scope", "default"))
                    scopes_set.add(sc)
                    cat_counts[it.category] = cat_counts.get(it.category, 0) + 1
                    mem_list.append({
                        "id": it.item_id,
                        "version": it.version,
                        "category": it.category,
                        "key": it.key,
                        "value": it.value,
                        "tags": list(it.tags),
                        "scope": sc,
                        "tenant_id": str(it.metadata.get("tenant_id", "default")),
                        "supersedes": it.supersedes,
                    })
                self._send_json(200, {
                    "ts": round(now, 2),
                    "status": "ok" if up.get("ok") else "degraded",
                    "public_model": state.public_model,
                    "upstream_model": state.upstream_model,
                    "store_backend": type(state.store).__name__,
                    "store_path": "" if redact_paths else str(state.store_path),
                    "enable_skills": state.enable_skills,
                    "auto_learn": state.auto_learn,
                    "pending_writes": state._pending_writes,
                    "upstream": up,
                    "engine": {
                        "name": caps.name,
                        "supports_native_skill_activation": caps.supports_native_skill_activation,
                        "supports_sentinel_protocol": caps.supports_sentinel_protocol,
                        "supports_multimodal": caps.supports_multimodal,
                        "supports_prefix_cache": caps.supports_prefix_cache,
                        "supports_hot_swap": caps.supports_hot_swap,
                        "extra": caps.extra,
                    },
                    "manifest": state.manifest.to_dict(),
                    "cartridges": state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths),
                    "telemetry": state.telemetry.snapshot(),
                    "memory_summary": {
                        "total_active": len(mem_list),
                        "scopes": sorted(scopes_set),
                        "category_counts": cat_counts,
                    },
                    "memories": mem_list,
                })
                return

            if parsed.path in ("/v1/models", f"/v1/models/{state.public_model}"):
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": state.public_model,
                        "object": "model",
                        "created": now,
                        "owned_by": "looped-fok-memory",
                    }],
                })
                return

            if parsed.path.startswith("/fok/memories/") and parsed.path.endswith("/history"):
                parts = parsed.path.strip("/").split("/")
                if len(parts) == 4:
                    mid = parts[2]
                    state.wait_for_pending_writes()
                    hist = state.store.history(mid) if hasattr(state.store, "history") else []
                    self._send_json(200, {
                        "id": mid,
                        "history": [
                            {
                                "id": it.item_id,
                                "version": it.version,
                                "status": it.status,
                                "supersedes": it.supersedes,
                                "category": it.category,
                                "key": it.key,
                                "value": it.value,
                                "tags": it.tags,
                                "scope": it.metadata.get("scope", "default"),
                            }
                            for it in hist
                        ],
                    })
                    return

            if parsed.path == "/fok/memories":
                state.wait_for_pending_writes()
                qs = parse_qs(parsed.query)
                if qs.get("all", ["0"])[0] == "1":
                    mems = [
                        {"id": it.item_id, "version": it.version, "category": it.category, "key": it.key, "value": it.value, "scope": it.metadata.get("scope", "default")}
                        for it in state.store.all_active_unfiltered()
                    ]
                    self._send_json(200, {"memories": mems})
                    return
                scope = qs.get("scope", [None])[0] or self.headers.get("X-FOK-Scope")
                tenant = qs.get("tenant", [None])[0] or self.headers.get("X-FOK-Tenant")
                if not scope and not tenant:
                    mems = [
                        {"id": it.item_id, "version": it.version, "category": it.category, "key": it.key, "value": it.value, "scope": it.metadata.get("scope", "default")}
                        for it in state.store.all_active_unfiltered()
                    ]
                    self._send_json(200, {"memories": mems})
                    return
                ctx: dict[str, Any] = {"allowed_scopes": [scope, "global"]} if scope else {}
                if tenant:
                    ctx["tenant_id"] = tenant
                self._send_json(200, {"memories": state.store.dump_all_active(ctx)})
                return

            self._send_json(404, {"error": "not_found"})

        def do_PATCH(self) -> None:
            parsed = urlparse(self.path)
            if not self._check_auth(parsed.path):
                return
            if parsed.path == "/fok/cartridges/config":
                body = self._read_json_body()
                if body is None:
                    return
                redact_paths = bool(state.api_key or state.dashboard_redact_queries)
                try:
                    if "enable_skills" in body:
                        state.enable_skills = bool(body["enable_skills"])
                        state.cartridges.save_state(enable_skills=state.enable_skills)
                    if "pinned_skill" in body:
                        state.cartridges.set_pinned_skill(body["pinned_skill"])
                    if isinstance(body.get("slot_scales"), dict):
                        for k_sl, sc_v in body["slot_scales"].items():
                            sl_key: int | str = int(k_sl) if str(k_sl).isdigit() else str(k_sl)
                            res_sc = state.cartridges.set_slot_scale(sl_key, float(sc_v))
                            if res_sc["slot"] == state.memory_slot_id:
                                state.memory_slot_scale = float(res_sc["scale"])
                    self._send_json(200, state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths))
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                except (ValueError, TypeError) as e:
                    self._send_json(400, {"error": str(e)})
                return
            if not parsed.path.startswith("/fok/memories/"):
                self._send_json(404, {"error": "not_found"})
                return
            body = self._read_json_body()
            if body is None:
                return
            mid = parsed.path.rsplit("/", 1)[-1]
            state.wait_for_pending_writes()
            scope = self.headers.get("X-FOK-Scope")
            tenant = self.headers.get("X-FOK-Tenant")
            with state.write_lock:
                if scope or tenant:
                    ctx: dict[str, Any] = {"allowed_scopes": [scope, "global"]} if scope else {}
                    if tenant:
                        ctx["tenant_id"] = tenant
                    visible = {it.item_id for it in state.store.active_items(ctx)}
                    if mid not in visible:
                        self._send_json(403, {"error": f"memory {mid} not accessible in caller scope"})
                        return
                existing = state.store.get(mid) if hasattr(state.store, "get") else None
                if existing is None or existing.status != "active":
                    self._send_json(404, {"error": f"unknown active memory {mid}"})
                    return
                cat = str(body.get("category", existing.category)).strip()
                if cat not in CATEGORY_LIST:
                    self._send_json(400, {"error": f"invalid category {cat!r}"})
                    return
                key = str(body.get("key", existing.key)).strip() or existing.key
                val = str(body.get("value", existing.value)).strip()
                if not val:
                    self._send_json(400, {"error": "value must be non-empty"})
                    return
                tags = body.get("tags", existing.tags)
                tags = [str(t).lower() for t in tags if isinstance(t, str)] if isinstance(tags, list) else list(existing.tags)
                nid = state.next_mem_id()
                new_item = MemoryItem(nid, cat, key, val, tags, dict(existing.metadata))
                state.store.update(mid, new_item)
                updated = state.store.get(nid)
            self._send_json(200, {
                "updated": {
                    "old_id": mid,
                    "id": nid,
                    "version": updated.version if updated else existing.version + 1,
                    "category": cat,
                    "key": key,
                    "value": val,
                    "tags": tags,
                    "scope": existing.metadata.get("scope", "default"),
                }
            })

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            if not self._check_auth(parsed.path):
                return
            state.wait_for_pending_writes()
            if parsed.path == "/fok/memories":
                qs = parse_qs(parsed.query)
                scope = qs.get("scope", [None])[0] or self.headers.get("X-FOK-Scope")
                tenant = qs.get("tenant", [None])[0] or self.headers.get("X-FOK-Tenant")
                with state.write_lock:
                    if scope or tenant:
                        ctx: dict[str, Any] = {"allowed_scopes": [scope]} if scope else {}
                        if tenant:
                            ctx["tenant_id"] = tenant
                        with state.store.batch():
                            for it in list(state.store.active_items(ctx)):
                                state.store.delete(it.item_id)
                        self._send_json(200, {"cleared": True, "scope": scope, "tenant": tenant})
                    else:
                        state.store.clear_all()
                        self._send_json(200, {"cleared": True})
                return
            if parsed.path.startswith("/fok/memories/"):
                mid = parsed.path.rsplit("/", 1)[-1]
                scope = self.headers.get("X-FOK-Scope")
                tenant = self.headers.get("X-FOK-Tenant")
                with state.write_lock:
                    if scope or tenant:
                        ctx = {"allowed_scopes": [scope, "global"]} if scope else {}
                        if tenant:
                            ctx["tenant_id"] = tenant
                        visible = {it.item_id for it in state.store.active_items(ctx)}
                        if mid not in visible:
                            self._send_json(403, {"error": f"memory {mid} not accessible in caller scope"})
                            return
                    try:
                        state.store.delete(mid)
                    except KeyError:
                        self._send_json(404, {"error": f"unknown memory {mid}"})
                        return
                self._send_json(200, {"deleted": mid})
                return
            self._send_json(404, {"error": "not_found"})

        def _maybe_intercept_end_thinking(
            self,
            upstream_resp,
            *,
            base_payload: dict[str, Any],
            user_text: str,
            scope_str: str,
            prebuffered: list[bytes] | None = None,
            active_slot: int | None = None,
            active_scale: float = 0.0,
        ):
            """If any `end_thinking` Probe Bus channel (e.g. ch=16 `needs_verify`) is armed,
            inspect the reasoning tail right before the first visible `content` token.
            If a channel fires and yields a sidecar hint or capability switch, transparently
            resume via KV-safe `fok_prefill`; otherwise yield the original stream untouched.
            """
            et_channels = state.probe_bus.active_channels_for_trigger("end_thinking")
            if not et_channels:
                return upstream_resp, prebuffered, False

            buffered: list[bytes] = list(prebuffered or [])
            thinking_parts: list[str] = []
            saw_content = False

            def _scan_line(raw_line: bytes) -> bool:
                nonlocal saw_content
                s = raw_line.decode("utf-8", "ignore").strip()
                if not s.startswith("data:") or s[5:].strip() == "[DONE]":
                    return False
                try:
                    obj = json.loads(s[5:].strip())
                    ch0 = (obj.get("choices") or [None])[0]
                    d = (ch0 or {}).get("delta") or {}
                    if d.get("reasoning_content"):
                        thinking_parts.append(str(d["reasoning_content"]))
                    if d.get("content"):
                        saw_content = True
                        return True
                except Exception:
                    pass
                return False

            for b in buffered:
                if _scan_line(b):
                    break
            if not saw_content:
                for raw_line in upstream_resp:
                    buffered.append(raw_line)
                    if _scan_line(raw_line):
                        break

            thinking_text = "".join(thinking_parts).strip()
            if not saw_content or not thinking_text:
                return upstream_resp, buffered, False

            pf = f"<|message_model|><|content_thinking|>{thinking_text}"
            et_hits: dict[int, float] = {}
            for sp_ch in et_channels:
                try:
                    et_hits.update(state.backend.probe_bus(base_payload, channel=sp_ch.channel, fok_prefill=pf))
                except Exception as exc:
                    LOG.debug("end_thinking probe_bus ch=%d skipped: %s", sp_ch.channel, exc)
            et_res = state.probe_bus.dispatch_hits(
                "end_thinking",
                et_hits,
                {"scope": scope_str, "user_text": user_text, "thinking": thinking_text},
            )
            if not et_res.has_actions:
                return upstream_resp, buffered, False

            LOG.info(
                "Probe Bus [end_thinking] triggered: channels=%s hints=%d switch=%s style=%s",
                et_res.fired_channels, len(et_res.prefill_hints), et_res.switch_slot, et_res.layer_style,
            )
            upstream_resp.close()
            note_block = "\n".join(et_res.prefill_hints)
            resume_pf = f"{pf}\n{note_block}\n" if note_block else f"{pf}\n"
            slot_a = active_slot if active_slot is not None else state.memory_slot_id
            scale_a = active_scale if active_slot is not None else 0.0
            slot_b = None
            scale_b = 0.0
            if et_res.switch_slot:
                sw = state.manifest.skill_by_name(et_res.switch_slot)
                if sw is not None:
                    slot_a, scale_a = sw.slot, sw.scale
            if et_res.layer_style:
                st = state.manifest.skill_by_name(et_res.layer_style)
                if st is not None and st.slot != slot_a:
                    slot_b, scale_b = st.slot, st.scale
            kw: dict[str, Any] = {"slot": slot_a, "scale": scale_a, "fok_prefill": resume_pf}
            if slot_b is not None:
                kw["slot_b"] = slot_b
                kw["scale_b"] = scale_b
            resumed = state.backend.open_adapter_replay(base_payload, **kw)
            return resumed, None, True

        def _stream_passthrough(
            self,
            upstream_resp,
            prebuffered: list[bytes] | None = None,
            observer: dict[str, Any] | None = None,
        ) -> None:
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                if prebuffered:
                    for chunk in prebuffered:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                for line in upstream_resp:
                    self.wfile.write(line)
                    self.wfile.flush()
                    if observer is not None:
                        s = line.decode("utf-8", "ignore").strip()
                        if s.startswith("data:") and s[5:].strip() != "[DONE]":
                            try:
                                obj = json.loads(s[5:].strip())
                                ch = (obj.get("choices") or [None])[0]
                                if ch:
                                    if ch.get("finish_reason"):
                                        observer["finish_reason"] = ch["finish_reason"]
                                    d = ch.get("delta") or {}
                                    if d.get("tool_calls"):
                                        observer["saw_tool_calls"] = True
                                    txt = d.get("content")
                                    if txt and len(observer["content"]) < 8000:
                                        observer["content"] += txt
                            except Exception:
                                pass
                if observer is not None:
                    observer["completed"] = True
            except (BrokenPipeError, ConnectionResetError, OSError):
                state.telemetry.record_error("disconnect")
            finally:
                upstream_resp.close()

        def _collect_non_stream(self, upstream_resp) -> dict[str, Any]:
            """Collect an SSE upstream response into a single OpenAI non-streaming JSON response."""
            content, reasoning, finish_reason = "", "", "stop"
            tool_calls: dict[int, dict[str, Any]] = {}
            cid, created, model_name = f"chatcmpl-fok-{int(time.time())}", int(time.time()), state.public_model
            usage = None
            for line in upstream_resp:
                s = line.decode("utf-8", "ignore").strip()
                if not s.startswith("data:"):
                    continue
                ds = s[5:].strip()
                if ds == "[DONE]":
                    break
                obj = json.loads(ds)
                cid = obj.get("id", cid)
                created = obj.get("created", created)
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
                for tc in d.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tool_calls.setdefault(
                        idx, {"id": tc.get("id", ""), "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = [tool_calls[k] for k in sorted(tool_calls)]
            out: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            }
            if usage:
                out["usage"] = usage
            return out

        def _handle_post_memory(self) -> None:
            body = self._read_json_body()
            if body is None:
                return
            ctx, meta = self._ctx_from_headers()
            cat = str(body.get("category", "project_state")).strip()
            if cat not in CATEGORY_LIST:
                self._send_json(400, {"error": f"invalid category {cat!r} (expected one of {CATEGORY_LIST})"})
                return
            val = str(body.get("value", "")).strip()
            if not val:
                self._send_json(400, {"error": "value is required"})
                return
            key = str(body.get("key") or "").strip()
            if not key:
                words = [w for w in re.sub(r"[^a-z0-9]+", " ", val.lower()).split() if len(w) >= 3][:4]
                key = "_".join(words) or "memory_note"
            raw_tags = body.get("tags") or []
            tags = [str(t).lower() for t in raw_tags if isinstance(t, str)] if isinstance(raw_tags, list) else []
            if not tags:
                tags = [w for w in key.split("_") if len(w) >= 3][:5]
            if isinstance(body.get("scope"), str) and body["scope"].strip():
                meta["scope"] = body["scope"].strip()
            if isinstance(body.get("tenant_id"), str) and body["tenant_id"].strip():
                meta["tenant_id"] = body["tenant_id"].strip()
            if isinstance(body.get("visibility"), str) and body["visibility"].strip():
                meta["visibility"] = body["visibility"].strip()

            state.wait_for_pending_writes()
            with state.write_lock:
                nid = str(body.get("id") or "").strip() or state.next_mem_id()
                item = MemoryItem(nid, cat, key, val, tags, meta)
                state.store.add(item)
            self._send_json(201, {
                "created": {
                    "id": nid,
                    "version": 1,
                    "category": cat,
                    "key": key,
                    "value": val,
                    "tags": tags,
                    "scope": meta.get("scope", "default"),
                }
            })

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if not self._check_auth(parsed.path):
                return
            if parsed.path == "/fok/memories":
                self._handle_post_memory()
                return
            redact_paths = bool(state.api_key or state.dashboard_redact_queries)
            if parsed.path == "/fok/cartridges/rescan":
                items = state.cartridges.rescan()
                self._send_json(200, {"count": len(items), "cartridges": state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths)})
                return
            if parsed.path == "/fok/cartridges/mount":
                body = self._read_json_body()
                if body is None:
                    return
                name = str(body.get("name") or "").strip()
                if not name:
                    self._send_json(400, {"error": "name is required"})
                    return
                slot_raw = body.get("slot")
                scale_raw = body.get("scale")
                try:
                    if slot_raw is not None:
                        res = state.cartridges.swap_gpu_slot(
                            name,
                            int(slot_raw),
                            scale=float(scale_raw) if scale_raw is not None else None,
                        )
                        # Invalidate health cache so dashboard reflects fresh Loom state immediately
                        state._health_cache = None
                    else:
                        res = state.cartridges.mount_reference(name)
                    self._send_json(200, {"result": res, "cartridges": state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths)})
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                except (ValueError, TypeError) as e:
                    self._send_json(400, {"error": str(e)})
                except NotImplementedError as e:
                    self._send_json(501, {"error": str(e)})
                except Exception as e:
                    LOG.exception("Cartridge mount/swap failed for %s", name)
                    self._send_json(500, {"error": str(e)})
                return
            if parsed.path == "/fok/cartridges/unmount":
                body = self._read_json_body()
                if body is None:
                    return
                name = str(body.get("name") or "").strip()
                if not name:
                    self._send_json(400, {"error": "name is required"})
                    return
                res = state.cartridges.unmount_reference(name)
                self._send_json(200, {"result": res, "cartridges": state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths)})
                return
            if parsed.path == "/fok/cartridges/clear":
                body = self._read_json_body()
                if body is None:
                    return
                clear_all = bool(body.get("all", False))
                slot_raw = body.get("slot")
                slots_raw = body.get("slots")
                try:
                    if clear_all or (slot_raw is None and slots_raw is None):
                        res = state.cartridges.clear_gpu_slots(clear_all=True)
                    elif slots_raw is not None:
                        if not isinstance(slots_raw, list):
                            raise ValueError("slots must be a list of integers")
                        res = state.cartridges.clear_gpu_slots([int(s) for s in slots_raw])
                    else:
                        res = state.cartridges.clear_gpu_slots([int(slot_raw)])
                    state._health_cache = None
                    self._send_json(200, {"result": res, "cartridges": state.cartridges.snapshot(enable_skills=state.enable_skills, redact_paths=redact_paths)})
                except (ValueError, TypeError) as e:
                    self._send_json(400, {"error": str(e)})
                except NotImplementedError as e:
                    self._send_json(501, {"error": str(e)})
                except Exception as e:
                    LOG.exception("Cartridge slot clear failed")
                    self._send_json(500, {"error": str(e)})
                return
            if parsed.path == "/fok/session/cartridges":
                body = self._read_json_body()
                if body is None:
                    return
                action = str(body.get("action") or "").strip().lower()
                sid = str(body.get("session_id") or self.headers.get("X-FOK-Session") or "default").strip() or "default"
                if action == "release":
                    released = state.session_caps.release(sid)
                    self._send_json(200, {"session": sid, "released": released, "mode": "autopilot"})
                    return
                if action in ("pin", "layer"):
                    name_a = str(body.get("name") or "").strip().lower()
                    sp_a = state.manifest.skill_by_name(name_a) if name_a else None
                    if sp_a is None:
                        self._send_json(400, {"error": f"Unknown active GPU cartridge: {name_a!r}. Available: {state.manifest.skill_names()}"})
                        return
                    name_b = str(body.get("layer_with") or "").strip().lower() or None
                    if name_b is not None:
                        sp_b = state.manifest.skill_by_name(name_b)
                        if sp_b is None:
                            self._send_json(400, {"error": f"Unknown layered GPU cartridge: {name_b!r}. Available: {state.manifest.skill_names()}"})
                            return
                    st = state.session_caps.set_pin(
                        sid,
                        skill_a=sp_a.name,
                        scale_a=float(body["scale"]) if body.get("scale") is not None else None,
                        skill_b=name_b,
                        scale_b=float(body["layer_scale"]) if body.get("layer_scale") is not None else None,
                        mem_scale=float(body.get("mem_scale", 0.0)),
                        inline_code_switch=bool(body.get("inline_code_switch", False)),
                        ttl_s=float(body["ttl_seconds"]) if body.get("ttl_seconds") is not None else None,
                    )
                    self._send_json(200, {"session": sid, "override": st.to_dict(), "mode": "explicit"})
                    return
                self._send_json(400, {"error": f"Unsupported action {action!r}; expected pin, layer, or release"})
                return
            if parsed.path == "/fok/bus":
                body = self._read_json_body()
                if body is None:
                    return
                target = body.get("channel") if body.get("channel") is not None else body.get("name")
                if target is None or "enabled" not in body:
                    self._send_json(400, {"error": "Provide 'channel' (or 'name') and 'enabled' bool"})
                    return
                try:
                    spec = state.probe_bus.set_enabled(target, bool(body["enabled"]))
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                    return
                self._send_json(200, {"channel": spec.to_dict(), "bus": state.probe_bus.snapshot()})
                return
            if parsed.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return

            req_body = self._read_json_body()
            if req_body is None:
                return
            want_stream = bool(req_body.get("stream", False))
            messages = req_body.get("messages") or []
            ctx, write_meta = self._ctx_from_headers()

            base_payload, is_aux = normalize_loom_payload(
                req_body,
                state.upstream_model,
                default_temperature=state.default_temperature,
                default_top_p=state.default_top_p,
            )

            # Phase 3: Zero-training L5 Sensory Audio Input Bus (`input_audio` content parts)
            if has_input_audio(base_payload.get("messages") or []):
                audio_head_hdr = (self.headers.get("X-FOK-Audio-Head") or "").strip() or None
                try:
                    sensory_meta = _prepare_sensory_audio_request(
                        state,
                        req_body,
                        base_payload,
                        head_preference=audio_head_hdr,
                    )
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": f"Sensory audio input failed: {exc}"})
                    return
                if sensory_meta is not None:
                    scope_audio = str(write_meta.get("scope", "default"))
                    LOG.info(
                        "Sensory L5 audio turn: clips=%d heads=%s L%d pos0=%d(k=%d) pos1=%d(k=%d) encode=%.1fms",
                        sensory_meta["clips"],
                        sensory_meta["heads"],
                        sensory_meta["layer"],
                        sensory_meta["pos0"],
                        sensory_meta["k0"],
                        sensory_meta["pos1"],
                        sensory_meta["k1"],
                        sensory_meta["encode_ms"],
                    )
                    state.telemetry.record_passthrough(
                        reason="sensory_audio",
                        scope=scope_audio,
                        skill=sensory_meta["heads"][0] if sensory_meta["heads"] else None,
                        skill_slot=None,
                        skill_source="l5_sensory",
                        query_preview=f"[audio x{sensory_meta['clips']}]",
                    )
                    try:
                        with state.backend.open_passthrough(base_payload, ephemeral=True) as resp:
                            if want_stream:
                                self._stream_passthrough(resp)
                            else:
                                collected = self._collect_non_stream(resp)
                                # If Loom's direct fok_prefill routed text into reasoning_content while content is empty,
                                # promote it cleanly into message.content for standard OpenAI clients.
                                ch0 = (collected.get("choices") or [None])[0]
                                if isinstance(ch0, dict):
                                    m0 = ch0.get("message")
                                    if isinstance(m0, dict) and not (m0.get("content") or "").strip() and (m0.get("reasoning_content") or "").strip():
                                        m0["content"] = m0.pop("reasoning_content")
                                collected["fok_sensory"] = sensory_meta
                                self._send_json(200, collected)
                    except UpstreamHTTPError as e:
                        state.telemetry.record_error("upstream")
                        LOG.error("Upstream sensory audio %d: %s", e.status_code, e.body[:400])
                        self._send_json(e.status_code, {"error": e.body})
                    except Exception as e:
                        state.telemetry.record_error("upstream")
                        LOG.error("Upstream sensory audio error: %s", e)
                        self._send_json(502, {"error": str(e)})
                    return

            norm_msgs = base_payload["messages"]
            if write_meta.get("scope") in ("auto", "default") and (
                (self.headers.get("X-FOK-Scope") or "").strip().lower() in ("", "auto")
            ):
                derived_scope = derive_workspace_scope(norm_msgs)
                if derived_scope:
                    write_meta["scope"] = derived_scope
                    ctx["allowed_scopes"] = [derived_scope, "global"]
            total_prompt_chars = state.log_prefix_diff(norm_msgs, str(write_meta.get("scope", "default")))

            # Agentic Loop Guard: only fresh user turns (non-auxiliary) engage Read+Write FOK!
            is_user_turn = (not is_aux) and bool(norm_msgs) and (norm_msgs[-1].get("role") == "user")
            user_text = extract_effective_user_text(norm_msgs) if is_user_turn else ""

            scope_str = str(write_meta.get("scope", "default"))
            session_hdr = (self.headers.get("X-FOK-Session") or "").strip()
            session_override = state.session_caps.get(session_hdr) if session_hdr else None
            raw_skill_hdr = (self.headers.get("X-Fok-Skill") or "").strip().lower()
            pinned_sk = state.cartridges.pinned_skill
            skill_hdr = raw_skill_hdr if raw_skill_hdr else (pinned_sk or "")

            explicit_skill: SkillSlotSpec | None = None
            explicit_scale_a: float | None = None
            explicit_skill_b: SkillSlotSpec | None = None
            explicit_scale_b: float | None = None
            explicit_source = "header" if raw_skill_hdr else "pinned"

            if raw_skill_hdr and raw_skill_hdr not in ("off", "memory", "auto"):
                na, sa, nb, sb = parse_layered_skill_header(raw_skill_hdr)
                if na:
                    explicit_skill = state.manifest.skill_by_name(na)
                    explicit_scale_a = sa
                if nb:
                    explicit_skill_b = state.manifest.skill_by_name(nb)
                    explicit_scale_b = sb
            elif session_override is not None and raw_skill_hdr not in ("off", "memory"):
                explicit_skill = state.manifest.skill_by_name(session_override.skill_a or "")
                explicit_scale_a = session_override.scale_a
                if session_override.skill_b:
                    explicit_skill_b = state.manifest.skill_by_name(session_override.skill_b)
                    explicit_scale_b = session_override.scale_b
                explicit_source = f"session:{session_override.session_id}"
            elif skill_hdr and skill_hdr not in ("off", "memory", "auto"):
                na, sa, nb, sb = parse_layered_skill_header(skill_hdr)
                if na:
                    explicit_skill = state.manifest.skill_by_name(na)
                    explicit_scale_a = sa
                if nb:
                    explicit_skill_b = state.manifest.skill_by_name(nb)
                    explicit_scale_b = sb

            if not is_user_turn:
                reason = "aux" if is_aux else str(norm_msgs[-1].get("role") if norm_msgs else "empty")
                tool_count, trigger_user_text, tool_names = (
                    analyze_tool_exploration(norm_msgs) if not is_aux else (0, "", [])
                )
                tool_skill: SkillSlotSpec | None = None
                tool_scale_a: float | None = None
                tool_skill_b: SkillSlotSpec | None = None
                tool_scale_b: float | None = None
                tool_skill_source: str | None = None
                tool_prefill_hints: list[str] = []
                if not is_aux and reason == "tool":
                    if skill_hdr in ("off", "memory"):
                        tool_skill = None
                    elif explicit_skill is not None:
                        tool_skill = explicit_skill
                        tool_scale_a = explicit_scale_a
                        tool_skill_b = explicit_skill_b
                        tool_scale_b = explicit_scale_b
                        tool_skill_source = explicit_source
                    elif state.enable_skills and trigger_user_text:
                        carried = state.get_sticky_turn_skill(scope_str, trigger_user_text)
                        if carried is not None:
                            tool_skill = carried
                            tool_skill_source = "tool_carry"

                    # Generalized Probe Bus: optional tool-return phase probe (e.g., ch=15 phase_synthesize)
                    tr_channels = state.probe_bus.active_channels_for_trigger("tool_return")
                    if tr_channels:
                        tr_hits: dict[int, float] = {}
                        for sp_ch in tr_channels:
                            try:
                                tr_hits.update(state.backend.probe_bus(base_payload, channel=sp_ch.channel))
                            except Exception as exc:
                                LOG.debug("tool_return probe_bus ch=%d skipped: %s", sp_ch.channel, exc)
                        tr_res = state.probe_bus.dispatch_hits(
                            "tool_return",
                            tr_hits,
                            {"scope": scope_str, "tool_count": tool_count, "user_text": trigger_user_text},
                        )
                        if tr_res.layer_style:
                            st_spec = state.manifest.skill_by_name(tr_res.layer_style)
                            if st_spec is not None:
                                if tool_skill is None:
                                    tool_skill = st_spec
                                    tool_skill_source = "probe_bus:tool_return"
                                elif st_spec.slot != tool_skill.slot and tool_skill_b is None:
                                    tool_skill_b = st_spec
                        tool_prefill_hints.extend(tr_res.prefill_hints)

                q_prev_tool = (
                    "[redacted]"
                    if state.dashboard_redact_queries
                    else (trigger_user_text.replace("\n", " ").strip()[:80] if tool_skill else "")
                )
                state.telemetry.record_passthrough(
                    reason=reason,
                    scope=scope_str,
                    skill=tool_skill.name if tool_skill else None,
                    skill_slot=tool_skill.slot if tool_skill else None,
                    skill_source=tool_skill_source,
                    query_preview=q_prev_tool,
                )
                if tool_skill is not None:
                    LOG.info(
                        "Tool-loop skill active (%s): skill=%s%s slot=%d scale=%.2f (tools=%d, q=%r)",
                        tool_skill_source,
                        tool_skill.name,
                        f"+{tool_skill_b.name}" if tool_skill_b else "",
                        tool_skill.slot,
                        tool_scale_a if tool_scale_a is not None else tool_skill.scale,
                        tool_count,
                        trigger_user_text[:60],
                    )
                else:
                    LOG.info("Passthrough turn (last_role=%s, aux=%s)", norm_msgs[-1].get("role") if norm_msgs else None, is_aux)
                observe_auto = bool(state.auto_learn and not is_aux and tool_count >= state.auto_learn_min_tools)
                obs: dict[str, Any] = {"content": "", "saw_tool_calls": False, "finish_reason": None, "completed": False}
                tool_prefill = (
                    "<|message_model|><|content_thinking|>\n" + "\n".join(tool_prefill_hints) + "\n"
                    if tool_prefill_hints
                    else None
                )
                try:
                    if tool_skill is not None:
                        replay_kw: dict[str, Any] = {
                            "slot": tool_skill.slot,
                            "scale": tool_scale_a if tool_scale_a is not None else tool_skill.scale,
                        }
                        if tool_skill_b is not None:
                            replay_kw["slot_b"] = tool_skill_b.slot
                            replay_kw["scale_b"] = tool_scale_b if tool_scale_b is not None else tool_skill_b.scale
                        if tool_prefill is not None:
                            replay_kw["fok_prefill"] = tool_prefill
                        stream_ctx = state.backend.open_adapter_replay(base_payload, **replay_kw)
                    elif tool_prefill is not None:
                        stream_ctx = state.backend.open_adapter_replay(
                            base_payload,
                            slot=state.memory_slot_id,
                            scale=0.0,
                            fok_prefill=tool_prefill,
                        )
                    else:
                        stream_ctx = state.backend.open_passthrough(base_payload, ephemeral=is_aux)
                    with stream_ctx as resp:
                        if want_stream:
                            self._stream_passthrough(resp, observer=obs if observe_auto else None)
                        else:
                            collected = self._collect_non_stream(resp)
                            self._send_json(200, collected)
                            if observe_auto:
                                ch0 = (collected.get("choices") or [{}])[0]
                                msg0 = ch0.get("message") or {}
                                obs["content"] = str(msg0.get("content") or "")
                                obs["saw_tool_calls"] = bool(msg0.get("tool_calls"))
                                obs["finish_reason"] = ch0.get("finish_reason")
                                obs["completed"] = True
                except UpstreamHTTPError as e:
                    state.telemetry.record_error("upstream")
                    LOG.error("Upstream passthrough %d: %s", e.status_code, e.body[:400])
                    self._send_json(e.status_code, {"error": e.body})
                except Exception as e:
                    state.telemetry.record_error("upstream")
                    LOG.error("Upstream passthrough error: %s", e)
                    self._send_json(502, {"error": str(e)})
                else:
                    if (
                        observe_auto
                        and obs["completed"]
                        and not obs["saw_tool_calls"]
                        and obs["finish_reason"] in (None, "stop")
                        and len(obs["content"].strip()) >= state.auto_learn_min_chars
                    ):
                        LOG.info(
                            "Auto-learn [auto_explore] queued after %d tool step(s) (%d chars summary)",
                            tool_count, len(obs["content"].strip()),
                        )
                        state.begin_pending_write()
                        state.start_background_auto_learn(
                            trigger_user_text,
                            obs["content"],
                            tool_count,
                            tool_names,
                            ctx,
                            write_meta,
                        )
                return

            # Previous-write -> next-read ordering barrier
            state.wait_for_pending_writes()
            with state.write_lock:
                has_mem = state.store.has_active_memories(ctx)

            use_gpu_skill_gate = bool(state.enable_skills and skill_hdr != "off" and explicit_skill is None and skill_hdr != "memory")

            try:
                probe = state.backend.probe_turn(
                    base_payload,
                    has_memories=has_mem,
                    enable_skill_gate=use_gpu_skill_gate,
                    manifest=state.manifest,
                )
            except UpstreamHTTPError as e:
                state.telemetry.record_error("upstream")
                LOG.error("Upstream %d on keys=%s roles=%s body=%s", e.status_code, sorted(base_payload.keys()), [m.get("role") for m in messages], e.body[:500])
                self._send_json(e.status_code, {"error": e.body})
                return
            except Exception as e:
                state.telemetry.record_error("upstream")
                LOG.error("Upstream probe failed: %s", e)
                self._send_json(502, {"error": str(e)})
                return

            sig = probe.signal
            did_read = sig.did_read
            did_write = sig.did_write
            routed_cat = sig.routed_category
            gpu_skill = sig.skill
            sig_ms = sig.latency_ms

            # Explicit (header, per-session, or dashboard-pinned) skills compose with Read/Write FOK instead of being dropped!
            chosen_skill: SkillSlotSpec | None = None
            chosen_scale_a: float | None = None
            layered_skill: SkillSlotSpec | None = None
            layered_scale_b: float | None = None
            skill_source = "pass0_gpu"
            if explicit_skill is not None:
                chosen_skill = explicit_skill
                chosen_scale_a = explicit_scale_a
                layered_skill = explicit_skill_b
                layered_scale_b = explicit_scale_b
                skill_source = explicit_source
            elif (not did_read and not did_write) and gpu_skill is not None:
                chosen_skill = gpu_skill
                if sig.style_skill is not None and sig.style_skill.slot != gpu_skill.slot:
                    layered_skill = sig.style_skill

            # Generalized Probe Bus: optional Turn-Entry (`pass0`) sidecar / hint / style channels
            bus_prefill_hints: list[str] = []
            pass0_bus_channels = state.probe_bus.active_channels_for_trigger("pass0")
            if pass0_bus_channels:
                bus_hits = dict(sig.bus_hits)
                if not bus_hits and state.backend.capabilities().extra.get("supports_probe_bus"):
                    try:
                        bus_hits.update(state.backend.probe_bus(base_payload))
                    except Exception as exc:
                        LOG.debug("pass0 probe_bus skipped: %s", exc)
                bus_res = state.probe_bus.dispatch_hits(
                    "pass0",
                    bus_hits,
                    {"scope": scope_str, "user_text": user_text},
                )
                if bus_res.layer_style and layered_skill is None:
                    st_spec = state.manifest.skill_by_name(bus_res.layer_style)
                    if st_spec is not None and (chosen_skill is None or st_spec.slot != chosen_skill.slot):
                        if chosen_skill is None:
                            chosen_skill = st_spec
                            skill_source = "probe_bus:pass0"
                        else:
                            layered_skill = st_spec
                bus_prefill_hints.extend(bus_res.prefill_hints)

            # Record active skill for this user turn so subsequent tool-loop turns carry it forward!
            state.set_sticky_turn_skill(scope_str, chosen_skill.name if chosen_skill else None, user_text)

            # Query any mounted .fokpkg v2 reference/hybrid cartridges
            ref_block, ref_meta = state.cartridges.retrieve_reference_context(
                user_text,
                active_skill=chosen_skill.name if chosen_skill else None,
            )

            q_prev = "[redacted]" if state.dashboard_redact_queries else user_text.replace("\n", " ").strip()[:80]
            skill_label = (
                f"{chosen_skill.name}+{layered_skill.name}"
                if (chosen_skill and layered_skill)
                else (chosen_skill.name if chosen_skill else None)
            )
            turn_seq = state.telemetry.record_probe(
                sig.quadrant,
                sig_ms,
                skill_label if skill_label else (f"ref:{ref_meta[0]['cartridge']}" if ref_meta else None),
                did_read=did_read,
                did_write=did_write,
                category=routed_cat,
                skill_slot=chosen_skill.slot if chosen_skill else None,
                skill_source=skill_source if chosen_skill else ("ref_cartridge" if ref_meta else None),
                in_pass=bool(chosen_skill and not ref_block and not bus_prefill_hints and sig.skill_applied_in_pass and skill_source == "pass0_gpu"),
                scope=str(write_meta.get("scope", "default")),
                query_preview=q_prev,
            )
            roles_summary = ",".join(f"{str(m.get('role','?'))[0]}:{len(extract_user_text(m))}" for m in norm_msgs[-6:])
            ref_tags = [
                f"{m['cartridge']}({m['gate_score']:+.2f})" if m.get("gate_score") is not None else m["cartridge"]
                for m in ref_meta
            ]
            LOG.info(
                "FOK signal: tok=%s R=%d W=%d cat=%s skill=%s(%s) refs=%s (%.1f ms, has_mem=%s, scope=%s, msgs=%d[%s], tools=%d, q=%r)",
                sig.raw_token, int(did_read), int(did_write), routed_cat,
                skill_label,
                skill_source if chosen_skill else "-",
                ref_tags,
                sig_ms, has_mem, scope_str, len(norm_msgs), roles_summary,
                len(base_payload.get("tools") or []), user_text[:60],
            )

            # KV-cache-safe reference & Probe Bus hint injection via `fok_prefill` tail block
            extra_blocks = [b for b in ([ref_block] if ref_block else []) + bus_prefill_hints if b]
            ref_prefill = (
                "<|message_model|><|content_thinking|>\n"
                + "\n".join(extra_blocks)
                + "\nUse the grounded reference/context above where directly relevant, think carefully, and answer the user directly.\n"
                if extra_blocks
                else None
            )

            # Helper building optional parallel-layer kwargs (only passed when layered so legacy mocks remain compatible)
            def _layer_kwargs(base_slot: int, base_scale: float, *, add_mem: bool = False) -> dict[str, Any]:
                kw: dict[str, Any] = {"slot": base_slot, "scale": base_scale}
                if layered_skill is not None and layered_skill.slot != base_slot:
                    kw["slot_b"] = layered_skill.slot
                    kw["scale_b"] = layered_scale_b if layered_scale_b is not None else layered_skill.scale
                if add_mem and base_slot != state.memory_slot_id and state.backend.capabilities().extra.get("supports_layering"):
                    kw["mem_scale"] = state.memory_slot_scale
                return kw

            # Quadrant (0, 0): Hybrid / Skill Dispatch, Reference-Only Cartridge, OR Zero-Copy Silent Passthrough
            if not did_read and not did_write:
                if chosen_skill is not None and (bool(extra_blocks) or not (sig.skill_applied_in_pass and skill_source == "pass0_gpu")):
                    probe.close()
                    t_rep = time.perf_counter()
                    eff_sc_a = chosen_scale_a if chosen_scale_a is not None else chosen_skill.scale
                    try:
                        with state.backend.open_adapter_replay(
                            base_payload,
                            **_layer_kwargs(chosen_skill.slot, eff_sc_a),
                            fok_prefill=ref_prefill,
                        ) as resp_sk:
                            LOG.info(
                                "FOK Skill/Hybrid Dispatch (%s): skill=%s slot=%d scale=%.2f refs=%s (probe=%.1f ms, open=%.1f ms, q=%r)",
                                skill_source, skill_label, chosen_skill.slot, eff_sc_a,
                                [m["cartridge"] for m in ref_meta] if ref_meta else [],
                                sig_ms, (time.perf_counter() - t_rep) * 1000.0, user_text[:60],
                            )
                            if want_stream:
                                self._stream_passthrough(resp_sk)
                            else:
                                self._send_json(200, self._collect_non_stream(resp_sk))
                    except UpstreamHTTPError as e:
                        state.telemetry.record_error("upstream")
                        self._send_json(e.status_code, {"error": e.body})
                    except Exception as e:
                        state.telemetry.record_error("upstream")
                        self._send_json(502, {"error": str(e)})
                    return

                if extra_blocks and chosen_skill is None:
                    probe.close()
                    try:
                        with state.backend.open_adapter_replay(
                            base_payload,
                            slot=state.memory_slot_id,
                            scale=0.0,
                            fok_prefill=ref_prefill,
                        ) as resp_ref:
                            LOG.info(
                                "FOK Ref-Only Cartridge Dispatch (KV-safe fok_prefill): refs=%s (probe=%.1f ms, q=%r)",
                                [(m["cartridge"], m["count"]) for m in ref_meta],
                                sig_ms, user_text[:60],
                            )
                            if want_stream:
                                self._stream_passthrough(resp_ref)
                            else:
                                self._send_json(200, self._collect_non_stream(resp_ref))
                    except UpstreamHTTPError as e:
                        state.telemetry.record_error("upstream")
                        self._send_json(e.status_code, {"error": e.body})
                    except Exception as e:
                        state.telemetry.record_error("upstream")
                        self._send_json(502, {"error": str(e)})
                    return

                # Either pure (0,0) OR backend already applied the skill cartridge in-pass (zero replay!)
                active_stream, active_prebuf, _ = self._maybe_intercept_end_thinking(
                    probe.stream,
                    base_payload=base_payload,
                    user_text=user_text,
                    scope_str=scope_str,
                    prebuffered=probe.prebuffered_sse,
                    active_slot=chosen_skill.slot if chosen_skill else None,
                    active_scale=(chosen_scale_a if chosen_scale_a is not None else chosen_skill.scale) if chosen_skill else 0.0,
                )
                if want_stream:
                    self._stream_passthrough(active_stream, prebuffered=active_prebuf)
                else:
                    try:
                        def _iter_all():
                            if active_prebuf:
                                yield from active_prebuf
                            yield from active_stream
                        self._send_json(200, self._collect_non_stream(_iter_all()))
                    finally:
                        active_stream.close()
                return

            # Close token-0 probe stream immediately for (1,0), (0,1), or (1,1)
            probe.close()

            # Protect agentic tool-calling and deep-context (>24K chars) (0,1) write-only turns from
            # Slot 0 CoT drift (Slot 0 was trained on <=1.2K chat dialogues to emit <memory_op> tags).
            skip_slot0_write_only = (not did_read) and did_write and (bool(base_payload.get("tools")) or total_prompt_chars > 24000)

            if did_read:
                qres = state.store.query_by_category(routed_cat or "project_state", user_text, ctx)
                surf_ids = [m["id"] for m in qres["memories"]]
                state.telemetry.attach_surfaced(turn_seq, surf_ids)
                LOG.info("Read-FOK surfaced %d/%d memories: %s", qres["n_surfaced"], qres["n_total_active"], surf_ids)
                write_note = " Durable updates/deletions from this turn are being saved automatically." if did_write else ""
                fok_prefill = (
                    f"<|message_model|><|content_thinking|>\n"
                    f"[Relevant user memories inserted: {json.dumps(qres)}]\n"
                    f"Use these memories where relevant,{write_note} think briefly, and answer the user directly.\n"
                )
            else:
                fok_prefill = (
                    "<|message_model|><|content_thinking|>\n"
                    "[Persistent memory active: durable facts from this turn are being saved automatically in the background into cross-session memory.]\n"
                    "Do not claim you lack persistent memory and do not manually write memory files unless asked; acknowledge concisely and continue helping the user.\n"
                )

            if extra_blocks:
                fok_prefill += "\n".join(extra_blocks) + "\n"

            if did_write:
                state.begin_pending_write()

            inline_buf = ""
            write_dispatched = False
            replay_base = base_payload
            try:
                if chosen_skill is not None:
                    # Compose Read/Write-FOK memories (`fok_prefill`) WITH the active pinned/header/layered Skill Cartridge!
                    eff_sc_a = chosen_scale_a if chosen_scale_a is not None else chosen_skill.scale
                    LOG.info(
                        "FOK Memory + Skill Composed (%s): R=%d W=%d skill=%s slot=%d scale=%.2f refs=%s",
                        skill_source, int(did_read), int(did_write), skill_label,
                        chosen_skill.slot, eff_sc_a, [m["cartridge"] for m in ref_meta] if ref_meta else [],
                    )
                    replay_ctx = state.backend.open_adapter_replay(
                        replay_base,
                        **_layer_kwargs(chosen_skill.slot, eff_sc_a, add_mem=bool(did_read and total_prompt_chars <= 48000)),
                        fok_prefill=fok_prefill,
                    )
                elif skip_slot0_write_only:
                    LOG.info("Write-FOK (0,1) zero-scale replay with memory note (tools=%s, chars=%d) + async extractor", bool(base_payload.get("tools")), total_prompt_chars)
                    replay_ctx = state.backend.open_adapter_replay(
                        replay_base,
                        slot=state.memory_slot_id,
                        scale=0.0,
                        fok_prefill=fok_prefill,
                    )
                elif did_read and total_prompt_chars > 48000:
                    # Deep-context Read-FOK: inject grounded memories via fok_prefill without Slot 0 logit shift
                    LOG.info("Read-FOK deep-context replay (chars=%d): fok_prefill with scale=0.0", total_prompt_chars)
                    replay_ctx = state.backend.open_adapter_replay(
                        replay_base,
                        slot=state.memory_slot_id,
                        scale=0.0,
                        fok_prefill=fok_prefill,
                    )
                else:
                    replay_ctx = state.backend.open_adapter_replay(
                        replay_base,
                        slot=state.memory_slot_id,
                        scale=state.memory_slot_scale,
                        fok_prefill=fok_prefill,
                    )
                with replay_ctx as resp2:
                    if want_stream:
                        if not did_write:
                            self._stream_passthrough(resp2)
                        else:
                            self.send_response(200)
                            self._send_cors_headers()
                            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            in_mem_op = {"reasoning_content": False, "content": False}
                            pending_tag = {"reasoning_content": "", "content": ""}
                            try:
                                for raw_line in resp2:
                                    s = raw_line.decode("utf-8", "ignore").strip()
                                    if not s.startswith("data:") or s[5:].strip() == "[DONE]":
                                        self.wfile.write(raw_line)
                                        self.wfile.flush()
                                        continue
                                    obj = json.loads(s[5:].strip())
                                    ch = (obj.get("choices") or [None])[0]
                                    d = (ch.get("delta") or {}) if ch else {}
                                    touched = False
                                    drop_chunk = False
                                    for fld in ("reasoning_content", "content"):
                                        txt = d.get(fld)
                                        if not txt:
                                            continue
                                        touched = True
                                        inline_buf += txt
                                        if in_mem_op[fld]:
                                            end_pos = txt.find("</memory_op>")
                                            if end_pos >= 0:
                                                in_mem_op[fld] = False
                                                rem = txt[end_pos + len("</memory_op>"):]
                                                if rem:
                                                    d[fld] = rem
                                                else:
                                                    d.pop(fld, None)
                                                    drop_chunk = True
                                            else:
                                                d.pop(fld, None)
                                                drop_chunk = True
                                            continue
                                        combined = pending_tag[fld] + txt
                                        pending_tag[fld] = ""
                                        tag_pos = combined.find("<memory_op>")
                                        if tag_pos >= 0:
                                            before = combined[:tag_pos]
                                            after = combined[tag_pos + len("<memory_op>"):]
                                            end_pos = after.find("</memory_op>")
                                            if end_pos >= 0:
                                                emit = (before + after[end_pos + len("</memory_op>"):]).rstrip("\n")
                                            else:
                                                in_mem_op[fld] = True
                                                emit = before.rstrip("\n")
                                            if emit:
                                                d[fld] = emit
                                            else:
                                                d.pop(fld, None)
                                                drop_chunk = True
                                            continue
                                        hold = 0
                                        for k in range(1, min(len("<memory_op>"), len(combined)) + 1):
                                            if "<memory_op>".startswith(combined[-k:]):
                                                hold = k
                                        if hold:
                                            pending_tag[fld] = combined[-hold:]
                                            emit = combined[:-hold]
                                        else:
                                            emit = combined
                                        if emit:
                                            d[fld] = emit
                                        else:
                                            d.pop(fld, None)
                                            drop_chunk = True
                                    if not touched:
                                        self.wfile.write(raw_line)
                                        self.wfile.flush()
                                    elif not drop_chunk or d:
                                        self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                                        self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                state.telemetry.record_error("disconnect")
                    else:
                        out_obj = self._collect_non_stream(resp2)
                        msg = (out_obj.get("choices") or [{}])[0].get("message") or {}
                        inline_buf = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
                        if did_write:
                            for fld in ("reasoning_content", "content"):
                                if msg.get(fld) and "<memory_op>" in msg[fld]:
                                    msg[fld] = re.sub(r"\s*<memory_op>.*?</memory_op>\s*", "", msg[fld], flags=re.DOTALL).strip()
                        self._send_json(200, out_obj)

                if did_write:
                    m_op = re.search(r"<memory_op>(.*?)</memory_op>", inline_buf, flags=re.DOTALL)
                    if m_op:
                        t_in = time.perf_counter()
                        ops = parse_ops_resilient(m_op.group(1))
                        if ops:
                            with state.write_lock:
                                state.commit_ops(ops, ctx, write_meta, source="inline_adapter", elapsed_ms=(time.perf_counter() - t_in) * 1000)
                            state.end_pending_write()
                            write_dispatched = True
                            return
                    write_ctx = build_write_context(norm_msgs)
                    state.start_background_extractor(write_ctx, ctx, write_meta)
                    write_dispatched = True
            except UpstreamHTTPError as e:
                state.telemetry.record_error("upstream")
                self._send_json(e.status_code, {"error": e.body})
            finally:
                if did_write and not write_dispatched:
                    state.end_pending_write()

    return Handler


def build_proxy_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if ap is None:
        ap = argparse.ArgumentParser(description="Looped FOK OpenAI-Compatible Memory Proxy")
    ap.add_argument("--config", default=None, help="Optional JSON/TOML serve configuration file")
    ap.add_argument("--backend", default="loom", choices=["loom", "mlx", "llamacpp"], help="Inference backend (default: loom)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--upstream", default="http://127.0.0.1:8189")
    ap.add_argument("--model", default="inkling-stage-e", help="Upstream model id (or HF/local MLX model path for --backend mlx)")
    ap.add_argument("--fok-bank", default=None, help="Path to fok_bank_coding.gguf (required for in-process --backend mlx)")
    ap.add_argument("--fok-adapter", default=None, help="Path to Post-Coda adapter or 4-slot skill bank GGUF (for --backend mlx)")
    ap.add_argument("--public-model", default="inkling-fok-memory", help="Public OpenAI model id")
    ap.add_argument("--store", default=str(Path.home() / ".local/share/looped-fok/memories.db"))
    ap.add_argument("--bank-manifest", default=None, help="Path to JSON/TOML bank manifest (slots + optional SHA-256 artifacts)")
    ap.add_argument("--verify-artifacts", action="store_true", help="Fail closed at startup if any manifest artifact SHA-256 fails")
    ap.add_argument("--top-k", type=int, default=8, help="Max memories surfaced per Read-FOK turn (SQLite backend)")
    ap.add_argument("--write-top-k", type=int, default=12, help="Max candidate memories shown to Write-FOK extractor")
    ap.add_argument("--default-temperature", type=float, default=None, help="Fallback temperature when client omits it")
    ap.add_argument("--default-top-p", type=float, default=None, help="Fallback top_p when client omits it")
    ap.add_argument("--enable-skills", action="store_true", help="Enable Multi-Slot Skill Dispatch")
    ap.add_argument("--cartridge-dir", default=None, help="Directory of hot-swappable .fokpkg v2 cartridge bundles")
    ap.add_argument("--loom-deploy-json", default=None, help="Active Loom deployment JSON path (enables live zero-restart GPU slot hot-swap)")
    ap.add_argument(
        "--auto-learn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Automatically distill durable memories after multi-step tool exploration turns (default: enabled)",
    )
    ap.add_argument("--auto-learn-min-tools", type=int, default=2, help="Min tool results since last user turn for auto-learn (default: 2)")
    ap.add_argument("--auto-learn-min-chars", type=int, default=240, help="Min assistant summary length in chars for auto-learn (default: 240)")
    ap.add_argument("--reader", choices=["mlp", "lin"], default="mlp")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key (or set LOOPED_FOK_API_KEY)")
    ap.add_argument("--cors-origin", default=None, help="Optional Access-Control-Allow-Origin header")
    ap.add_argument("--dashboard", action="store_true", help="Enable optional NERV-styled live observatory UI at /dashboard")
    ap.add_argument("--dashboard-redact", action="store_true", help="Redact user query previews in dashboard turn telemetry")
    ap.add_argument("--log-level", default="INFO")
    return ap


def run_proxy_from_args(args: argparse.Namespace) -> None:
    cfg: dict[str, Any] = {}
    if getattr(args, "config", None):
        cfg = load_config_file(args.config)

    def _opt(name: str, default: Any = None) -> Any:
        val = getattr(args, name, None)
        if val is not None and val != default:
            return val
        return cfg.get(name, val if val is not None else default)

    log_level = str(_opt("log_level", "INFO")).upper()
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO), format="%(asctime)s [%(levelname)s] %(message)s")

    manifest_path = _opt("bank_manifest", None)
    manifest = BankManifest.from_file(manifest_path) if manifest_path else BankManifest.default()
    if getattr(args, "verify_artifacts", False) or cfg.get("verify_artifacts", False):
        base_dir = Path(manifest_path).parent if manifest_path else Path.cwd()
        verified = manifest.verify_artifacts(base_dir=base_dir)
        LOG.info("Verified %d sidecar artifact(s) from manifest %s", len(verified), manifest.name)

    backend_kind = str(_opt("backend", "loom"))
    upstream = str(_opt("upstream", "http://127.0.0.1:8189"))
    model = str(_opt("model", "inkling-stage-e"))
    reader = str(_opt("reader", "mlp"))
    if backend_kind == "mlx":
        fok_bank = _opt("fok_bank", None)
        fok_adapter = _opt("fok_adapter", None)
        # Allow resolving fok_bank / fok_adapter automatically from manifest artifacts when omitted
        if (not fok_bank or not fok_adapter) and manifest.artifacts:
            base_dir = Path(manifest_path).parent if manifest_path else Path.cwd()
            for art in manifest.artifacts:
                p_art = Path(art.path).expanduser()
                if not p_art.is_absolute():
                    p_art = (base_dir / p_art).resolve()
                if not fok_bank and art.role == "fok_bank":
                    fok_bank = str(p_art)
                if not fok_adapter and art.role in ("adapter_bank", "slot0_memory"):
                    fok_adapter = str(p_art)
        backend = create_backend(
            "mlx",
            model_path=model,
            fok_bank_path=fok_bank,
            fok_adapter_path=fok_adapter,
            alpha=manifest.alpha,
            reader=reader,
            model_name=str(_opt("public_model", "inkling-fok-memory")),
        )
    else:
        loom_kwargs: dict[str, Any] = {
            "base_url": upstream,
            "model": model,
            "alpha": manifest.alpha,
            "reader": reader,
            "scope": manifest.scope,
        }
        loom_deploy = _opt("loom_deploy_json", None)
        if backend_kind == "loom" and loom_deploy:
            loom_kwargs["deploy_json"] = loom_deploy
        backend = create_backend(backend_kind, **loom_kwargs)

    api_key = _opt("api_key", None) or os.environ.get("LOOPED_FOK_API_KEY") or None
    auto_learn_arg = getattr(args, "auto_learn", None)
    auto_learn = bool(auto_learn_arg) if auto_learn_arg is not None else bool(cfg.get("auto_learn", True))
    state = FOKProxyState(
        upstream,
        model,
        str(_opt("public_model", "inkling-fok-memory")),
        str(_opt("store", str(Path.home() / ".local/share/looped-fok/memories.db"))),
        alpha=manifest.alpha,
        reader=reader,
        top_k=int(_opt("top_k", 8)),
        write_top_k=int(_opt("write_top_k", 12)),
        default_temperature=_opt("default_temperature", None),
        default_top_p=_opt("default_top_p", None),
        enable_skills=bool(getattr(args, "enable_skills", False) or cfg.get("enable_skills", False)),
        backend=backend,
        manifest=manifest,
        api_key=api_key,
        cors_origin=_opt("cors_origin", None),
        enable_dashboard=bool(getattr(args, "dashboard", False) or cfg.get("dashboard", False)),
        dashboard_redact_queries=bool(getattr(args, "dashboard_redact", False) or cfg.get("dashboard_redact", False)),
        auto_learn=auto_learn,
        auto_learn_min_tools=int(_opt("auto_learn_min_tools", 2)),
        auto_learn_min_chars=int(_opt("auto_learn_min_chars", 240)),
        cartridge_dir=_opt("cartridge_dir", None),
    )

    host = str(_opt("host", "127.0.0.1"))
    port = int(_opt("port", 8190))
    srv = ThreadingHTTPServer((host, port), make_handler(state))

    def _graceful_stop(signum, _frame) -> None:
        LOG.info("Received signal %d — shutting down HTTP server and draining pending writes...", signum)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _graceful_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _graceful_stop)

    LOG.info(
        "Looped FOK proxy listening on http://%s:%d -> %s [%s] (model=%s, store=%s, active=%d, skills=%s, auto_learn=%s, dashboard=%s)",
        host, port, upstream, backend.capabilities().name, model, state.store_path,
        len(state.store.all_active_unfiltered()), state.manifest.skill_names() if state.enable_skills else "off",
        "on" if state.auto_learn else "off",
        f"http://{host}:{port}/dashboard" if state.enable_dashboard else "off",
    )
    try:
        srv.serve_forever()
    finally:
        state.close()
        srv.server_close()
        LOG.info("Looped FOK proxy stopped cleanly.")


def main(argv: list[str] | None = None) -> None:
    ap = build_proxy_parser()
    args = ap.parse_args(argv)
    run_proxy_from_args(args)


if __name__ == "__main__":
    main()
