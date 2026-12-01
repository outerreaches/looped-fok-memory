"""
Loom 0.3.0 HTTP+SSE Backend (`looped_fok.backends.loom`).

Implements `FOKBackend` against a Loom 0.3.0 server (`loom-serve`) hosting Inkling 2 Mini
with the 9-tensor FOK bank (`magic=0x6`) and 1- or 4-slot Post-Coda SwiGLU bank (`magic=0x7`).

Design guarantees:
  - Immediate TCP socket shutdown on SSE cancellation / token-0 abort so Loom stops generating
    promptly when a client disconnects or a Pass-0 probe triggers a KV-cached replay.
  - Zero-copy `(0, 0)` passthrough with automatic stripping of literal leading `<|content_thinking|>`.
  - Clean separation of Loom wire quirks (`fok_ctrl`, `fok_prefill`, sentinel tokens `200011..200027`)
    from the engine-agnostic proxy.
"""

from __future__ import annotations

import http.client
import json
import ssl
import time
from typing import Any, Iterator
from urllib.parse import urlparse

from ..manifest import BankManifest, SkillSlotSpec
from ..store import CATEGORY_LIST
from .base import (
    BackendCapabilities,
    ByteLineStream,
    FOKBackend,
    FOKSignal,
    ProbeStreamResult,
    UpstreamHTTPError,
)

PF_MM = "<|message_model|>"

# token -> (did_read, did_write, routed_category)
UNIFIED_TOKENS: dict[str, tuple[bool, bool, str | None]] = {
    **{f"<|unused_{200011 + i}|>": (True, False, cat) for i, cat in enumerate(CATEGORY_LIST)},
    "<|unused_200016|>": (False, True, None),
    **{f"<|unused_{200017 + i}|>": (True, True, cat) for i, cat in enumerate(CATEGORY_LIST)},
}


def pack_ctrl(
    alpha: float,
    vec_id: int = 1,
    gate_mode: int = 1,
    scope: int = 6,
    reader_slot: int = 0,
    is_lin: int = 0,
) -> int:
    """Pack Stage D.2 / Stage H 32-bit `fok_ctrl` control word (magic=0x6)."""
    aq = max(0, min(8191, int(round(alpha * 256.0))))
    val = (
        (0x6 << 28)
        | ((scope & 0xF) << 24)
        | ((gate_mode & 0xF) << 20)
        | ((vec_id & 0xF) << 16)
        | ((reader_slot & 0x3) << 14)
        | ((is_lin & 0x1) << 13)
        | aq
    )
    return val - 0x100000000 if val >= 0x80000000 else val


def pack_adapter_ctrl(scale: float = 1.0, slot: int = 0) -> int:
    """Pack Stage E / Multi-Slot 32-bit `fok_ctrl` word (magic=0x7) enabling Post-Coda SwiGLU `slot`."""
    aq = max(0, min(8191, int(round(scale * 256.0))))
    val = (0x7 << 28) | ((slot & 0x3) << 16) | aq
    return val - 0x100000000 if val >= 0x80000000 else val


def inspect_delta_signal(delta: dict[str, Any]) -> tuple[str | None, bool, bool, str | None]:
    """Inspect a streaming delta chunk for unified Read/Write quadrant sentinel tokens."""
    txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
    if not txt:
        return None, False, False, None
    for tok_s, (dr, dw, cat) in UNIFIED_TOKENS.items():
        if tok_s in txt:
            return tok_s, dr, dw, cat
    return None, False, False, None


def inspect_skill_token(
    delta: dict[str, Any],
    skill_tokens: dict[str, SkillSlotSpec],
) -> SkillSlotSpec | None:
    """Detect on-GPU Pass-0 skill sentinel token emitted at token 0 (Stage H)."""
    txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
    if not txt:
        return None
    for tok_s, spec in skill_tokens.items():
        if tok_s in txt:
            return spec
    return None


def strip_leading_thinking_tag(prebuf: list[bytes]) -> list[bytes]:
    """Remove a literal leading `<|content_thinking|>` tag from Quadrant (0,0) prebuffered SSE deltas."""
    tag = "<|content_thinking|>"
    out: list[bytes] = []
    stripped = False
    for raw in prebuf:
        if not stripped:
            s = raw.decode("utf-8", "ignore").strip()
            if s.startswith("data:") and s[5:].strip() != "[DONE]":
                try:
                    obj = json.loads(s[5:].strip())
                    ch = (obj.get("choices") or [None])[0]
                    d = ch.get("delta") if ch else None
                    if isinstance(d, dict):
                        changed = False
                        for k in ("reasoning_content", "content"):
                            v = d.get(k)
                            if isinstance(v, str) and v.startswith(tag):
                                d[k] = v[len(tag):]
                                changed = True
                        if changed:
                            stripped = True
                            out.append(("data: " + json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
                            continue
                except Exception:
                    pass
        out.append(raw)
    return out


class _HTTPResponseLineStream(ByteLineStream):
    """Wraps an `http.client.HTTPResponse`; supports resuming after `break` and closes TCP socket immediately on `.close()`."""

    def __init__(self, conn: http.client.HTTPConnection, resp: http.client.HTTPResponse) -> None:
        self._conn = conn
        self._resp = resp
        self._closed = False

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        try:
            line = self._resp.readline()
        except Exception:
            self.close()
            raise
        if not line:
            self.close()
            raise StopIteration
        return line

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._resp.close()
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass


class LoomBackend(FOKBackend):
    """HTTP+SSE backend for Loom 0.3.0 (`loom-serve`) hosting Inkling 2 Mini."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8189",
        model: str = "inkling-stage-e",
        *,
        alpha: float = 0.35,
        reader: str = "mlp",
        scope: int = 6,
        timeout: float = 1800.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.alpha = alpha
        self.reader = reader
        self.scope = scope
        self.timeout = timeout
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid upstream Loom URL: {base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")

        is_lin = 1 if reader == "lin" else 0
        self.ctrl_rw = pack_ctrl(alpha, vec_id=1, gate_mode=1, scope=scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_write_only = pack_ctrl(0.0, vec_id=1, gate_mode=7, scope=scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_rw_skill = pack_ctrl(alpha, vec_id=1, gate_mode=9, scope=scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_write_only_skill = pack_ctrl(0.0, vec_id=1, gate_mode=15, scope=scope, reader_slot=0, is_lin=is_lin)

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="loom",
            supports_native_skill_activation=False,
            supports_sentinel_protocol=True,
            supports_multimodal=True,
            supports_prefix_cache=True,
            extra={"base_url": self.base_url, "model": self.model, "scope": self.scope},
        )

    def _connect(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = self.timeout if timeout is None else timeout
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=t, context=ssl.create_default_context())
        return http.client.HTTPConnection(self._host, self._port, timeout=t)

    def _post_stream(self, payload: dict[str, Any]) -> _HTTPResponseLineStream:
        body = json.dumps(payload).encode("utf-8")
        conn = self._connect()
        try:
            conn.request(
                "POST",
                f"{self._base_path}/v1/chat/completions",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
        except Exception:
            conn.close()
            raise
        if resp.status >= 400:
            err_body = resp.read().decode("utf-8", "ignore")
            resp.close()
            conn.close()
            raise UpstreamHTTPError(resp.status, err_body)
        return _HTTPResponseLineStream(conn, resp)

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        t0 = time.perf_counter()
        conn = self._connect(timeout=timeout)
        try:
            for path in ("/readyz", "/v1/models", "/v1/status"):
                conn.request("GET", f"{self._base_path}{path}", headers={"Connection": "close"})
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "ignore")
                status = resp.status
                resp.close()
                conn.close()
                if status < 400:
                    return {
                        "ok": True,
                        "backend": "loom",
                        "endpoint": f"{self.base_url}{path}",
                        "http_status": status,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "detail": raw[:200],
                    }
                conn = self._connect(timeout=timeout)
            return {"ok": False, "backend": "loom", "error": "no healthy status endpoint responded"}
        except Exception as exc:
            try:
                conn.close()
            except Exception:
                pass
            return {"ok": False, "backend": "loom", "error": str(exc)}

    def open_passthrough(self, payload: dict[str, Any]) -> ByteLineStream:
        req = dict(payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = True
        return self._post_stream(req)

    def probe_turn(
        self,
        base_payload: dict[str, Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> ProbeStreamResult:
        probe_payload = dict(base_payload)
        probe_payload["model"] = probe_payload.get("model") or self.model
        probe_payload["stream"] = True
        probe_payload["fok_prefill"] = PF_MM
        if enable_skill_gate:
            probe_payload["fok_ctrl"] = self.ctrl_rw_skill if has_memories else self.ctrl_write_only_skill
        else:
            probe_payload["fok_ctrl"] = self.ctrl_rw if has_memories else self.ctrl_write_only

        t0 = time.perf_counter()
        stream = self._post_stream(probe_payload)
        prebuf: list[bytes] = []
        sig_tok: str | None = None
        did_read = False
        did_write = False
        routed_cat: str | None = None
        gpu_skill: SkillSlotSpec | None = None
        skill_toks = manifest.skill_tokens() if enable_skill_gate else {}

        try:
            for raw_line in stream:
                prebuf.append(raw_line)
                s = raw_line.decode("utf-8", "ignore").strip()
                if not s.startswith("data:"):
                    continue
                ds = s[5:].strip()
                if ds == "[DONE]":
                    break
                obj = json.loads(ds)
                ch = (obj.get("choices") or [None])[0]
                if not ch:
                    continue
                d = ch.get("delta") or {}
                has_tok = bool(d.get("reasoning_content") or d.get("content") or d.get("tool_calls"))
                if has_tok:
                    sig_tok, did_read, did_write, routed_cat = inspect_delta_signal(d)
                    if not did_read and not did_write and enable_skill_gate:
                        gpu_skill = inspect_skill_token(d, skill_toks)
                        if gpu_skill is not None:
                            sig_tok = gpu_skill.sentinel_token
                    break
        except Exception:
            stream.close()
            raise

        latency_ms = (time.perf_counter() - t0) * 1000.0
        # For clean (0, 0) non-skill passthrough, strip any literal leading `<|content_thinking|>` tag.
        if not did_read and not did_write and gpu_skill is None:
            prebuf = strip_leading_thinking_tag(prebuf)

        signal = FOKSignal(
            did_read=did_read,
            did_write=did_write,
            routed_category=routed_cat,
            skill=gpu_skill,
            skill_applied_in_pass=False,
            raw_token=sig_tok,
            latency_ms=latency_ms,
        )
        return ProbeStreamResult(signal=signal, prebuffered_sse=prebuf, stream=stream)

    def open_adapter_replay(
        self,
        base_payload: dict[str, Any],
        *,
        slot: int,
        scale: float = 1.0,
        fok_prefill: str | None = None,
    ) -> ByteLineStream:
        req = dict(base_payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = True
        req["fok_ctrl"] = pack_adapter_ctrl(scale, slot=slot)
        if fok_prefill is not None:
            req["fok_prefill"] = fok_prefill
        return self._post_stream(req)

    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = dict(payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = False
        req.setdefault("fok_prefill", PF_MM)
        body = json.dumps(req).encode("utf-8")
        conn = self._connect()
        try:
            conn.request(
                "POST",
                f"{self._base_path}/v1/chat/completions",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", "ignore")
            status = resp.status
            resp.close()
        finally:
            conn.close()
        if status >= 400:
            raise UpstreamHTTPError(status, raw)
        return json.loads(raw)
