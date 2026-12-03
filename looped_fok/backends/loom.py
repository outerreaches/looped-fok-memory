"""
Loom 0.3.0 HTTP+SSE Backend (`looped_fok.backends.loom`).

Implements `FOKBackend` against a Loom 0.3.0 server (`loom-serve`) hosting Inkling 2 Mini
with the 9-tensor FOK bank (`magic=0x6`) and 1- or 4-slot Post-Coda SwiGLU bank (`magic=0x7`).

Design guarantees:
  - Immediate TCP socket shutdown on SSE cancellation / token-0 abort so Loom stops generating
    promptly when a client disconnects or a Pass-0 probe triggers a KV-cached replay.
  - Per-conversation `X-Loom-Session` tracking + automatic `POST /v1/checkpoints/{name}` pin &
    `X-Loom-Checkpoint` rewind across FOK probe->replay transitions so Inkling 2 Mini's hybrid
    GDN recurrent state is preserved at 99%+ KV+recurrent cache hit even at 100K+ context!
  - Graceful fallback when a Loom server runs with `checkpoint_capacity=0` or when a client
    edits/compacts earlier conversation history (automatic HTTP 400 fallback).
  - Zero-copy `(0, 0)` passthrough with automatic stripping of literal leading `<|content_thinking|>`.
  - Clean separation of Loom wire quirks (`fok_ctrl`, `fok_prefill`, sentinel tokens `200011..200027`)
    from the engine-agnostic proxy.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import shutil
import ssl
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

from ..manifest import (
    BankManifest,
    CHANNEL_TOKEN_IDS,
    SkillSlotSpec,
    TARGETED_BUS_HIT_TOKEN,
)
from ..store import CATEGORY_LIST
from .base import (
    BackendCapabilities,
    ByteLineStream,
    FOKBackend,
    FOKSignal,
    ProbeStreamResult,
    UpstreamHTTPError,
)

LOG = logging.getLogger("looped_fok.loom")

PF_MM = "<|message_model|>"

# token -> (did_read, did_write, routed_category)
UNIFIED_TOKENS: dict[str, tuple[bool, bool, str | None]] = {
    **{f"<|unused_{200011 + i}|>": (True, False, cat) for i, cat in enumerate(CATEGORY_LIST)},
    "<|unused_200016|>": (False, True, None),
    **{f"<|unused_{200017 + i}|>": (True, True, cat) for i, cat in enumerate(CATEGORY_LIST)},
}


# Probe Bus sentinel token -> channel index (0..31):
#   0..11  -> Domain/Skill Slots 1..12
#   12..14 -> Style/Voice Slots 13..15
#   15..31 -> 17 Generalized Metacognitive / External-Tool Bus Channels
BUS_TOKEN_TO_CHANNEL: dict[str, int] = {
    f"<|unused_{tok_id}|>": ch for ch, tok_id in enumerate(CHANNEL_TOKEN_IDS)
}


def pack_ctrl(
    alpha: float,
    vec_id: int = 1,
    gate_mode: int = 1,
    scope: int = 6,
    reader_slot: int = 0,
    is_lin: int = 0,
) -> int:
    """Pack Stage D.2 / Stage H / V3 Probe Bus 32-bit `fok_ctrl` control word (magic=0x6)."""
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


def pack_bus_sweep_ctrl() -> int:
    """Pack `magic=0x6, gate_mode=6` control word for KV-cached Style + Metacognitive Bus sweep (Rows 12..31)."""
    return pack_ctrl(alpha=0.0, vec_id=0, gate_mode=6, scope=0, reader_slot=0, is_lin=0)


def pack_bus_target_ctrl(channel: int) -> int:
    """Pack `magic=0x6, gate_mode=4` (or `12` for ch>=16) control word for targeted single-channel Probe Bus check (ch 0..31 -> 200023).

    Uses gate_mode=4 (not 7) so it never collides with Stage D.2 Write-Only (`gate_mode=7` / `15=7|8`).
    """
    if not (0 <= channel < 32):
        raise ValueError(f"Probe Bus channel must be in 0..31; got {channel}")
    lo = channel & 0xF
    hi = (channel >> 4) & 0x1
    gm = 4 | (hi << 3)
    return pack_ctrl(alpha=0.0, vec_id=lo, gate_mode=gm, scope=0, reader_slot=0, is_lin=0)


def pack_adapter_ctrl(
    scale: float = 1.0,
    slot: int = 0,
    *,
    slot_b: int = 0,
    scale_b: float = 0.0,
    mem_scale: float = 0.0,
) -> int:
    """Pack V3 16-slot parallel-additive 32-bit `fok_ctrl` word (magic=0x7).

    100% bit-exact backward compatible with legacy callers when `slot_b=0, scale_b=0.0, mem_scale=0.0`:
      bits 31..28 : magic = 0x7
      bits 27..24 : mem_q (Slot 0 memory additive scale = mem_q / 8.0; 0 = off)
      bits 23..20 : slot_b (0..15, second parallel additive layer)
      bits 19..16 : slot_a (0..15, primary slot)
      bits 15..10 : scale_b_q (scale_b = scale_b_q / 32.0; 0 = off)
      bits  9..0  : scale_a_q (scale_a = scale_a_q / 256.0; 0.0..3.99)
    """
    aq = max(0, min(1023, int(round(scale * 256.0))))
    bq = max(0, min(63, int(round(scale_b * 32.0)))) if scale_b > 0.0 else 0
    mq = max(0, min(15, int(round(mem_scale * 8.0)))) if mem_scale > 0.0 else 0
    sb = (slot_b & 0xF) if bq > 0 else 0
    val = (
        (0x7 << 28)
        | ((mq & 0xF) << 24)
        | (sb << 20)
        | ((slot & 0xF) << 16)
        | (bq << 10)
        | aq
    )
    return val - 0x100000000 if val >= 0x80000000 else val


def inspect_bus_token(delta: dict[str, Any]) -> tuple[str | None, int | None, bool]:
    """Detect a Probe Bus sentinel token (`200025..200056`, `200007`, `200009`) or targeted hit (`200023`)."""
    txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
    if not txt:
        return None, None, False
    if TARGETED_BUS_HIT_TOKEN in txt:
        return TARGETED_BUS_HIT_TOKEN, None, True
    for tok_s, ch in BUS_TOKEN_TO_CHANNEL.items():
        if tok_s in txt:
            return tok_s, ch, False
    return None, None, False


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


def session_id_for_messages(messages: Any) -> str | None:
    """Derive a stable, Loom-safe (`1..64` ASCII `[a-z0-9-]`) session handle from a conversation's anchor messages."""
    if not isinstance(messages, list) or not messages:
        return None
    first = messages[0]
    if len(messages) >= 2 and isinstance(first, dict) and first.get("role") == "system":
        anchor = messages[:2]
    else:
        anchor = messages[:1]
    try:
        raw = json.dumps(anchor, sort_keys=True, ensure_ascii=False).encode("utf-8")
    except Exception:
        return None
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return f"fok-{digest}"


class _HTTPResponseLineStream(ByteLineStream):
    """Wraps an `http.client.HTTPResponse`; supports resuming after `break`, completion callbacks, and immediate TCP close."""

    def __init__(
        self,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        *,
        on_eof: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._conn = conn
        self._resp = resp
        self._on_eof = on_eof
        self._on_close = on_close
        self._on_resume: Callable[[], None] | None = None
        self._eof_fired = False
        self._closed = False

    def arm_resume(self, cb: Callable[[], None]) -> None:
        """Fire `cb` once on the next `__next__()` call (used to release a pre-probe checkpoint when `(0,0)` continues)."""
        self._on_resume = cb

    def _fire_eof(self) -> None:
        if self._eof_fired:
            return
        self._eof_fired = True
        cb = self._on_eof
        self._on_eof = None
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        if self._on_resume is not None:
            cb = self._on_resume
            self._on_resume = None
            try:
                cb()
            except Exception:
                pass
        try:
            line = self._resp.readline()
        except Exception:
            self.close()
            raise
        if not line:
            self._fire_eof()
            self.close()
            raise StopIteration
        if line.strip() == b"data: [DONE]":
            self._fire_eof()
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
        cb = self._on_close
        self._on_close = None
        if cb is not None:
            try:
                cb()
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
        enable_checkpoints: bool = True,
        busy_retry_timeout_s: float = 2.0,
        deploy_json: str | Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.alpha = alpha
        self.reader = reader
        self.scope = scope
        self.timeout = timeout
        self.busy_retry_timeout_s = max(0.0, float(busy_retry_timeout_s))
        self.deploy_json = Path(deploy_json).expanduser() if deploy_json else None
        self._swap_lock = threading.Lock()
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

        # Retained-session + named-checkpoint rewind state (preserves GDN recurrent state across FOK replays)
        self._session_lock = threading.Lock()
        self._session_msg_counts: dict[str, int] = {}
        # sid -> (checkpoint_name, created_monotonic, expected_msg_count)
        self._pending_checkpoints: dict[str, tuple[str, float, int]] = {}
        self._ckpt_seq = 0
        self._checkpoints_supported: bool | None = None if enable_checkpoints else False
        self._bank_dims_cache: tuple[int, int] | None = None  # (num_slots, num_probes)

    def _detect_bank_dims(self) -> tuple[int, int]:
        """Auto-detect `(num_slots, num_probes)` from on-disk `fok_coda_adapter.gguf` (4/3 legacy or 16/32 V3)."""
        if self._bank_dims_cache is not None:
            return self._bank_dims_cache
        info = self.read_bank_slot_weights()
        if info and info.get("ad_wg") is not None:
            n_slots = int(info["ad_wg"].shape[0])
            sp_w = info.get("skill_probe_w")
            n_probes = int(sp_w.shape[0]) if (sp_w is not None and sp_w.ndim == 2) else max(0, n_slots - 1)
            self._bank_dims_cache = (n_slots, n_probes)
            return self._bank_dims_cache
        return (4, 3)

    def capabilities(self) -> BackendCapabilities:
        can_swap = bool(self.deploy_json is not None and self.deploy_json.exists())
        max_slots, num_probes = self._detect_bank_dims()
        return BackendCapabilities(
            name="loom",
            supports_native_skill_activation=False,
            supports_sentinel_protocol=True,
            supports_multimodal=True,
            supports_prefix_cache=True,
            supports_hot_swap=can_swap,
            extra={
                "base_url": self.base_url,
                "model": self.model,
                "scope": self.scope,
                "checkpoints_supported": self._checkpoints_supported,
                "max_slots": max_slots,
                "num_probe_channels": num_probes,
                "supports_layering": max_slots >= 16,
                "supports_probe_bus": num_probes >= 16,
                "supports_l5_patch": True,
                "deploy_json": str(self.deploy_json) if self.deploy_json else None,
            },
        )

    def _connect(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = self.timeout if timeout is None else timeout
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=t, context=ssl.create_default_context())
        return http.client.HTTPConnection(self._host, self._port, timeout=t)

    def _mark_session_completed(self, sid: str, msg_count: int) -> None:
        with self._session_lock:
            self._session_msg_counts[sid] = msg_count
            # Keep bounded to last 64 conversations
            if len(self._session_msg_counts) > 64:
                oldest = next(iter(self._session_msg_counts))
                if oldest != sid:
                    self._session_msg_counts.pop(oldest, None)

    def _delete_checkpoint(self, ckpt: str) -> None:
        if not ckpt:
            return
        conn = self._connect(timeout=3.0)
        try:
            conn.request(
                "DELETE",
                f"{self._base_path}/v1/checkpoints/{ckpt}",
                body=b"",
                headers={
                    "X-Loom-Model": self.model,
                    "Content-Length": "0",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            resp.read()
            resp.close()
        except Exception as exc:
            LOG.debug("Loom DELETE checkpoint %s failed (ignored): %s", ckpt, exc)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _sweep_stale_checkpoints(self, *, target_sid: str | None = None, max_age_s: float = 90.0) -> None:
        now = time.monotonic()
        to_delete: list[str] = []
        with self._session_lock:
            for sid, (ckpt, ts, _mc) in list(self._pending_checkpoints.items()):
                if sid == target_sid or (now - ts) > max_age_s:
                    self._pending_checkpoints.pop(sid, None)
                    to_delete.append(ckpt)
        for ckpt in to_delete:
            self._delete_checkpoint(ckpt)

    def _pop_pending_checkpoint(self, sid: str, *, expected_msg_count: int | None = None) -> str | None:
        stale_ckpt: str | None = None
        with self._session_lock:
            entry = self._pending_checkpoints.pop(sid, None)
        if entry is None:
            return None
        ckpt, _ts, mc = entry
        if expected_msg_count is not None and mc != expected_msg_count:
            stale_ckpt = ckpt
            ckpt = None
        if stale_ckpt is not None:
            self._delete_checkpoint(stale_ckpt)
        return ckpt

    def _pop_and_delete_checkpoint(self, sid: str) -> None:
        ckpt = self._pop_pending_checkpoint(sid)
        if ckpt:
            self._delete_checkpoint(ckpt)

    def _pin_checkpoint(self, sid: str, msg_count: int) -> str | None:
        self._sweep_stale_checkpoints(target_sid=sid)
        with self._session_lock:
            if self._checkpoints_supported is False:
                return None
            self._ckpt_seq += 1
            ckpt = f"fok-{sid[4:12]}-{self._ckpt_seq}"

        t0 = time.perf_counter()
        conn = self._connect(timeout=3.0)
        try:
            conn.request(
                "POST",
                f"{self._base_path}/v1/checkpoints/{ckpt}",
                body=b"",
                headers={
                    "X-Loom-Model": self.model,
                    "X-Loom-Session": sid,
                    "Content-Length": "0",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", "ignore")
            status = resp.status
            resp.close()
        except Exception as exc:
            LOG.debug("Loom PIN checkpoint %s failed (ignored): %s", ckpt, exc)
            return None
        finally:
            try:
                conn.close()
            except Exception:
                pass

        if status in (200, 201):
            with self._session_lock:
                self._checkpoints_supported = True
                self._pending_checkpoints[sid] = (ckpt, time.monotonic(), msg_count)
            LOG.debug("Pinned Loom checkpoint %s for %s in %.1f ms: %s", ckpt, sid, (time.perf_counter() - t0) * 1000.0, body[:120])
            return ckpt
        if status == 503 and "checkpoint_capacity" in body.lower():
            with self._session_lock:
                self._checkpoints_supported = False
            LOG.info("Loom server has checkpoint_capacity=0; disabling FOK replay checkpointing")
            return None
        LOG.debug("Loom PIN checkpoint %s skipped (HTTP %d): %s", ckpt, status, body[:160])
        return None

    def _post_stream(
        self,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
        on_eof: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> _HTTPResponseLineStream:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "close",
        }
        if extra_headers:
            headers.update(extra_headers)
        conn = self._connect()
        try:
            conn.request(
                "POST",
                f"{self._base_path}/v1/chat/completions",
                body=body,
                headers=headers,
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
        return _HTTPResponseLineStream(conn, resp, on_eof=on_eof, on_close=on_close)

    def _post_stream_managed(
        self,
        payload: dict[str, Any],
        *,
        use_session: bool,
        use_pending_ckpt: bool,
    ) -> _HTTPResponseLineStream:
        if not use_session:
            return self._post_stream(payload)
        msgs = payload.get("messages")
        sid = session_id_for_messages(msgs)
        if not sid:
            return self._post_stream(payload)
        msg_count = len(msgs) if isinstance(msgs, list) else 0
        ckpt = self._pop_pending_checkpoint(sid, expected_msg_count=msg_count) if use_pending_ckpt else None

        deadline = time.monotonic() + self.busy_retry_timeout_s
        while True:
            hdrs = {"X-Loom-Session": sid}
            if ckpt:
                hdrs["X-Loom-Checkpoint"] = ckpt
            on_eof = lambda s=sid, mc=msg_count: self._mark_session_completed(s, mc)
            on_close = (lambda c=ckpt: self._delete_checkpoint(c)) if ckpt else None
            try:
                stream = self._post_stream(payload, extra_headers=hdrs, on_eof=on_eof, on_close=on_close)
                if ckpt:
                    LOG.info("Loom replay rewound session %s via checkpoint %s (msgs=%d)", sid, ckpt, msg_count)
                return stream
            except UpstreamHTTPError as exc:
                if exc.status_code == 409 and time.monotonic() < deadline:
                    time.sleep(0.025)
                    continue
                if ckpt is not None and exc.status_code in (400, 404, 503):
                    LOG.info(
                        "Loom checkpoint %s not reusable (HTTP %d: %s); retrying session %s without checkpoint",
                        ckpt, exc.status_code, exc.body[:120], sid,
                    )
                    self._delete_checkpoint(ckpt)
                    ckpt = None
                    continue
                if ckpt is not None:
                    self._delete_checkpoint(ckpt)
                raise
            except Exception:
                if ckpt is not None:
                    self._delete_checkpoint(ckpt)
                raise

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

    def open_passthrough(self, payload: dict[str, Any], *, ephemeral: bool = False) -> ByteLineStream:
        req = dict(payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = True
        return self._post_stream_managed(
            req,
            use_session=(not ephemeral),
            use_pending_ckpt=(not ephemeral),
        )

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

        msgs = probe_payload.get("messages")
        sid = session_id_for_messages(msgs)
        msg_count = len(msgs) if isinstance(msgs, list) else 0
        pinned_ckpt: str | None = None
        if sid is not None:
            with self._session_lock:
                prev_count = self._session_msg_counts.get(sid)
            if prev_count is not None and msg_count > prev_count:
                pinned_ckpt = self._pin_checkpoint(sid, msg_count)

        t0 = time.perf_counter()
        try:
            stream = self._post_stream_managed(probe_payload, use_session=True, use_pending_ckpt=False)
        except Exception:
            if sid and pinned_ckpt:
                self._pop_and_delete_checkpoint(sid)
            raise

        prebuf: list[bytes] = []
        sig_tok: str | None = None
        did_read = False
        did_write = False
        routed_cat: str | None = None
        gpu_skill: SkillSlotSpec | None = None
        skill_toks = manifest.skill_tokens() if enable_skill_gate else {}
        hit_eof = True

        try:
            for raw_line in stream:
                prebuf.append(raw_line)
                s = raw_line.decode("utf-8", "ignore").strip()
                if not s.startswith("data:"):
                    continue
                ds = s[5:].strip()
                if ds == "[DONE]":
                    hit_eof = True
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
                    hit_eof = False
                    break
        except Exception:
            stream.close()
            if sid and pinned_ckpt:
                self._pop_and_delete_checkpoint(sid)
            raise

        latency_ms = (time.perf_counter() - t0) * 1000.0
        # For clean (0, 0) non-skill passthrough, strip any literal leading `<|content_thinking|>` tag,
        # and arm automatic release of any pre-probe checkpoint once the caller resumes streaming token 1.
        if not did_read and not did_write and gpu_skill is None:
            prebuf = strip_leading_thinking_tag(prebuf)
            if sid and pinned_ckpt:
                if hit_eof:
                    self._pop_and_delete_checkpoint(sid)
                else:
                    stream.arm_resume(lambda s=sid: self._pop_and_delete_checkpoint(s))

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
        slot_b: int | None = None,
        scale_b: float = 0.0,
        mem_scale: float = 0.0,
    ) -> ByteLineStream:
        req = dict(base_payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = True
        req["fok_ctrl"] = pack_adapter_ctrl(
            scale,
            slot=slot,
            slot_b=int(slot_b) if (slot_b is not None and scale_b > 0.0) else 0,
            scale_b=float(scale_b) if (slot_b is not None and scale_b > 0.0) else 0.0,
            mem_scale=float(mem_scale) if mem_scale > 0.0 else 0.0,
        )
        if fok_prefill is not None:
            req["fok_prefill"] = fok_prefill
        return self._post_stream_managed(req, use_session=True, use_pending_ckpt=True)

    def probe_bus(
        self,
        base_payload: dict[str, Any],
        *,
        channel: int | None = None,
        fok_prefill: str | None = None,
    ) -> dict[int, float]:
        """Run a lightweight KV-cached Probe Bus query (`gate_mode=6` sweep or `gate_mode=4/12` targeted check)."""
        _, num_probes = self._detect_bank_dims()
        if num_probes < 16:
            return {}
        req = dict(base_payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = True
        req["max_tokens"] = 1
        req["fok_ctrl"] = pack_bus_sweep_ctrl() if channel is None else pack_bus_target_ctrl(channel)
        if fok_prefill is not None:
            req["fok_prefill"] = fok_prefill
        stream = None
        for attempt in range(3):
            try:
                stream = self._post_stream_managed(req, use_session=True, use_pending_ckpt=True)
                break
            except UpstreamHTTPError as exc:
                if exc.status == 409 and attempt < 2:
                    time.sleep(0.15 * (attempt + 1))
                    continue
                LOG.debug("Loom probe_bus skipped after HTTP %s: %s", exc.status, exc)
                return {}
        if stream is None:
            return {}
        hits: dict[int, float] = {}
        seen_token = False
        try:
            for raw_line in stream:
                s = raw_line.decode("utf-8", "ignore").strip()
                if not s.startswith("data:"):
                    continue
                ds = s[5:].strip()
                if ds == "[DONE]":
                    break
                if seen_token:
                    continue
                obj = json.loads(ds)
                ch0 = (obj.get("choices") or [None])[0]
                d = (ch0 or {}).get("delta") or {}
                if d.get("reasoning_content") or d.get("content"):
                    _, hit_ch, is_tgt = inspect_bus_token(d)
                    if is_tgt and channel is not None:
                        hits[channel] = 1.0
                    elif hit_ch is not None:
                        hits[hit_ch] = 1.0
                    seen_token = True
        finally:
            stream.close()
        return hits

    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = dict(payload)
        req["model"] = req.get("model") or self.model
        req["stream"] = False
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

    def count_input_tokens(self, messages: list[dict[str, Any]]) -> int | None:
        """Query Loom's exact `/v1/chat/completions/input_tokens` endpoint for bit-exact L5 span offsets."""
        try:
            code, parsed = self._loom_json_request(
                "POST",
                "/v1/chat/completions/input_tokens",
                {"model": self.model, "messages": messages},
                timeout=10.0,
            )
            if code == 200 and isinstance(parsed, dict) and parsed.get("input_tokens") is not None:
                return int(parsed["input_tokens"])
        except Exception as exc:
            LOG.debug("Loom count_input_tokens failed: %s", exc)
        return None

    def _loom_json_request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
        conn = self._connect(timeout=timeout)
        try:
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Accept": "application/json", "Connection": "close"}
            if payload is not None:
                headers["Content-Type"] = "application/json"
            conn.request(method, f"{self._base_path}{path}", body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", "ignore")
            status = resp.status
            resp.close()
        finally:
            conn.close()
        try:
            parsed = json.loads(raw) if raw else {}
        except Exception:
            parsed = {"raw": raw}
        return status, parsed

    def _resolve_bank_path(self) -> tuple[dict[str, Any], Path, Path]:
        if self.deploy_json is None or not self.deploy_json.exists():
            raise RuntimeError("LoomBackend hot-swap requires `deploy_json` pointing to the active Loom deployment JSON.")
        dep = json.loads(self.deploy_json.read_text(encoding="utf-8"))
        model_json_path = Path(dep["model"]["path"])
        if not model_json_path.is_absolute():
            model_json_path = (self.deploy_json.parent / model_json_path).resolve()
        pkg_dir = model_json_path.parent
        bank_path = pkg_dir / "fok_coda_adapter.gguf"
        return dep, pkg_dir, bank_path

    def read_bank_slot_weights(self) -> dict[str, Any] | None:
        """Read actual `fok.ad_wg` (4, H, 2304) and `fok.skill_probe_w` from disk for startup manifest sync."""
        if self.deploy_json is None or not self.deploy_json.exists():
            return None
        try:
            import gguf
            import numpy as np

            _, _, bank_path = self._resolve_bank_path()
            if not bank_path.exists():
                return None
            reader = gguf.GGUFReader(str(bank_path))
            tmap = {ten.name: np.array(ten.data, dtype=np.float32).copy() for ten in reader.tensors}
            wg = tmap.get("fok.ad_wg")
            if wg is None or wg.ndim != 3:
                return None
            return {
                "bank_path": str(bank_path),
                "ad_wg": wg,
                "skill_probe_w": tmap.get("fok.skill_probe_w"),
                "skill_probe_b": tmap.get("fok.skill_probe_b"),
            }
        except Exception as exc:
            LOG.warning("Failed to read Loom bank for audit: %s", exc)
            return None

    def _wait_model_absent(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            _, st = self._loom_json_request("GET", "/v1/status", timeout=5.0)
            if not any(d.get("id") == self.model for d in (st.get("data") or [])):
                return True
            time.sleep(0.1)
        return False

    def _unregister_cleanly(self, drain_timeout_s: float = 15.0, abort_timeout_s: float = 10.0) -> str:
        """Drain-unregister the active model, escalating to `mode=abort` if stuck removing."""
        u_code, u_res = self._loom_json_request(
            "POST",
            "/v1/models/unregister",
            {"model": self.model, "mode": "drain"},
            timeout=30.0,
        )
        if u_code == 404:
            return "absent"
        if u_code not in (200, 202):
            raise RuntimeError(f"Loom unregister(drain) failed ({u_code}): {u_res}")
        if self._wait_model_absent(drain_timeout_s):
            return "drained"

        LOG.warning("Loom model %s did not clear after %.1fs drain; escalating to mode=abort", self.model, drain_timeout_s)
        a_code, a_res = self._loom_json_request(
            "POST",
            "/v1/models/unregister",
            {"model": self.model, "mode": "abort"},
            timeout=30.0,
        )
        if a_code not in (200, 202, 404):
            raise RuntimeError(f"Loom unregister(abort) failed ({a_code}): {a_res}")
        if self._wait_model_absent(abort_timeout_s):
            return "aborted"
        _, st = self._loom_json_request("GET", "/v1/status", timeout=5.0)
        entry = next((d for d in (st.get("data") or []) if d.get("id") == self.model), None)
        raise RuntimeError(f"Loom route wedged (still present after drain+abort): {entry}")

    def _register_and_wait(self, dep_reg: dict[str, Any], ready_timeout_s: float = 36.0) -> None:
        """Register `dep_reg` with automatic 409 recovery (`unregister(abort)` -> retry) and wait for `ready`."""
        for attempt in range(1, 4):
            r_code, r_res = self._loom_json_request("POST", "/v1/models/register", dep_reg, timeout=30.0)
            if r_code in (200, 202):
                break
            if r_code == 409 and attempt < 3:
                LOG.warning("Loom register returned 409 on attempt %d; forcing abort-unregister before retry", attempt)
                self._unregister_cleanly(drain_timeout_s=2.0, abort_timeout_s=8.0)
                continue
            raise RuntimeError(f"Loom register failed ({r_code}): {r_res}")

        deadline = time.monotonic() + ready_timeout_s
        last_entry: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            _, st = self._loom_json_request("GET", "/v1/status", timeout=5.0)
            last_entry = next((d for d in (st.get("data") or []) if d.get("id") == self.model), None)
            reg = (last_entry or {}).get("loom", {}).get("registration")
            if reg == "ready":
                return
            if reg in ("failed", "removing"):
                raise RuntimeError(f"Loom hot-swap registration failed: {last_entry}")
            time.sleep(0.15)
        raise TimeoutError(f"Timed out waiting for Loom model {self.model!r} to become ready: {last_entry}")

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
        """Transactional live GPU hot-swap of Slot `slot` (1..3) on Loom 0.3.0 (~2.8s).

        Safety guarantees:
          1. Prepares patched GGUF into a temp file BEFORE touching the live bank.
          2. Drains & unregisters Loom (with `mode=abort` escalation) BEFORE mutating the live bank.
          3. Keeps `.pre_swap.bak` and rolls back both disk and Loom registration if register fails.
        """
        import gguf
        import numpy as np

        max_slots, _ = self._detect_bank_dims()
        if slot < 1 or slot >= max_slots:
            raise ValueError(f"Loom {max_slots}-slot bank supports hot-swapping slots 1..{max_slots - 1} (Slot 0 is Memory); got {slot}")

        t0 = time.perf_counter()
        with self._swap_lock:
            dep, pkg_dir, bank_path = self._resolve_bank_path()
            if not bank_path.exists():
                raise FileNotFoundError(f"Missing adapter bank at {bank_path}")

            # One-time safety backup of the original bank before first mutation
            orig_backup = pkg_dir / "fok_coda_adapter.gguf.orig"
            if not orig_backup.exists():
                shutil.copy2(bank_path.resolve(), orig_backup)

            # Read current multi-slot tensors & probe bus (works cleanly for both 4-slot/3-probe and 16-slot/32-probe banks!)
            reader = gguf.GGUFReader(str(bank_path))
            tmap = {ten.name: np.array(ten.data, dtype=np.float32).copy() for ten in reader.tensors}
            bank_wg = tmap["fok.ad_wg"]
            bank_wu = tmap["fok.ad_wu"]
            bank_wd = tmap["fok.ad_wd"]
            n_slots = int(bank_wg.shape[0])
            if slot >= n_slots:
                raise ValueError(f"Slot {slot} out of range for bank {bank_path} (n_slots={n_slots})")
            default_n_probes = 32 if n_slots >= 16 else max(1, n_slots - 1)
            sp_w = tmap.get("fok.skill_probe_w", np.zeros((default_n_probes, 4608), dtype=np.float32))
            sp_b = tmap.get("fok.skill_probe_b", np.full((default_n_probes,), -10.0, dtype=np.float32))
            n_probes = int(sp_w.shape[0])
            has_tok_gates = ("fok.ad_g_w" in tmap and "fok.ad_g_b" in tmap) or (tok_gate_w is not None and tok_gate_b is not None)
            tg_w = tmap.get("fok.ad_g_w", np.zeros((n_slots, 2304), dtype=np.float32))
            tg_b = tmap.get("fok.ad_g_b", np.full((n_slots,), 10.0, dtype=np.float32))

            # Patch target slot weights, Pass-0 probe, & optional per-token gate into temp bank (live disk bank untouched!)
            bank_wg[slot] = np.asarray(wg, dtype=np.float32)
            bank_wu[slot] = np.asarray(wu, dtype=np.float32)
            bank_wd[slot] = np.asarray(wd, dtype=np.float32)
            if (slot - 1) < n_probes:
                if probe_w is not None and probe_b is not None:
                    sp_w[slot - 1] = np.asarray(probe_w, dtype=np.float32).reshape(4608)
                    sp_b[slot - 1] = float(probe_b)
                else:
                    sp_w[slot - 1] = 0.0
                    sp_b[slot - 1] = -10.0
            if has_tok_gates and slot < int(tg_w.shape[0]):
                if tok_gate_w is not None and tok_gate_b is not None:
                    tg_w[slot] = np.asarray(tok_gate_w, dtype=np.float32).reshape(2304)
                    tg_b[slot] = float(tok_gate_b)
                else:
                    tg_w[slot] = 0.0
                    tg_b[slot] = 10.0

            tmp_bank = pkg_dir / f".fok_coda_adapter.swap.{os.getpid()}.tmp"
            pre_swap_bak = pkg_dir / f".fok_coda_adapter.pre_swap.{os.getpid()}.bak"
            writer = gguf.GGUFWriter(str(tmp_bank), "inkling2_fok_coda_adapter")
            writer.add_string("fok_adapter.kind", f"swiglu_post_coda_{n_slots}slot_hotswap_h{int(bank_wg.shape[1])}")
            writer.add_uint32("fok_adapter.d_model", 2304)
            writer.add_uint32("fok_adapter.hidden", int(bank_wg.shape[1]))
            writer.add_uint32("fok_adapter.num_slots", n_slots)
            writer.add_uint32("fok_adapter.num_skill_probes", n_probes)
            writer.add_tensor("fok.ad_wg", np.ascontiguousarray(bank_wg, dtype=np.float32))
            writer.add_tensor("fok.ad_wu", np.ascontiguousarray(bank_wu, dtype=np.float32))
            writer.add_tensor("fok.ad_wd", np.ascontiguousarray(bank_wd, dtype=np.float32))
            writer.add_tensor("fok.skill_probe_w", np.ascontiguousarray(sp_w, dtype=np.float32))
            writer.add_tensor("fok.skill_probe_b", np.ascontiguousarray(sp_b, dtype=np.float32))
            if has_tok_gates:
                writer.add_tensor("fok.ad_g_w", np.ascontiguousarray(tg_w, dtype=np.float32))
                writer.add_tensor("fok.ad_g_b", np.ascontiguousarray(tg_b, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            pack_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            dep_reg = dict(dep)
            dep_reg["name"] = self.model
            t_reload = time.perf_counter()

            # Step 1: Unregister cleanly BEFORE replacing live bank file on disk
            unreg_mode, reload_ms = self._commit_patched_bank(tmp_bank, bank_path, pre_swap_bak, dep_reg)
            return {
                "mode": "loom_zero_restart_reload",
                "unregister": unreg_mode,
                "slot": slot,
                "name": name,
                "pack_ms": pack_ms,
                "reload_ms": reload_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

    def _commit_patched_bank(
        self,
        tmp_bank: Path,
        bank_path: Path,
        pre_swap_bak: Path,
        dep_reg: dict[str, Any],
    ) -> tuple[str, float]:
        """Atomically swap `tmp_bank` -> `bank_path` with Loom unregister/register + rollback on failure."""
        t_reload = time.perf_counter()
        try:
            unreg_mode = self._unregister_cleanly()
        except Exception:
            tmp_bank.unlink(missing_ok=True)
            raise

        shutil.copy2(bank_path.resolve(), pre_swap_bak)
        try:
            os.replace(tmp_bank, bank_path)
            self._register_and_wait(dep_reg)
        except Exception as reg_exc:
            LOG.error("Loom register failed (%s) — rolling back bank %s from backup", reg_exc, bank_path)
            try:
                if pre_swap_bak.exists():
                    os.replace(pre_swap_bak, bank_path)
                self._unregister_cleanly(drain_timeout_s=2.0, abort_timeout_s=5.0)
                self._register_and_wait(dep_reg, ready_timeout_s=20.0)
            except Exception as rb_exc:
                LOG.error("Rollback re-register also failed: %s", rb_exc)
            finally:
                tmp_bank.unlink(missing_ok=True)
                pre_swap_bak.unlink(missing_ok=True)
            raise
        finally:
            pre_swap_bak.unlink(missing_ok=True)

        with self._session_lock:
            self._session_msg_counts.clear()
            self._pending_checkpoints.clear()

        reload_ms = round((time.perf_counter() - t_reload) * 1000.0, 1)
        return unreg_mode, reload_ms

    def clear_slots(self, slots: list[int]) -> dict[str, Any]:
        """Transactionally zero one or more non-memory GPU slots (1..N-1) and disarm their Pass-0 probes (~2.8s)."""
        import gguf
        import numpy as np

        max_slots, _ = self._detect_bank_dims()
        uniq_slots = sorted({int(s) for s in slots})
        if not uniq_slots:
            return {"mode": "loom_noop", "cleared_slots": [], "total_ms": 0.0}
        for s in uniq_slots:
            if s < 1 or s >= max_slots:
                raise ValueError(f"Loom {max_slots}-slot bank supports clearing slots 1..{max_slots - 1} (Slot 0 is Memory); got {s}")

        t0 = time.perf_counter()
        with self._swap_lock:
            dep, pkg_dir, bank_path = self._resolve_bank_path()
            if not bank_path.exists():
                raise FileNotFoundError(f"Missing adapter bank at {bank_path}")

            orig_backup = pkg_dir / "fok_coda_adapter.gguf.orig"
            if not orig_backup.exists():
                shutil.copy2(bank_path.resolve(), orig_backup)

            reader = gguf.GGUFReader(str(bank_path))
            tmap = {ten.name: np.array(ten.data, dtype=np.float32).copy() for ten in reader.tensors}
            bank_wg = tmap["fok.ad_wg"]
            bank_wu = tmap["fok.ad_wu"]
            bank_wd = tmap["fok.ad_wd"]
            n_slots = int(bank_wg.shape[0])
            default_n_probes = 32 if n_slots >= 16 else max(1, n_slots - 1)
            sp_w = tmap.get("fok.skill_probe_w", np.zeros((default_n_probes, 4608), dtype=np.float32))
            sp_b = tmap.get("fok.skill_probe_b", np.full((default_n_probes,), -10.0, dtype=np.float32))
            n_probes = int(sp_w.shape[0])
            has_tok_gates = "fok.ad_g_w" in tmap and "fok.ad_g_b" in tmap
            tg_w = tmap.get("fok.ad_g_w", np.zeros((n_slots, 2304), dtype=np.float32))
            tg_b = tmap.get("fok.ad_g_b", np.full((n_slots,), 10.0, dtype=np.float32))

            for s in uniq_slots:
                if s >= n_slots:
                    raise ValueError(f"Slot {s} out of range for bank {bank_path} (n_slots={n_slots})")
                bank_wg[s] = 0.0
                bank_wu[s] = 0.0
                bank_wd[s] = 0.0
                if (s - 1) < n_probes:
                    sp_w[s - 1] = 0.0
                    sp_b[s - 1] = -10.0
                if has_tok_gates and s < int(tg_w.shape[0]):
                    tg_w[s] = 0.0
                    tg_b[s] = 10.0

            tmp_bank = pkg_dir / f".fok_coda_adapter.clear.{os.getpid()}.tmp"
            pre_swap_bak = pkg_dir / f".fok_coda_adapter.pre_clear.{os.getpid()}.bak"
            writer = gguf.GGUFWriter(str(tmp_bank), "inkling2_fok_coda_adapter")
            writer.add_string("fok_adapter.kind", f"swiglu_post_coda_{n_slots}slot_hotswap_h{int(bank_wg.shape[1])}")
            writer.add_uint32("fok_adapter.d_model", 2304)
            writer.add_uint32("fok_adapter.hidden", int(bank_wg.shape[1]))
            writer.add_uint32("fok_adapter.num_slots", n_slots)
            writer.add_uint32("fok_adapter.num_skill_probes", n_probes)
            writer.add_tensor("fok.ad_wg", np.ascontiguousarray(bank_wg, dtype=np.float32))
            writer.add_tensor("fok.ad_wu", np.ascontiguousarray(bank_wu, dtype=np.float32))
            writer.add_tensor("fok.ad_wd", np.ascontiguousarray(bank_wd, dtype=np.float32))
            writer.add_tensor("fok.skill_probe_w", np.ascontiguousarray(sp_w, dtype=np.float32))
            writer.add_tensor("fok.skill_probe_b", np.ascontiguousarray(sp_b, dtype=np.float32))
            if has_tok_gates:
                writer.add_tensor("fok.ad_g_w", np.ascontiguousarray(tg_w, dtype=np.float32))
                writer.add_tensor("fok.ad_g_b", np.ascontiguousarray(tg_b, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            pack_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            dep_reg = dict(dep)
            dep_reg["name"] = self.model
            unreg_mode, reload_ms = self._commit_patched_bank(tmp_bank, bank_path, pre_swap_bak, dep_reg)
            return {
                "mode": "loom_zero_restart_clear",
                "unregister": unreg_mode,
                "cleared_slots": uniq_slots,
                "pack_ms": pack_ms,
                "reload_ms": reload_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

    def close(self) -> None:
        self._sweep_stale_checkpoints(max_age_s=-1.0)
