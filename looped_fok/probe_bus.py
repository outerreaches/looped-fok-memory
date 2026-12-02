"""
Generalized Metacognitive Probe Bus & Optional Per-Session Capability Control
(`looped_fok.probe_bus`).

Provides two clean, composable abstractions shared across Loom 0.3.0 and MLX:
  1. `ProbeBusRegistry`: Declarative registry mapping Probe Bus channels (Rows 15..31)
     to trigger points (`pass0`, `end_thinking`, `tool_return`, `code_fence`) and
     actions (`layer_style`, `switch_slot`, `prefill_hint`, `sidecar_callback`).
     Lets the model guide mid-stream capability shifts and external sidecar tools
     via KV-safe `fok_prefill` without harness-level tool loops.
  2. `SessionCapabilityManager`: Optional, TTL-expiring per-session explicit capability
     override (`pin`, `layer`, `release`, `mount_ref`, `unmount_ref`). When unset for a
     session, subconscious Pass-0 autopilot remains 100% in charge.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .manifest import sentinel_token_for_bus_channel

LOG = logging.getLogger("looped_fok.probe_bus")

VALID_TRIGGERS = frozenset({"pass0", "end_thinking", "tool_return", "code_fence"})
VALID_ACTIONS = frozenset({"layer_style", "switch_slot", "prefill_hint", "sidecar_callback"})

SidecarCallback = Callable[[dict[str, Any]], str | None]


@dataclass
class ProbeChannelSpec:
    """Declarative specification for one Generalized Probe Bus channel (Rows 15..31)."""

    channel: int
    name: str
    trigger: str = "pass0"              # pass0 | end_thinking | tool_return | code_fence
    action: str = "prefill_hint"        # layer_style | switch_slot | prefill_hint | sidecar_callback
    target: str = ""                    # cartridge/style name, sidecar key, or hint template
    enabled: bool = False               # opt-in per channel until a calibrated probe is installed
    description: str = ""
    threshold: float = 0.0

    @property
    def sentinel_token(self) -> str | None:
        return sentinel_token_for_bus_channel(self.channel)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sentinel_token"] = self.sentinel_token
        return d


@dataclass
class BusDispatchResult:
    """Aggregated runtime actions produced by evaluating fired Probe Bus channels."""

    fired_channels: list[str] = field(default_factory=list)
    layer_style: str | None = None
    switch_slot: str | None = None
    prefill_hints: list[str] = field(default_factory=list)

    @property
    def has_actions(self) -> bool:
        return bool(self.layer_style or self.switch_slot or self.prefill_hints)


def default_bus_channels() -> list[ProbeChannelSpec]:
    """Canonical default schema for Probe Bus channels 15..20 (disabled until probes are loaded)."""
    return [
        ProbeChannelSpec(
            channel=15,
            name="phase_synthesize",
            trigger="tool_return",
            action="layer_style",
            target="humanwrite-v2",
            enabled=False,
            description="Detects transition from tool-loop exploration to final synthesis/writing.",
        ),
        ProbeChannelSpec(
            channel=16,
            name="needs_verify",
            trigger="end_thinking",
            action="sidecar_callback",
            target="verify",
            enabled=False,
            description="Detects epistemic uncertainty at </thought> requiring external verification.",
        ),
        ProbeChannelSpec(
            channel=17,
            name="needs_web_search",
            trigger="pass0",
            action="sidecar_callback",
            target="web_search",
            enabled=False,
            description="Detects time-sensitive or external-fact queries needing a pre-fetch lookup.",
        ),
        ProbeChannelSpec(
            channel=18,
            name="needs_code_exec",
            trigger="end_thinking",
            action="sidecar_callback",
            target="code_exec",
            enabled=False,
            description="Detects numeric/symbolic checks benefiting from sandbox execution.",
        ),
        ProbeChannelSpec(
            channel=19,
            name="needs_clarify",
            trigger="pass0",
            action="prefill_hint",
            target="[FOK_BUS: Request appears underspecified; ask one concise clarifying question before assuming.]",
            enabled=False,
            description="Detects ambiguous user requests where clarifying beats guessing.",
        ),
        ProbeChannelSpec(
            channel=20,
            name="inline_code_enter",
            trigger="code_fence",
            action="switch_slot",
            target="",
            enabled=False,
            description="Triggers inline coding cartridge switch on fenced code-block boundaries.",
        ),
    ]


class ProbeBusRegistry:
    """Thread-safe registry of Generalized Probe Bus channels and pluggable external sidecars."""

    def __init__(self, channels: list[ProbeChannelSpec] | None = None) -> None:
        self._lock = threading.Lock()
        self._channels: dict[int, ProbeChannelSpec] = {}
        self._sidecars: dict[str, SidecarCallback] = {}
        for spec in (default_bus_channels() if channels is None else channels):
            self._channels[spec.channel] = spec

    def register_channel(self, spec: ProbeChannelSpec) -> None:
        if not (0 <= spec.channel < 32):
            raise ValueError(f"Probe channel must be in 0..31; got {spec.channel}")
        if spec.trigger not in VALID_TRIGGERS:
            raise ValueError(f"Invalid trigger {spec.trigger!r}; expected one of {sorted(VALID_TRIGGERS)}")
        if spec.action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {spec.action!r}; expected one of {sorted(VALID_ACTIONS)}")
        with self._lock:
            self._channels[spec.channel] = spec

    def set_enabled(self, channel_or_name: int | str, enabled: bool) -> ProbeChannelSpec:
        with self._lock:
            spec = self._find_locked(channel_or_name)
            if spec is None:
                raise KeyError(f"Unknown Probe Bus channel: {channel_or_name!r}")
            spec.enabled = bool(enabled)
            return spec

    def register_sidecar(self, name: str, callback: SidecarCallback) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("Sidecar name must be non-empty")
        with self._lock:
            self._sidecars[key] = callback

    def _find_locked(self, channel_or_name: int | str) -> ProbeChannelSpec | None:
        if isinstance(channel_or_name, int):
            return self._channels.get(channel_or_name)
        key = str(channel_or_name).strip().lower()
        for sp in self._channels.values():
            if sp.name.lower() == key:
                return sp
        return None

    def active_channels_for_trigger(self, trigger: str) -> list[ProbeChannelSpec]:
        with self._lock:
            return [
                sp for sp in sorted(self._channels.values(), key=lambda x: x.channel)
                if sp.enabled and sp.trigger == trigger
            ]

    def dispatch_hits(
        self,
        trigger: str,
        hits: dict[int, float],
        context: dict[str, Any] | None = None,
    ) -> BusDispatchResult:
        """Evaluate fired Probe Bus channel scores for `trigger` and run any matching actions/sidecars."""
        res = BusDispatchResult()
        if not hits:
            return res
        ctx = dict(context or {})
        with self._lock:
            specs = [
                (self._channels[ch], score)
                for ch, score in sorted(hits.items())
                if ch in self._channels
                and self._channels[ch].enabled
                and self._channels[ch].trigger == trigger
                and float(score) >= self._channels[ch].threshold
            ]
            sidecars = dict(self._sidecars)

        for spec, score in specs:
            res.fired_channels.append(f"{spec.name}(ch={spec.channel},s={score:+.2f})")
            if spec.action == "layer_style" and spec.target:
                res.layer_style = spec.target
            elif spec.action == "switch_slot" and spec.target:
                res.switch_slot = spec.target
            elif spec.action == "prefill_hint" and spec.target:
                res.prefill_hints.append(spec.target)
            elif spec.action == "sidecar_callback":
                cb = sidecars.get(spec.target.strip().lower())
                if cb is not None:
                    try:
                        note = cb({**ctx, "channel": spec.channel, "name": spec.name, "score": score})
                        if note and str(note).strip():
                            res.prefill_hints.append(str(note).strip())
                    except Exception as exc:
                        LOG.warning("Probe Bus sidecar %r failed: %s", spec.target, exc)
        return res

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "channels": [sp.to_dict() for sp in sorted(self._channels.values(), key=lambda x: x.channel)],
                "sidecars": sorted(self._sidecars.keys()),
            }


@dataclass
class SessionCapabilityState:
    """Optional explicit capability override scoped to a single session/conversation."""

    session_id: str
    skill_a: str | None = None
    scale_a: float | None = None
    skill_b: str | None = None
    scale_b: float | None = None
    mem_scale: float = 0.0
    inline_code_switch: bool = False
    ttl_s: float = 3600.0
    updated_at: float = field(default_factory=time.time)

    def is_expired(self, now: float | None = None) -> bool:
        t = time.time() if now is None else now
        return self.ttl_s > 0.0 and (t - self.updated_at) > self.ttl_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "skill_a": self.skill_a,
            "scale_a": self.scale_a,
            "skill_b": self.skill_b,
            "scale_b": self.scale_b,
            "mem_scale": self.mem_scale,
            "inline_code_switch": self.inline_code_switch,
            "ttl_s": self.ttl_s,
            "updated_at": round(self.updated_at, 3),
        }


class SessionCapabilityManager:
    """Thread-safe, TTL-bounded per-session capability override store (autopilot remains default)."""

    def __init__(self, *, max_sessions: int = 128, default_ttl_s: float = 3600.0) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionCapabilityState] = {}
        self._max_sessions = max(8, int(max_sessions))
        self._default_ttl_s = float(default_ttl_s)

    def _prune_locked(self, now: float) -> None:
        expired = [sid for sid, st in self._sessions.items() if st.is_expired(now)]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) > self._max_sessions:
            oldest = min(self._sessions.values(), key=lambda s: s.updated_at).session_id
            self._sessions.pop(oldest, None)

    def get(self, session_id: str | None) -> SessionCapabilityState | None:
        if not session_id:
            return None
        sid = session_id.strip()
        if not sid:
            return None
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            st = self._sessions.get(sid)
            if st is not None:
                st.updated_at = now
            return st

    def set_pin(
        self,
        session_id: str,
        *,
        skill_a: str,
        scale_a: float | None = None,
        skill_b: str | None = None,
        scale_b: float | None = None,
        mem_scale: float = 0.0,
        inline_code_switch: bool = False,
        ttl_s: float | None = None,
    ) -> SessionCapabilityState:
        sid = session_id.strip()
        if not sid:
            raise ValueError("session_id must be non-empty")
        now = time.time()
        st = SessionCapabilityState(
            session_id=sid,
            skill_a=skill_a.strip().lower(),
            scale_a=float(scale_a) if scale_a is not None else None,
            skill_b=skill_b.strip().lower() if skill_b else None,
            scale_b=float(scale_b) if scale_b is not None else None,
            mem_scale=max(0.0, min(1.875, float(mem_scale))),
            inline_code_switch=bool(inline_code_switch),
            ttl_s=self._default_ttl_s if ttl_s is None else float(ttl_s),
            updated_at=now,
        )
        with self._lock:
            self._sessions[sid] = st
            self._prune_locked(now)
        return st

    def release(self, session_id: str) -> bool:
        sid = session_id.strip()
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def clear_skill(self, skill_name: str) -> int:
        """Clear any session pins pointing to a swapped-out skill name."""
        key = skill_name.strip().lower()
        cleared = 0
        with self._lock:
            for sid in list(self._sessions.keys()):
                st = self._sessions[sid]
                if st.skill_a == key:
                    self._sessions.pop(sid, None)
                    cleared += 1
                elif st.skill_b == key:
                    st.skill_b = None
                    st.scale_b = None
                    cleared += 1
        return cleared

    def snapshot(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return [st.to_dict() for st in sorted(self._sessions.values(), key=lambda x: -x.updated_at)]


def parse_layered_skill_header(raw: str) -> tuple[str | None, float | None, str | None, float | None]:
    """Parse `X-FOK-Skill` supporting optional layering: `rust`, `rust+humanwrite-v2`, `rust:0.9+humanwrite-v2:0.7`."""
    s = (raw or "").strip()
    if not s or s.lower() in ("auto", "none", "off", "false", "0"):
        return None, None, None, None
    parts = [p.strip() for p in s.split("+") if p.strip()]
    if not parts:
        return None, None, None, None

    def _split_one(tok: str) -> tuple[str, float | None]:
        if ":" in tok:
            nm, sc = tok.rsplit(":", 1)
            try:
                return nm.strip().lower(), float(sc.strip())
            except ValueError:
                return tok.strip().lower(), None
        return tok.strip().lower(), None

    name_a, scale_a = _split_one(parts[0])
    if len(parts) >= 2:
        name_b, scale_b = _split_one(parts[1])
        return name_a, scale_a, name_b, scale_b
    return name_a, scale_a, None, None
