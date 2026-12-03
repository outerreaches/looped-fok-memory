"""
Pluggable Inference Backend Contract (`looped_fok.backends.base`).

All inference engines — Loom 0.3.0 (AMD ROCm), MLX (Apple Silicon Metal), and
patched llama.cpp (macOS Metal + Windows/Linux CUDA) — implement `FOKBackend`
so the proxy, memory store, scope policy filter, CLI, and parity harness remain
100% engine-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from ..manifest import BankManifest, SkillSlotSpec


@dataclass(frozen=True)
class BackendCapabilities:
    """Declares what a concrete inference backend supports natively."""

    name: str
    supports_native_skill_activation: bool = False  # True on MLX: Pass-0 activates Slot 1..3 in-pass (0 replay!)
    supports_sentinel_protocol: bool = True         # True on Loom / llama.cpp sentinel token signaling
    supports_multimodal: bool = True
    supports_prefix_cache: bool = True
    supports_hot_swap: bool = False                 # True when backend can hot-swap Post-Coda slots at runtime
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class FOKSignal:
    """Structured result of a Pass-0 + Coda FOK probe on a fresh user turn."""

    did_read: bool = False
    did_write: bool = False
    routed_category: str | None = None
    skill: SkillSlotSpec | None = None
    style_skill: SkillSlotSpec | None = None  # Optional parallel-layered style cartridge (Slots 13..15)
    skill_applied_in_pass: bool = False       # True when backend already activated the skill slot during probe!
    bus_hits: dict[int, float] = field(default_factory=dict)  # Generalized Probe Bus channel -> calibrated score
    raw_token: str | None = None
    latency_ms: float = 0.0

    @property
    def quadrant(self) -> str:
        return f"({int(self.did_read)},{int(self.did_write)})"


class ByteLineStream(ABC):
    """Closeable line-oriented byte stream (SSE lines) with explicit cancellation."""

    @abstractmethod
    def __iter__(self) -> Iterator[bytes]:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> "ByteLineStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ListByteStream(ByteLineStream):
    """In-memory closeable byte-line stream supporting resume after early `break`."""

    def __init__(self, lines: Iterable[bytes]) -> None:
        self._iter = iter(list(lines))
        self._closed = False

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        try:
            return next(self._iter)
        except StopIteration:
            self.close()
            raise

    def close(self) -> None:
        self._closed = True


@dataclass
class ProbeStreamResult:
    """Outcome of `backend.probe_turn(...)`: decoded FOK signal + live SSE stream."""

    signal: FOKSignal
    prebuffered_sse: list[bytes]
    stream: ByteLineStream

    def close(self) -> None:
        self.stream.close()


class UpstreamHTTPError(RuntimeError):
    """Normalized upstream HTTP error propagated cleanly by `FOKBackend`."""

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"Upstream HTTP {status_code}: {body[:300]}")
        self.status_code = status_code
        self.body = body


class FOKBackend(ABC):
    """Engine-agnostic interface for on-GPU Looped FOK & Post-Coda Capability Cartridges."""

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        raise NotImplementedError

    @abstractmethod
    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        """Return backend readiness metadata (or raise an exception if unreachable)."""
        raise NotImplementedError

    @abstractmethod
    def open_passthrough(self, payload: dict[str, Any], *, ephemeral: bool = False) -> ByteLineStream:
        """Stream a plain turn with FOK completely disabled (tool turns, aux calls, base replies).

        When ``ephemeral=True`` (e.g. auxiliary title/summary sub-calls), stateful backends must
        not bind or overwrite a retained conversation session.
        """
        raise NotImplementedError

    @abstractmethod
    def probe_turn(
        self,
        base_payload: dict[str, Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> ProbeStreamResult:
        """Run Pass-0 + Coda FOK probe on a fresh user turn and inspect token 0."""
        raise NotImplementedError

    @abstractmethod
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
        """Open a streaming replay with Post-Coda SwiGLU `slot` (and optional parallel layers) active."""
        raise NotImplementedError

    def probe_bus(
        self,
        base_payload: dict[str, Any],
        *,
        channel: int | None = None,
        fok_prefill: str | None = None,
    ) -> dict[int, float]:
        """Optional: run a KV-cached Probe Bus query (sweep Rows 12..31 if channel is None, else targeted channel 0..31)."""
        return {}

    @abstractmethod
    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a non-streaming OpenAI chat completion (used by async Write-FOK extractor)."""
        raise NotImplementedError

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
        """Optional: hot-swap Post-Coda SwiGLU weights & Pass-0 probe into GPU `slot` (>= 1) at runtime."""
        raise NotImplementedError(f"{type(self).__name__} does not implement live GPU slot hot-swap.")

    def clear_slots(self, slots: list[int]) -> dict[str, Any]:
        """Optional: eject/zero one or more non-memory GPU slots (`slot >= 1`) and disarm their probes."""
        raise NotImplementedError(f"{type(self).__name__} does not implement live GPU slot ejection.")

    def count_input_tokens(self, messages: list[dict[str, Any]]) -> int | None:
        """Optional: return exact tokenized prompt length (including chat template) for L5 patch offsets."""
        return None

    def close(self) -> None:
        """Release any backend resources or connection pools."""
        return None
