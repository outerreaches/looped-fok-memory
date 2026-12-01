"""Pluggable backend registry for `looped_fok`."""

from __future__ import annotations

from typing import Any

from .base import (
    BackendCapabilities,
    ByteLineStream,
    FOKBackend,
    FOKSignal,
    ListByteStream,
    ProbeStreamResult,
    UpstreamHTTPError,
)
from .loom import (
    PF_MM,
    UNIFIED_TOKENS,
    LoomBackend,
    inspect_delta_signal,
    inspect_skill_token,
    pack_adapter_ctrl,
    pack_ctrl,
    strip_leading_thinking_tag,
)


def create_backend(kind: str, **kwargs: Any) -> FOKBackend:
    """Instantiate a configured `FOKBackend` by name (`loom`, with `mlx`/`llamacpp` hooks ready)."""
    k = (kind or "loom").strip().lower()
    if k == "loom":
        return LoomBackend(**kwargs)
    if k == "mlx":
        raise NotImplementedError(
            "MLXBackend (Apple Silicon Metal) is scheduled for Phase 2 (`looped_fok.backends.mlx`). "
            "All FOKBackend contracts are ready; pass --backend loom on Linux/AMD hosts."
        )
    if k in ("llamacpp", "llama.cpp", "llama-cpp"):
        raise NotImplementedError(
            "LlamaCppBackend (macOS Metal + Windows/Linux CUDA) is scheduled for Phase 3 "
            "(`looped_fok.backends.llamacpp`)."
        )
    raise ValueError(f"Unknown FOK backend {kind!r} (supported: loom; planned: mlx, llamacpp)")


__all__ = [
    "BackendCapabilities",
    "ByteLineStream",
    "FOKBackend",
    "FOKSignal",
    "ListByteStream",
    "LoomBackend",
    "PF_MM",
    "ProbeStreamResult",
    "UNIFIED_TOKENS",
    "UpstreamHTTPError",
    "create_backend",
    "inspect_delta_signal",
    "inspect_skill_token",
    "pack_adapter_ctrl",
    "pack_ctrl",
    "strip_leading_thinking_tag",
]
