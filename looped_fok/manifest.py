"""
Declarative Bank Manifest & Serve Configuration (`looped_fok.manifest`).

Replaces hardcoded slot tables with a portable JSON/TOML manifest describing:
  - Mounted Post-Coda capability slots (Slot 0 memory + optional Slots 1..N skills)
  - Optional Pass-0 sentinel token mapping (for backends like Loom 0.3.0)
  - Optional SHA-256 activation gating for sidecar artifacts (fail-closed on mismatch)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Verified non-colliding Inkling 2 Mini `unused_` sentinel token IDs for the 32-channel Probe Bus.
# Skips non-unused reserved IDs: 200008, 200010, 200022, 200024, 200028, 200049.
CHANNEL_TOKEN_IDS: tuple[int, ...] = (
    200025, 200026, 200027,                                          # rows 0..2   (Slots 1..3, legacy Stage H!)
    200029, 200030, 200031, 200032, 200033, 200034, 200035, 200036, 200037,  # rows 3..11 (Domain Slots 4..12)
    200038, 200039, 200040,                                          # rows 12..14 (Style Slots 13..15)
    200041, 200042, 200043, 200044, 200045, 200046, 200047, 200048,  # rows 15..22 (Bus 0..7)
    200050, 200051, 200052, 200053, 200054, 200055, 200056,          # rows 23..29 (Bus 8..14)
    200007, 200009,                                                  # rows 30..31 (Bus 15..16)
)
TARGETED_BUS_HIT_TOKEN_ID = 200023
TARGETED_BUS_HIT_TOKEN = f"<|unused_{TARGETED_BUS_HIT_TOKEN_ID}|>"
STYLE_SLOT_RANGE = (13, 15)  # Inclusive style partition on 16-slot banks


def sentinel_token_for_slot(slot: int) -> str | None:
    """Return the canonical non-colliding sentinel token for GPU slot `1..15` (or None for Slot 0)."""
    if slot <= 0:
        return None
    idx = slot - 1
    if 0 <= idx < 15:
        return f"<|unused_{CHANNEL_TOKEN_IDS[idx]}|>"
    return None


def sentinel_token_for_bus_channel(channel: int) -> str | None:
    """Return the canonical non-colliding sentinel token for Probe Bus channel `0..31`."""
    if 0 <= channel < len(CHANNEL_TOKEN_IDS):
        return f"<|unused_{CHANNEL_TOKEN_IDS[channel]}|>"
    return None


@dataclass(frozen=True)
class SkillSlotSpec:
    """Metadata for a mounted Post-Coda SwiGLU capability cartridge slot."""

    name: str
    slot: int
    scale: float = 1.0
    sentinel_token: str | None = None
    description: str = ""
    kind: str = "skill"  # "memory" | "skill" | "hybrid" | "style"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillSlotSpec":
        slot = int(data["slot"])
        name = str(data["name"]).strip().lower()
        default_kind = "memory" if slot == 0 or name == "memory" else ("style" if STYLE_SLOT_RANGE[0] <= slot <= STYLE_SLOT_RANGE[1] else "skill")
        return cls(
            name=name,
            slot=slot,
            scale=float(data.get("scale", 1.0)),
            sentinel_token=str(data["sentinel_token"]) if data.get("sentinel_token") else sentinel_token_for_slot(slot),
            description=str(data.get("description", "")),
            kind=str(data.get("kind") or default_kind),
        )


@dataclass(frozen=True)
class SidecarArtifact:
    """Sidecar file entry for optional SHA-256 activation gating."""

    path: str
    sha256: str | None = None
    role: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SidecarArtifact":
        return cls(
            path=str(data["path"]),
            sha256=str(data["sha256"]).lower().strip() if data.get("sha256") else None,
            role=str(data.get("role", "")),
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


@dataclass
class BankManifest:
    """Declarative configuration for a mounted FOK bank & multi-slot adapter pack."""

    name: str = "inkling2-default-4slot"
    alpha: float = 0.35
    reader: str = "mlp"
    scope: int = 6
    slots: dict[str, SkillSlotSpec] = field(default_factory=dict)
    artifacts: list[SidecarArtifact] = field(default_factory=list)

    @classmethod
    def default(cls) -> "BankManifest":
        """Default 4-slot Stage H layout matching `fok_skill_bank_4slot_h1024.gguf`."""
        specs = [
            SkillSlotSpec("memory", slot=0, scale=1.0, sentinel_token=None, description="Stage E.2 memory-active Post-Coda SwiGLU adapter"),
            SkillSlotSpec("rust", slot=1, scale=1.0, sentinel_token="<|unused_200025|>", description="Rust systems v2 capability cartridge"),
            SkillSlotSpec("threejs", slot=2, scale=0.8, sentinel_token="<|unused_200026|>", description="Three.js / WebGL voxel capability cartridge"),
            SkillSlotSpec("z3", slot=3, scale=1.0, sentinel_token="<|unused_200027|>", description="Z3 SMT solver capability cartridge"),
        ]
        return cls(slots={s.name: s for s in specs})

    @classmethod
    def memory_only(cls) -> "BankManifest":
        """Minimal 1-slot configuration (Slot 0 memory adapter only)."""
        mem = SkillSlotSpec("memory", slot=0, scale=1.0, sentinel_token=None, description="Stage E.2 memory-active Post-Coda SwiGLU adapter")
        return cls(name="inkling2-memory-only", slots={"memory": mem})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BankManifest":
        raw_slots = data.get("slots") or []
        slots: dict[str, SkillSlotSpec] = {}
        if isinstance(raw_slots, dict):
            for k, v in raw_slots.items():
                spec_d = dict(v)
                spec_d.setdefault("name", k)
                sp = SkillSlotSpec.from_dict(spec_d)
                slots[sp.name] = sp
        else:
            for v in raw_slots:
                sp = SkillSlotSpec.from_dict(v)
                slots[sp.name] = sp
        if "memory" not in slots:
            slots["memory"] = SkillSlotSpec("memory", slot=0, scale=1.0)
        artifacts = [SidecarArtifact.from_dict(a) for a in (data.get("artifacts") or [])]
        return cls(
            name=str(data.get("name", "custom-bank")),
            alpha=float(data.get("alpha", 0.35)),
            reader=str(data.get("reader", "mlp")),
            scope=int(data.get("scope", 6)),
            slots=slots,
            artifacts=artifacts,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "BankManifest":
        p = Path(path)
        data = load_config_file(p)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alpha": self.alpha,
            "reader": self.reader,
            "scope": self.scope,
            "slots": [s.to_dict() for s in sorted(self.slots.values(), key=lambda x: x.slot)],
            "artifacts": [a.to_dict() for a in self.artifacts],
        }

    def memory_slot(self) -> SkillSlotSpec:
        return self.slots.get("memory", SkillSlotSpec("memory", slot=0, scale=1.0))

    def skill_by_name(self, name: str) -> SkillSlotSpec | None:
        spec = self.slots.get(name.strip().lower())
        if spec is None or spec.name == "memory":
            return None
        return spec

    def skill_tokens(self) -> dict[str, SkillSlotSpec]:
        return {
            sp.sentinel_token: sp
            for sp in self.slots.values()
            if sp.sentinel_token and sp.name != "memory"
        }

    def skill_names(self) -> list[str]:
        return [sp.name for sp in sorted(self.slots.values(), key=lambda x: x.slot) if sp.name != "memory"]

    def verify_artifacts(self, base_dir: str | Path | None = None) -> list[dict[str, str]]:
        """Fail-closed SHA-256 verification of all declared sidecar artifacts."""
        root = Path(base_dir) if base_dir else Path.cwd()
        results: list[dict[str, str]] = []
        for art in self.artifacts:
            p = Path(art.path).expanduser()
            if not p.is_absolute():
                p = (root / p).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Missing required FOK artifact ({art.role or 'sidecar'}): {p}")
            actual = sha256_file(p)
            if art.sha256 and actual != art.sha256:
                raise ValueError(
                    f"Artifact SHA-256 mismatch for {p} ({art.role or 'sidecar'}): "
                    f"expected {art.sha256}, got {actual}"
                )
            results.append({"path": str(p), "role": art.role, "sha256": actual, "status": "ok"})
        return results


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a `.json` or `.toml` config file using Python stdlib only."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if suffix == ".toml":
        try:
            import tomllib  # Python 3.11+
        except ImportError as exc:  # pragma: no cover - Python 3.10 fallback
            raise RuntimeError("TOML configs require Python 3.11+ (tomllib) or JSON format.") from exc
        return tomllib.loads(p.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported config file extension {suffix!r} (expected .json or .toml)")
