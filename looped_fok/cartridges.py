"""
Hot-Swappable `.fokpkg` v2 Capability Cartridge Manager (`looped_fok.cartridges`).

Manages portable `.fokpkg` v2 zip bundles (`manifest.json` + optional `memories.db`,
`adapter.gguf`, and `router_probe.npz`) with fail-closed SHA-256 verification:

  - Reference-Only cartridges (`memories.db`): hot-mount / hot-unmount in <2 ms
    with strict per-cartridge scope isolation via SQLite WAL+FTS5.
  - Skill / Style / Hybrid cartridges (`adapter.gguf` + optional `router_probe.npz`
    + optional `memories.db`): live GPU slot hot-swap via `backend.hot_swap_slot(...)`
    (~2.8s on Loom 0.3.0 via zero-restart unregister->register, <15 ms on Apple Silicon MLX),
    plus automatic Hybrid reference DB co-mounting and instant runtime `scale` / `pin` controls.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .manifest import BankManifest, SkillSlotSpec, sentinel_token_for_slot
from .ref_gate import CalibratedRefGate
from .sqlite_store import SQLiteMemoryStore
from .sensory import SensoryAudioEngine
from .store import ScopePolicyFilter

LOG = logging.getLogger("looped_fok.cartridges")

FOKPKG_SCHEMA_VERSION = "2.0"
VALID_KINDS = ("reference_only", "skill", "hybrid", "style", "sensory_audio")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "has", "had",
        "are", "was", "were", "will", "would", "could", "should", "can", "may",
        "might", "must", "not", "but", "you", "your", "our", "their", "his", "her",
        "its", "they", "them", "she", "him", "who", "whom", "whose", "what", "which",
        "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such", "only", "own", "same", "than", "too", "very",
        "just", "also", "into", "onto", "over", "under", "about", "above", "after",
        "before", "between", "during", "through", "while", "because", "since", "until",
        "unless", "though", "although", "here", "there", "then", "now", "please",
        "help", "make", "write", "give", "tell", "show", "explain", "need", "want",
        "like", "get", "set", "let", "use", "using", "used", "work", "working",
        "code", "file", "files", "project", "hey", "hello", "does", "did", "done", "out",
        # Generic conversational & agent-workflow words (prevent incidental card-body matches)
        "chat", "draft", "drafts", "old", "new", "one", "two", "delete", "remove",
        "create", "update", "add", "check", "find", "look", "read", "run", "list",
        "print", "save", "load", "open", "close", "start", "stop", "send", "reply",
        "turn", "step", "text", "line", "lines", "note", "notes", "post", "thread",
        "message", "messages", "session", "user", "model", "test", "tests", "data",
        "value", "name", "type", "time", "build", "fix", "change", "changes", "clean",
        "clear", "good", "best", "first", "last", "next", "back", "still", "well",
        "even", "much", "many", "yes", "okay", "sure", "thanks", "thank", "try",
        "see", "put", "keep", "move", "copy", "edit", "view", "info", "item", "items",
        "ref", "skill", "domain",
    }
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_fokpkg_v2(
    out_path: str | Path,
    *,
    name: str,
    scope: str,
    kind: str,
    description: str = "",
    version: str = "1.0.0",
    recommended_scale: float = 0.8,
    memories_db: str | Path | None = None,
    adapter_gguf: str | Path | None = None,
    router_probe_npz: str | Path | None = None,
    ref_gate_npz: str | Path | bytes | None = None,
    tok_gate_npz: str | Path | bytes | None = None,
    ridge_l5_npz: str | Path | bytes | None = None,
    auto_ref_gate: bool = True,
    gate: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a SHA-256 verified `.fokpkg` v2 bundle zip archive."""
    norm_kind = kind.strip().lower()
    if norm_kind not in VALID_KINDS:
        raise ValueError(f"Unsupported cartridge kind {kind!r}; expected one of {VALID_KINDS}")
    entries: list[tuple[str, bytes]] = []
    if memories_db is not None:
        entries.append(("memories.db", Path(memories_db).expanduser().read_bytes()))
    if adapter_gguf is not None:
        entries.append(("adapter.gguf", Path(adapter_gguf).expanduser().read_bytes()))
    if router_probe_npz is not None:
        entries.append(("router_probe.npz", Path(router_probe_npz).expanduser().read_bytes()))
    if tok_gate_npz is not None:
        raw_tg = tok_gate_npz if isinstance(tok_gate_npz, (bytes, bytearray)) else Path(tok_gate_npz).expanduser().read_bytes()
        entries.append(("tok_gate.npz", bytes(raw_tg)))
    if ridge_l5_npz is not None:
        raw_rl5 = ridge_l5_npz if isinstance(ridge_l5_npz, (bytes, bytearray)) else Path(ridge_l5_npz).expanduser().read_bytes()
        entries.append(("ridge_l5.npz", bytes(raw_rl5)))
    if ref_gate_npz is not None:
        raw_gate = ref_gate_npz if isinstance(ref_gate_npz, (bytes, bytearray)) else Path(ref_gate_npz).expanduser().read_bytes()
        entries.append(("ref_gate.npz", bytes(raw_gate)))
    elif memories_db is not None and auto_ref_gate:
        cal_gate = CalibratedRefGate.train_from_sqlite(
            memories_db,
            name=name.strip().lower(),
            scope=scope.strip(),
            description=description.strip(),
        )
        entries.append(("ref_gate.npz", cal_gate.to_bytes()))
    if not entries:
        raise ValueError("A .fokpkg v2 bundle must contain at least one of memories.db, adapter.gguf, or ridge_l5.npz")

    manifest: dict[str, Any] = dict(extra_meta or {})
    manifest.update(
        {
            "schema_version": FOKPKG_SCHEMA_VERSION,
            "name": name.strip().lower(),
            "version": str(version),
            "kind": norm_kind,
            "scope": scope.strip(),
            "description": description.strip(),
            "recommended_scale": float(recommended_scale),
            "files": {arc: _sha256_bytes(raw) for arc, raw in entries},
        }
    )
    if gate is not None:
        manifest["gate"] = gate

    dst = Path(out_path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        for arc, raw in entries:
            zf.writestr(arc, raw)
    return manifest


def verify_fokpkg_v2(pkg_path: str | Path) -> tuple[bool, str, dict[str, Any] | None]:
    """Fail-closed SHA-256 verification of a `.fokpkg` v2 bundle."""
    p = Path(pkg_path).expanduser()
    if not p.exists():
        return False, f"file not found: {p}", None
    try:
        with zipfile.ZipFile(p, "r") as zf:
            names = set(zf.namelist())
            if "manifest.json" not in names:
                return False, "missing manifest.json", None
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            if str(manifest.get("schema_version")) != FOKPKG_SCHEMA_VERSION:
                return False, f"unsupported schema_version={manifest.get('schema_version')!r}", None
            files = manifest.get("files")
            if not isinstance(files, dict) or not files:
                return False, "manifest.files missing or empty", None
            for fname, expected in files.items():
                if fname not in names:
                    return False, f"missing declared file {fname!r}", None
                actual = _sha256_bytes(zf.read(fname))
                if actual != str(expected).lower().strip():
                    return False, f"sha256 mismatch for {fname!r}", None
            return True, "ok", manifest
    except Exception as exc:
        return False, str(exc), None


def load_adapter_weights_from_bytes(raw_gguf: bytes, target_h: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read `fok.ad_wg/wu/wd` float32 tensors from a single-slot GGUF payload and zero-pad to `target_h`."""
    import tempfile
    import gguf

    with tempfile.NamedTemporaryFile("wb", suffix=".gguf", delete=False) as tf:
        tf.write(raw_gguf)
        tmp = Path(tf.name)
    try:
        r = gguf.GGUFReader(str(tmp))
        tmap = {ten.name: np.array(ten.data, dtype=np.float32).copy() for ten in r.tensors}
        wg = tmap["fok.ad_wg"]
        wu = tmap["fok.ad_wu"]
        wd = tmap["fok.ad_wd"]
    finally:
        tmp.unlink(missing_ok=True)

    h = int(wg.shape[0])
    if wg.shape != (h, 2304) or wu.shape != (h, 2304) or wd.shape != (2304, h):
        raise ValueError(f"Unexpected Post-Coda tensor shapes: wg={wg.shape}, wu={wu.shape}, wd={wd.shape}")
    if h == target_h:
        return wg, wu, wd
    if h > target_h:
        raise ValueError(f"Adapter hidden dim {h} exceeds target_h={target_h}")
    wg_p = np.zeros((target_h, 2304), dtype=np.float32)
    wu_p = np.zeros((target_h, 2304), dtype=np.float32)
    wd_p = np.zeros((2304, target_h), dtype=np.float32)
    wg_p[:h, :] = wg
    wu_p[:h, :] = wu
    wd_p[:, :h] = wd
    return wg_p, wu_p, wd_p


def load_probe_from_bytes(raw_npz: bytes) -> tuple[np.ndarray, float]:
    """Read a Pass-0 linear router probe `(w [4608], b scalar)` from `.npz` bytes."""
    with np.load(io.BytesIO(raw_npz)) as z:
        w = np.asarray(z["w"], dtype=np.float32).reshape(4608)
        b_arr = np.asarray(z["b"], dtype=np.float32).reshape(-1)
        b = float(b_arr[0])
    return w, b


def load_tok_gate_from_bytes(raw_npz: bytes) -> tuple[np.ndarray, float]:
    """Read an optional Post-Coda per-token logistic gate `(w [2304], b scalar)` from `.npz` bytes."""
    with np.load(io.BytesIO(raw_npz)) as z:
        w = np.asarray(z["w"], dtype=np.float32).reshape(2304)
        b_arr = np.asarray(z["b"], dtype=np.float32).reshape(-1)
        b = float(b_arr[0])
    return w, b


@dataclass
class CartridgeRecord:
    """Catalog entry for a discovered `.fokpkg` v2 bundle on disk."""

    name: str
    path: str
    kind: str
    scope: str
    version: str = "1.0.0"
    description: str = ""
    recommended_scale: float = 0.8
    has_memories: bool = False
    has_adapter: bool = False
    has_probe: bool = False
    has_ref_gate: bool = False
    has_tok_gate: bool = False
    has_sensory_ridge: bool = False
    bundle_sha256: str = ""
    size_bytes: int = 0
    gate: dict[str, Any] = field(default_factory=dict)
    verified: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _MountedRefHandle:
    name: str
    scope: str
    kind: str
    db_path: Path
    store: SQLiteMemoryStore
    card_count: int
    mounted_at: float
    ref_gate: CalibratedRefGate | None = None


class CartridgeManager:
    """Thread-safe runtime registry & hot-swap coordinator for `.fokpkg` v2 cartridges."""

    def __init__(
        self,
        *,
        manifest: BankManifest,
        cartridge_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        state_path: str | Path | None = None,
        backend: Any | None = None,
    ) -> None:
        self.manifest = manifest
        self.cartridge_dir = Path(cartridge_dir).expanduser() if cartridge_dir else None
        self.cache_dir = (
            Path(cache_dir).expanduser()
            if cache_dir
            else (
                (self.cartridge_dir / ".cache")
                if self.cartridge_dir
                else Path.home() / ".local/share/looped-fok/cartridge_cache"
            )
        )
        self.state_path: Path | None = (
            Path(state_path).expanduser()
            if state_path is not None
            else ((self.cartridge_dir / "cartridge_state.json") if self.cartridge_dir else None)
        )
        self.backend = backend
        self._lock = threading.RLock()
        self._swap_lock = threading.Lock()
        self._restoring_state = False
        self._catalog: dict[str, CartridgeRecord] = {}
        self._mounted_refs: dict[str, _MountedRefHandle] = {}
        self.sensory = SensoryAudioEngine()
        self._slot_to_cartridge: dict[int, str] = {}
        self._slot_scales: dict[int, float] = {
            sp.slot: float(sp.scale) for sp in manifest.slots.values()
        }
        self._pinned_skill: str | None = None  # None = auto, "off" = disabled, "<name>" = pinned
        self._restored_enable_skills: bool | None = None
        self._persisted_enable_skills: bool | None = None
        self._swap_in_progress: bool = False
        self._last_swap: dict[str, Any] | None = None
        self._last_swap_error: dict[str, Any] | None = None
        self._bank_audit: dict[str, Any] | None = None

        # Pre-seed slot map from initial manifest
        for sp in manifest.slots.values():
            if sp.slot > 0:
                self._slot_to_cartridge[sp.slot] = sp.name

        if self.cartridge_dir is not None:
            # Guard initial rescan/audit so auto-mounting hybrid refs never clobbers
            # persisted `cartridge_state.json` before `_restore_state()` reads it.
            self._restoring_state = True
            try:
                self.rescan()
                self.audit_bank_sync()
            finally:
                self._restoring_state = False
            self._restore_state()

    @property
    def restored_enable_skills(self) -> bool | None:
        return self._restored_enable_skills

    def save_state(self, *, enable_skills: bool | None = None) -> None:
        """Atomically persist runtime cartridge config (`cartridge_state.json`) across restarts."""
        if self.state_path is None or self._restoring_state:
            return
        with self._lock:
            if enable_skills is not None:
                self._persisted_enable_skills = bool(enable_skills)
            payload = {
                "schema_version": "1",
                "updated_at": round(time.time(), 3),
                "enable_skills": self._persisted_enable_skills,
                "pinned_skill": self._pinned_skill,
                "slot_scales": {
                    str(sp.slot): round(float(sp.scale), 4)
                    for sp in sorted(self.manifest.slots.values(), key=lambda x: x.slot)
                },
                "mounted_references": sorted(
                    h.name for h in self._mounted_refs.values() if h.kind == "reference_only"
                ),
            }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception as exc:
            LOG.warning("Failed to persist cartridge state to %s: %s", self.state_path, exc)

    def _restore_state(self) -> None:
        """Restore persisted `cartridge_state.json` after startup shelf scan & bank audit."""
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
        except Exception as exc:
            LOG.warning("Ignoring corrupt cartridge state %s: %s", self.state_path, exc)
            return

        self._restoring_state = True
        try:
            if isinstance(raw.get("enable_skills"), bool):
                self._restored_enable_skills = raw["enable_skills"]
                self._persisted_enable_skills = raw["enable_skills"]

            scales = raw.get("slot_scales")
            if isinstance(scales, dict):
                for sl_k, sc_v in scales.items():
                    try:
                        sl_key: int | str = int(sl_k) if str(sl_k).isdigit() else str(sl_k)
                        self.set_slot_scale(sl_key, float(sc_v))
                    except Exception:
                        pass

            pin = raw.get("pinned_skill")
            if pin is not None:
                try:
                    self.set_pinned_skill(str(pin))
                except KeyError:
                    LOG.info("Skipping stale persisted pinned_skill=%r (not mounted in current bank)", pin)

            refs = raw.get("mounted_references")
            if isinstance(refs, list):
                for rname in refs:
                    if isinstance(rname, str) and rname.strip():
                        try:
                            self.mount_reference(rname)
                        except Exception as exc:
                            LOG.info("Skipping persisted reference cartridge %r on restore: %s", rname, exc)
        finally:
            self._restoring_state = False

    # ------------------------------------------------------------------
    # Discovery & Inspection
    # ------------------------------------------------------------------
    def rescan(self) -> list[dict[str, Any]]:
        """Scan `cartridge_dir` for `.fokpkg` v2 bundles and fail-closed verify each."""
        with self._lock:
            found: dict[str, CartridgeRecord] = {}
            if self.cartridge_dir is not None and self.cartridge_dir.exists():
                for p in sorted(self.cartridge_dir.glob("*.fokpkg")):
                    ok, msg, man = verify_fokpkg_v2(p)
                    size = p.stat().st_size
                    if not ok or man is None:
                        rec = CartridgeRecord(
                            name=p.stem.lower(),
                            path=str(p),
                            kind="invalid",
                            scope="",
                            size_bytes=size,
                            verified=False,
                            error=msg,
                        )
                    else:
                        files = man.get("files") or {}
                        rec = CartridgeRecord(
                            name=str(man["name"]).strip().lower(),
                            path=str(p),
                            kind=str(man.get("kind", "reference_only")).strip().lower(),
                            scope=str(man.get("scope", f"ref:{man['name']}")),
                            version=str(man.get("version", "1.0.0")),
                            description=str(man.get("description", "")),
                            recommended_scale=float(man.get("recommended_scale", 0.8)),
                            has_memories="memories.db" in files,
                            has_adapter="adapter.gguf" in files,
                            has_probe="router_probe.npz" in files,
                            has_ref_gate="ref_gate.npz" in files,
                            has_tok_gate="tok_gate.npz" in files,
                            has_sensory_ridge="ridge_l5.npz" in files,
                            bundle_sha256=_sha256_bytes(p.read_bytes()),
                            size_bytes=size,
                            gate=dict(man.get("gate") or {}),
                            verified=True,
                        )
                    found[rec.name] = rec
            self._catalog = found
            # Auto-mount lightweight L5 sensory ridge matrices (encoders stay lazy until audio arrives)
            for rec in found.values():
                if rec.verified and rec.has_sensory_ridge:
                    try:
                        self.mount_sensory(rec.name)
                    except Exception as exc:
                        LOG.warning("Failed to auto-mount sensory cartridge %s: %s", rec.name, exc)
            return [r.to_dict() for r in found.values()]

    def mount_sensory(self, name: str) -> dict[str, Any]:
        """Load a verified `.fokpkg` v2 `ridge_l5.npz` into the live `SensoryAudioEngine`."""
        key = name.strip().lower()
        with self._lock:
            rec = self._catalog.get(key)
            if rec is None:
                raise KeyError(f"Unknown cartridge {name!r}")
            if not rec.verified:
                raise ValueError(f"Cartridge {name!r} failed SHA-256 verification: {rec.error}")
            if not rec.has_sensory_ridge:
                raise ValueError(f"Cartridge {name!r} has no ridge_l5.npz payload")
        ok, msg, _ = verify_fokpkg_v2(rec.path)
        if not ok:
            raise ValueError(f"Fail-closed SHA-256 check failed: {msg}")
        with zipfile.ZipFile(rec.path, "r") as zf:
            raw_npz = zf.read("ridge_l5.npz")
        return self.sensory.load_ridge_npz_bytes(key, raw_npz)

    def unmount_sensory(self, name: str) -> dict[str, Any]:
        return self.sensory.unmount_cartridge(name.strip().lower())

    def get_record(self, name: str) -> CartridgeRecord | None:
        with self._lock:
            return self._catalog.get(name.strip().lower())

    def audit_bank_sync(self) -> dict[str, Any] | None:
        """Compare actual GPU bank rows (`fok.ad_wg[1..3]`) against `.fokpkg` shelf and reconcile manifest.

        Prevents manifest/dashboard drift after crashes or restarts where disk bank differs from startup defaults.
        """
        if self.backend is None or not hasattr(self.backend, "read_bank_slot_weights"):
            return None
        info = self.backend.read_bank_slot_weights()
        if not info or info.get("ad_wg") is None:
            return None
        bank_wg = np.asarray(info["ad_wg"], dtype=np.float32)
        n_slots = int(bank_wg.shape[0])
        if n_slots < 2:
            return None

        # Build normalized flat signature vector per shelf adapter (first 16 rows is fast & unique)
        shelf_sigs: dict[str, tuple[CartridgeRecord, np.ndarray]] = {}
        with self._lock:
            recs = [r for r in self._catalog.values() if r.verified and r.has_adapter]
        for rec in recs:
            try:
                with zipfile.ZipFile(rec.path, "r") as zf:
                    wg, _, _ = load_adapter_weights_from_bytes(zf.read("adapter.gguf"), target_h=int(bank_wg.shape[1]))
                v = wg[:16].reshape(-1).astype(np.float64)
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-9:
                    shelf_sigs[rec.name] = (rec, v / nrm)
            except Exception:
                continue

        if not shelf_sigs:
            return None

        reconciled: list[dict[str, Any]] = []
        slot_report: dict[str, Any] = {}
        with self._lock:
            for slot in range(1, n_slots):
                row_v = bank_wg[slot, :16].reshape(-1).astype(np.float64)
                rn = float(np.linalg.norm(row_v))
                if rn <= 1e-9:
                    slot_report[str(slot)] = {"matched": None, "cos": 0.0, "status": "empty"}
                    for k_old in [k for k, sp in self.manifest.slots.items() if sp.slot == slot]:
                        if k_old != "memory":
                            self.manifest.slots.pop(k_old, None)
                    self._slot_to_cartridge.pop(slot, None)
                    continue
                row_u = row_v / rn
                best_name: str | None = None
                best_rec: CartridgeRecord | None = None
                best_cos = -1.0
                for cname, (crec, cvec) in shelf_sigs.items():
                    c = float(np.dot(row_u, cvec))
                    if c > best_cos:
                        best_cos = c
                        best_name = cname
                        best_rec = crec
                cur_name = self._slot_to_cartridge.get(slot)
                slot_report[str(slot)] = {
                    "manifest_before": cur_name,
                    "matched": best_name if best_cos >= 0.995 else None,
                    "cos": round(best_cos, 4),
                }
                if best_name is not None and best_rec is not None and best_cos >= 0.995:
                    if cur_name != best_name:
                        # Reconcile manifest to actual bank weights!
                        for k_old in [k for k, sp in self.manifest.slots.items() if sp.slot == slot]:
                            if k_old != "memory":
                                self.manifest.slots.pop(k_old, None)
                        sentinel = sentinel_token_for_slot(slot)
                        # Handle duplicate cartridge loaded in two slots without key collision
                        slot_key = best_name if best_name not in self.manifest.slots else f"{best_name}_s{slot}"
                        self.manifest.slots[slot_key] = SkillSlotSpec(
                            name=slot_key,
                            slot=slot,
                            scale=best_rec.recommended_scale,
                            sentinel_token=sentinel,
                            description=best_rec.description or f"Reconciled {best_rec.kind} cartridge",
                        )
                        self._slot_to_cartridge[slot] = slot_key
                        self._slot_scales[slot] = best_rec.recommended_scale
                        reconciled.append({"slot": slot, "from": cur_name, "to": slot_key, "cos": round(best_cos, 4)})
                    if best_rec.has_memories and best_name not in self._mounted_refs:
                        try:
                            self.mount_reference(best_name)
                        except Exception:
                            pass

            self._bank_audit = {
                "ts": time.time(),
                "bank_path": info.get("bank_path"),
                "slots": slot_report,
                "reconciled": reconciled,
            }
            if self._pinned_skill and self._pinned_skill != "off" and self.manifest.skill_by_name(self._pinned_skill) is None:
                LOG.info("Clearing stale pinned_skill=%r after bank audit", self._pinned_skill)
                self._pinned_skill = None
            if reconciled:
                LOG.warning("Bank-to-manifest startup audit reconciled %d drifted slot(s): %s", len(reconciled), reconciled)
            return self._bank_audit

    # ------------------------------------------------------------------
    # Instant (<2ms) Reference-Only / Hybrid DB Hot-Mount & Retrieval
    # ------------------------------------------------------------------
    def mount_reference(self, name: str) -> dict[str, Any]:
        """Extract & mount a verified cartridge's `memories.db` live (<2 ms, zero restart)."""
        key = name.strip().lower()
        with self._lock:
            rec = self._catalog.get(key)
            if rec is None:
                raise KeyError(f"Unknown cartridge {name!r}")
            if not rec.verified:
                raise ValueError(f"Cartridge {name!r} failed verification: {rec.error}")
            if not rec.has_memories:
                raise ValueError(f"Cartridge {name!r} has no memories.db payload")
            if key in self._mounted_refs:
                h = self._mounted_refs[key]
                return {"status": "already_mounted", "name": key, "scope": h.scope, "cards": h.card_count}

            ok, msg, _ = verify_fokpkg_v2(rec.path)
            if not ok:
                raise ValueError(f"Fail-closed SHA-256 check failed on mount: {msg}")

            out_dir = self.cache_dir / f"{key}_{rec.bundle_sha256[:12]}"
            out_dir.mkdir(parents=True, exist_ok=True)
            db_file = out_dir / "memories.db"
            gate_file = out_dir / "ref_gate.npz"
            ref_gate: CalibratedRefGate | None = None
            with zipfile.ZipFile(rec.path, "r") as zf:
                db_file.write_bytes(zf.read("memories.db"))
                if "ref_gate.npz" in zf.namelist():
                    raw_gate = zf.read("ref_gate.npz")
                    ref_gate = CalibratedRefGate.from_bytes(raw_gate)
                    if ref_gate.is_stale:
                        LOG.info("Embedded ref_gate for %s uses an older feature version; retraining from cards", key)
                        ref_gate = None
                    else:
                        gate_file.write_bytes(raw_gate)

            store = SQLiteMemoryStore(db_file, policy=ScopePolicyFilter(), default_top_k=5)
            n_cards = store.count_active()
            if ref_gate is None and n_cards > 0:
                if gate_file.exists():
                    try:
                        ref_gate = CalibratedRefGate.from_bytes(gate_file.read_bytes())
                        if ref_gate.is_stale:
                            ref_gate = None
                    except Exception:
                        ref_gate = None
                if ref_gate is None:
                    try:
                        ref_gate = CalibratedRefGate.train_from_sqlite(
                            db_file,
                            name=key,
                            scope=rec.scope,
                            description=rec.description,
                        )
                        gate_file.write_bytes(ref_gate.to_bytes())
                    except Exception as exc:
                        LOG.warning("Auto-training fallback ref_gate for %s failed: %s", key, exc)
            self._mounted_refs[key] = _MountedRefHandle(
                name=key,
                scope=rec.scope,
                kind=rec.kind,
                db_path=db_file,
                store=store,
                card_count=n_cards,
                mounted_at=time.time(),
                ref_gate=ref_gate,
            )
            LOG.info(
                "Hot-mounted cartridge reference DB: %s (scope=%s, cards=%d, ref_gate=%s)",
                key, rec.scope, n_cards, "calibrated" if ref_gate is not None else "lexical",
            )
            res = {
                "status": "mounted",
                "name": key,
                "scope": rec.scope,
                "cards": n_cards,
                "has_ref_gate": ref_gate is not None,
            }
        self.save_state()
        return res

    def unmount_reference(self, name: str) -> dict[str, Any]:
        """Immediately unmount a cartridge's reference DB."""
        key = name.strip().lower()
        with self._lock:
            h = self._mounted_refs.pop(key, None)
            if h is None:
                return {"status": "not_mounted", "name": key}
            try:
                h.store.close()
            except Exception:
                pass
            LOG.info("Unmounted cartridge reference DB: %s", key)
        self.save_state()
        return {"status": "unmounted", "name": key}

    def retrieve_reference_context(
        self,
        query: str,
        *,
        active_skill: str | None = None,
        top_k: int = 5,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve grounded reference cards from mounted cartridges for the current user turn.

        - Mounted `reference_only` cartridges participate whenever FTS5 finds a strong keyword hit.
        - Mounted `hybrid` cartridges participate when `active_skill` matches them (or when explicitly
          mounted as a reference pack and FTS5 finds a match).
        """
        q = (query or "").strip()
        if not q:
            return "", []
        with self._lock:
            handles = list(self._mounted_refs.values())
        if not handles:
            return "", []

        active_key = active_skill.strip().lower() if active_skill else None
        blocks: list[str] = []
        meta: list[dict[str, Any]] = []

        for h in handles:
            is_active_hybrid = active_key is not None and h.name == active_key
            # If a hybrid cartridge isn't currently the triggered skill, require a stronger match
            # by querying normally and checking whether FTS5 returned relevant hits.
            if h.kind == "hybrid" and active_key is not None and not is_active_hybrid:
                continue

            gate_score: float | None = None
            if not is_active_hybrid and h.ref_gate is not None:
                gate_score = h.ref_gate.score(q)
                if gate_score <= 0.0:
                    continue

            ctx = {"tenant_id": "default", "allowed_scopes": [h.scope, "global"]}
            try:
                res = h.store.query_by_category("fact_constraint", q, ctx, top_k=top_k)
                mems = res.get("memories") or []
            except Exception as exc:
                LOG.warning("Cartridge %s FTS5 query error: %s", h.name, exc)
                continue
            if not mems:
                continue
            # Fallback lexical anchor gate ONLY if cartridge has no calibrated ref_gate
            if not is_active_hybrid and h.ref_gate is None:
                q_toks = {
                    t.lower()
                    for t in _TOKEN_RE.findall(q)
                    if len(t) >= 3 and t.lower() not in _STOPWORDS
                }
                if not q_toks:
                    continue
                top_key_toks = {
                    t.lower()
                    for t in _TOKEN_RE.findall(str(mems[0].get("key", "")))
                    if len(t) >= 3 and t.lower() not in _STOPWORDS
                }
                anchor_blob = f"{mems[0].get('key', '')} {' '.join(mems[0].get('tags') or [])} {h.name} {h.scope}"
                top_anchor_toks = {
                    t.lower()
                    for t in _TOKEN_RE.findall(anchor_blob)
                    if len(t) >= 3 and t.lower() not in _STOPWORDS
                }
                top_blob = f"{mems[0].get('key', '')} {mems[0].get('value', '')} {' '.join(mems[0].get('tags') or [])}"
                top_toks = {
                    t.lower()
                    for t in _TOKEN_RE.findall(top_blob)
                    if len(t) >= 3 and t.lower() not in _STOPWORDS
                }
                anchor_hits = q_toks & top_anchor_toks
                if not anchor_hits:
                    continue
                overlap = q_toks & top_toks
                key_specific_hit = any(len(t) >= 6 for t in (q_toks & top_key_toks))
                if len(overlap) < 2 and not key_specific_hit:
                    continue
            lines = "\n".join(f"- [{m['key']}]: {m['value']}" for m in mems)
            blocks.append(f"[FOK_MEMORY: Cartridge {h.name} ({h.scope})]\n{lines}\n[/FOK_MEMORY]")
            entry_meta: dict[str, Any] = {
                "cartridge": h.name,
                "scope": h.scope,
                "count": len(mems),
                "keys": [m["key"] for m in mems],
            }
            if gate_score is not None:
                entry_meta["gate_score"] = round(gate_score, 3)
            meta.append(entry_meta)
        return "\n\n".join(blocks), meta

    # ------------------------------------------------------------------
    # Live GPU Slot Hot-Swap (Loom 0.3.0 ~2.8s | MLX <15ms)
    # ------------------------------------------------------------------
    def swap_gpu_slot(
        self,
        name: str,
        slot: int,
        *,
        scale: float | None = None,
    ) -> dict[str, Any]:
        """Hot-swap a verified `.fokpkg` v2 adapter cartridge into GPU Slot `slot` (1..N)."""
        key = name.strip().lower()
        if slot < 1:
            raise ValueError("Slot 0 is reserved for the Stage E.2 memory adapter; use slot >= 1.")
        if self.backend is None:
            raise RuntimeError("No inference backend attached to CartridgeManager.")

        with self._lock:
            rec = self._catalog.get(key)
            if rec is None:
                raise KeyError(f"Unknown cartridge {name!r}")
            if not rec.verified:
                raise ValueError(f"Cartridge {name!r} failed SHA-256 verification: {rec.error}")
            if not rec.has_adapter:
                raise ValueError(f"Cartridge {name!r} has no adapter.gguf (use mount_reference instead)")

        caps = self.backend.capabilities()
        if not getattr(caps, "supports_hot_swap", False):
            raise NotImplementedError(f"Backend {caps.name!r} does not support live GPU slot hot-swap.")
        max_slots = int(caps.extra.get("max_slots", 4))
        if slot >= max_slots:
            raise ValueError(f"Slot {slot} out of range for backend {caps.name!r} (max_slots={max_slots})")

        eff_scale = float(rec.recommended_scale if scale is None else scale)
        eff_scale = max(0.0, min(1.15, eff_scale))

        t0 = time.perf_counter()
        if not self._swap_lock.acquire(blocking=False):
            raise RuntimeError("Another GPU cartridge hot-swap is already in progress; wait a few seconds and retry.")
        try:
            with self._lock:
                self._swap_in_progress = True
            try:
                ok, msg, _ = verify_fokpkg_v2(rec.path)
                if not ok:
                    raise ValueError(f"Fail-closed SHA-256 check failed before GPU swap: {msg}")
                with zipfile.ZipFile(rec.path, "r") as zf:
                    wg, wu, wd = load_adapter_weights_from_bytes(zf.read("adapter.gguf"))
                    if rec.has_probe:
                        pw, pb = load_probe_from_bytes(zf.read("router_probe.npz"))
                    else:
                        pw = np.zeros((4608,), dtype=np.float32)
                        pb = -10.0
                    if rec.has_tok_gate and "tok_gate.npz" in zf.namelist():
                        tg_w, tg_b = load_tok_gate_from_bytes(zf.read("tok_gate.npz"))
                    else:
                        tg_w, tg_b = None, None

                swap_kw: dict[str, Any] = {
                    "name": key,
                    "wg": wg,
                    "wu": wu,
                    "wd": wd,
                    "probe_w": pw,
                    "probe_b": pb,
                    "scale": eff_scale,
                }
                if tg_w is not None and tg_b is not None:
                    swap_kw["tok_gate_w"] = tg_w
                    swap_kw["tok_gate_b"] = tg_b
                backend_res = self.backend.hot_swap_slot(slot, **swap_kw)

                # Update live manifest & hybrid reference mounts atomically
                with self._lock:
                    prev_name = self._slot_to_cartridge.get(slot)
                    for k_old in [k for k, sp in self.manifest.slots.items() if sp.slot == slot or k == key]:
                        if k_old != "memory":
                            self.manifest.slots.pop(k_old, None)
                    sentinel = sentinel_token_for_slot(slot)
                    self.manifest.slots[key] = SkillSlotSpec(
                        name=key,
                        slot=slot,
                        scale=eff_scale,
                        sentinel_token=sentinel,
                        description=rec.description or f"Hot-swapped {rec.kind} cartridge",
                    )
                    self._slot_to_cartridge[slot] = key
                    self._slot_scales[slot] = eff_scale

                    if prev_name and prev_name != key:
                        if self._pinned_skill == prev_name:
                            LOG.info("Clearing pinned_skill=%r because Slot %d was swapped to %r", prev_name, slot, key)
                            self._pinned_skill = None
                        prev_rec = self._catalog.get(prev_name)
                        if prev_rec and prev_rec.kind == "hybrid" and prev_name in self._mounted_refs:
                            self.unmount_reference(prev_name)
                    ref_info = None
                    if rec.has_memories:
                        ref_info = self.mount_reference(key)

                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self._last_swap_error = None
                    self._last_swap = {
                        "ts": time.time(),
                        "cartridge": key,
                        "slot": slot,
                        "scale": eff_scale,
                        "replaced": prev_name,
                        "elapsed_ms": elapsed_ms,
                        "backend": backend_res,
                    }
                self.save_state()
                LOG.info("GPU hot-swap complete: %s -> Slot %d (scale=%.2f) in %.1f ms", key, slot, eff_scale, elapsed_ms)
                return {
                    "status": "swapped",
                    "name": key,
                    "slot": slot,
                    "scale": eff_scale,
                    "replaced": prev_name,
                    "elapsed_ms": elapsed_ms,
                    "reference": ref_info,
                    "backend": backend_res,
                }
            except Exception as exc:
                with self._lock:
                    self._last_swap_error = {
                        "ts": time.time(),
                        "cartridge": key,
                        "slot": slot,
                        "error": str(exc),
                    }
                raise
            finally:
                with self._lock:
                    self._swap_in_progress = False
        finally:
            self._swap_lock.release()

    def clear_gpu_slots(
        self,
        slots: list[int] | None = None,
        *,
        clear_all: bool = False,
    ) -> dict[str, Any]:
        """Eject one or more non-memory GPU slots (`slot >= 1`) and leave them empty.

        Slot 0 (Memory) is ALWAYS preserved. When `clear_all=True`, every currently occupied
        skill/style slot (`1..max_slots-1`) is cleared in a single atomic backend transaction.
        Hybrid reference DBs attached exclusively to cleared slots are also unmounted.
        """
        if self.backend is None:
            raise RuntimeError("No inference backend attached to CartridgeManager.")
        caps = self.backend.capabilities()
        if not getattr(caps, "supports_hot_swap", False):
            raise NotImplementedError(f"Backend {caps.name!r} does not support live GPU slot ejection.")
        max_slots = int(caps.extra.get("max_slots", 4))

        with self._lock:
            if clear_all:
                occupied = {
                    int(sp.slot)
                    for sp in self.manifest.slots.values()
                    if int(sp.slot) >= 1 and sp.name != "memory"
                }
                occupied.update(s for s in self._slot_to_cartridge.keys() if int(s) >= 1)
                target_slots = sorted(occupied)
            else:
                target_slots = sorted({int(s) for s in (slots or [])})

        for s in target_slots:
            if s < 1:
                raise ValueError("Slot 0 is reserved for the Stage E.2 memory adapter and cannot be cleared.")
            if s >= max_slots:
                raise ValueError(f"Slot {s} out of range for backend {caps.name!r} (max_slots={max_slots})")

        if not target_slots:
            return {
                "status": "noop",
                "cleared_slots": [],
                "cleared_names": [],
                "unmounted_refs": [],
                "elapsed_ms": 0.0,
            }

        t0 = time.perf_counter()
        if not self._swap_lock.acquire(blocking=False):
            raise RuntimeError("Another GPU cartridge operation is already in progress; wait a few seconds and retry.")
        try:
            with self._lock:
                self._swap_in_progress = True
            try:
                backend_res = self.backend.clear_slots(target_slots)

                cleared_names: list[str] = []
                unmounted_refs: list[str] = []
                with self._lock:
                    target_set = set(target_slots)
                    for s in target_slots:
                        prev_name = self._slot_to_cartridge.pop(s, None)
                        self._slot_scales.pop(s, None)
                        for k_old in [k for k, sp in self.manifest.slots.items() if sp.slot == s and k != "memory"]:
                            self.manifest.slots.pop(k_old, None)
                            if k_old not in cleared_names:
                                cleared_names.append(k_old)
                        if prev_name and prev_name not in cleared_names:
                            cleared_names.append(prev_name)

                    if self._pinned_skill and self._pinned_skill != "off" and self._pinned_skill in cleared_names:
                        LOG.info("Clearing pinned_skill=%r because its slot was ejected", self._pinned_skill)
                        self._pinned_skill = None

                    # Unmount hybrid reference DBs that belonged to ejected slots (unless still mounted in another slot)
                    still_loaded = set(self._slot_to_cartridge.values())
                    for cname in cleared_names:
                        if cname in still_loaded:
                            continue
                        crec = self._catalog.get(cname)
                        if crec and crec.kind == "hybrid" and cname in self._mounted_refs:
                            self.unmount_reference(cname)
                            unmounted_refs.append(cname)

                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self._last_swap_error = None
                    self._last_swap = {
                        "ts": time.time(),
                        "cartridge": None,
                        "action": "clear_all" if clear_all else "eject",
                        "cleared_slots": target_slots,
                        "cleared_names": cleared_names,
                        "elapsed_ms": elapsed_ms,
                        "backend": backend_res,
                    }
                self.save_state()
                LOG.info(
                    "GPU slot clear complete: slots=%s (%s) in %.1f ms",
                    target_slots,
                    ", ".join(cleared_names) or "empty",
                    elapsed_ms,
                )
                return {
                    "status": "cleared",
                    "cleared_slots": target_slots,
                    "cleared_names": cleared_names,
                    "unmounted_refs": unmounted_refs,
                    "elapsed_ms": elapsed_ms,
                    "backend": backend_res,
                }
            except Exception as exc:
                with self._lock:
                    self._last_swap_error = {
                        "ts": time.time(),
                        "cartridge": "CLEAR_SLOTS",
                        "slot": target_slots[0] if len(target_slots) == 1 else "ALL",
                        "error": str(exc),
                    }
                raise
            finally:
                with self._lock:
                    self._swap_in_progress = False
        finally:
            self._swap_lock.release()

    # ------------------------------------------------------------------
    # Live Config Controls (Scale Sliders, Pinning)
    # ------------------------------------------------------------------
    def set_slot_scale(self, slot_or_name: int | str, scale: float) -> dict[str, Any]:
        """Update the live Post-Coda `scale` (0.0..1.15) for a mounted slot with 0ms downtime."""
        clamped = max(0.0, min(1.15, float(scale)))
        with self._lock:
            target_spec: SkillSlotSpec | None = None
            if isinstance(slot_or_name, int):
                for sp in self.manifest.slots.values():
                    if sp.slot == slot_or_name:
                        target_spec = sp
                        break
            else:
                target_spec = self.manifest.slots.get(str(slot_or_name).strip().lower())
            if target_spec is None:
                raise KeyError(f"No mounted slot matching {slot_or_name!r}")
            updated = SkillSlotSpec(
                name=target_spec.name,
                slot=target_spec.slot,
                scale=clamped,
                sentinel_token=target_spec.sentinel_token,
                description=target_spec.description,
            )
            self.manifest.slots[target_spec.name] = updated
            self._slot_scales[target_spec.slot] = clamped
            res = {"status": "ok", "name": updated.name, "slot": updated.slot, "scale": clamped}
        self.save_state()
        return res

    def set_pinned_skill(self, pinned: str | None) -> str | None:
        with self._lock:
            if pinned is None or str(pinned).strip().lower() in ("", "auto", "none"):
                self._pinned_skill = None
            elif str(pinned).strip().lower() == "off":
                self._pinned_skill = "off"
            else:
                k = str(pinned).strip().lower()
                if self.manifest.skill_by_name(k) is None:
                    raise KeyError(f"Skill {k!r} is not currently loaded in any GPU slot")
                self._pinned_skill = k
            out = self._pinned_skill
        self.save_state()
        return out

    @property
    def pinned_skill(self) -> str | None:
        with self._lock:
            return self._pinned_skill

    def snapshot(self, *, enable_skills: bool = False, redact_paths: bool = False) -> dict[str, Any]:
        """Full live JSON state for `/fok/cartridges` and `/fok/dashboard/snapshot`."""
        with self._lock:
            caps = self.backend.capabilities() if self.backend is not None else None
            mounted_slots = {}
            for sp in sorted(self.manifest.slots.values(), key=lambda x: x.slot):
                mounted_slots[sp.name] = sp.slot
            shelf = []
            for rec in sorted(self._catalog.values(), key=lambda r: (r.kind, r.name)):
                d = rec.to_dict()
                if redact_paths and d.get("path"):
                    d["path"] = Path(d["path"]).name
                d["ref_mounted"] = rec.name in self._mounted_refs
                d["ref_cards"] = self._mounted_refs[rec.name].card_count if rec.name in self._mounted_refs else 0
                d["gpu_slot"] = mounted_slots.get(rec.name)
                if d["gpu_slot"] is not None:
                    sp = self.manifest.slots.get(rec.name)
                    d["active_scale"] = sp.scale if sp else rec.recommended_scale
                else:
                    d["active_scale"] = rec.recommended_scale
                shelf.append(d)

            active_slots = []
            for sp in sorted(self.manifest.slots.values(), key=lambda x: x.slot):
                active_slots.append(
                    {
                        "slot": sp.slot,
                        "name": sp.name,
                        "scale": sp.scale,
                        "sentinel_token": sp.sentinel_token,
                        "description": sp.description,
                        "ref_mounted": sp.name in self._mounted_refs,
                    }
                )

            bank_audit_out = self._bank_audit
            if redact_paths and isinstance(self._bank_audit, dict):
                bank_audit_out = dict(self._bank_audit)
                if bank_audit_out.get("bank_path"):
                    bank_audit_out["bank_path"] = Path(str(bank_audit_out["bank_path"])).name

            return {
                "cartridge_dir": ("" if redact_paths else (str(self.cartridge_dir) if self.cartridge_dir else None)),
                "enable_skills": bool(enable_skills),
                "pinned_skill": self._pinned_skill,
                "supports_hot_swap": bool(getattr(caps, "supports_hot_swap", False)) if caps else False,
                "supports_l5_patch": bool(caps.extra.get("supports_l5_patch", False)) if caps else False,
                "max_slots": int(caps.extra.get("max_slots", 4)) if caps else 4,
                "mounted_sensory": self.sensory.mounted_heads,
                "swap_in_progress": self._swap_in_progress,
                "last_swap": self._last_swap,
                "last_swap_error": self._last_swap_error,
                "bank_audit": bank_audit_out,
                "active_slots": active_slots,
                "mounted_references": [
                    {
                        "name": h.name,
                        "scope": h.scope,
                        "kind": h.kind,
                        "cards": h.card_count,
                        "has_ref_gate": h.ref_gate is not None,
                    }
                    for h in self._mounted_refs.values()
                ],
                "shelf": shelf,
            }

    def close(self) -> None:
        with self._lock:
            for h in list(self._mounted_refs.values()):
                try:
                    h.store.close()
                except Exception:
                    pass
            self._mounted_refs.clear()
