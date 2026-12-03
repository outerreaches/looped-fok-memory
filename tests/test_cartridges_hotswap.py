"""Unit & HTTP integration tests for `.fokpkg` v2 Hot-Swappable Cartridges."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

import gguf
import numpy as np

from looped_fok.backends.base import (
    BackendCapabilities,
    FOKBackend,
    FOKSignal,
    ListByteStream,
    ProbeStreamResult,
)
from looped_fok.backends.loom import LoomBackend
from looped_fok.cartridges import (
    CartridgeManager,
    build_fokpkg_v2,
    verify_fokpkg_v2,
)
from looped_fok.manifest import BankManifest
from looped_fok.proxy import (
    FOKProxyState,
    extract_effective_user_text,
    make_handler,
    normalize_loom_payload,
)
from looped_fok.sqlite_store import SQLiteMemoryStore
from looped_fok.store import MemoryItem, ScopePolicyFilter


def _make_ref_db(path: Path, scope: str, cards: list[tuple[str, str, list[str]]]) -> Path:
    st = SQLiteMemoryStore(path, policy=ScopePolicyFilter(), default_top_k=5)
    with st.batch():
        for i, (k, v, tags) in enumerate(cards, 1):
            st.add(
                MemoryItem(
                    item_id=f"c_{i:02d}",
                    category="fact_constraint",
                    key=k,
                    value=v,
                    tags=tags,
                    metadata={"tenant_id": "default", "scope": scope},
                )
            )
    st.checkpoint()
    st.close()
    return path


def _make_adapter_gguf(path: Path, h: int = 16, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    wg = rng.normal(scale=0.01, size=(h, 2304)).astype(np.float32)
    wu = rng.normal(scale=0.01, size=(h, 2304)).astype(np.float32)
    wd = rng.normal(scale=0.01, size=(2304, h)).astype(np.float32)
    w = gguf.GGUFWriter(str(path), "inkling2_fok_coda_adapter")
    w.add_string("fok_adapter.kind", "test_adapter")
    w.add_uint32("fok_adapter.d_model", 2304)
    w.add_uint32("fok_adapter.hidden", h)
    w.add_tensor("fok.ad_wg", wg)
    w.add_tensor("fok.ad_wu", wu)
    w.add_tensor("fok.ad_wd", wd)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _make_probe_npz(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    np.savez(path, w=rng.normal(scale=0.01, size=(4608,)).astype(np.float32), b=np.array([-0.5], dtype=np.float32))
    return path


class _MockHotSwapBackend(FOKBackend):
    def __init__(self, *, force_did_read: bool = False, bank_weights: np.ndarray | None = None) -> None:
        self.swaps: list[dict] = []
        self.force_did_read = force_did_read
        self._bank_weights = bank_weights
        self.force_skill = None
        self.last_probe_payload: dict | None = None
        self.last_replay_payload: dict | None = None
        self.last_replay_slot: int | None = None
        self.last_replay_scale: float | None = None
        self.last_replay_prefill: str | None = None
        self.last_passthrough_payload: dict | None = None

    def read_bank_slot_weights(self) -> dict | None:
        if self._bank_weights is None:
            return None
        return {"bank_path": "/mock/bank.gguf", "ad_wg": self._bank_weights}

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="mock_hotswap",
            supports_native_skill_activation=False,
            supports_sentinel_protocol=True,
            supports_hot_swap=True,
            extra={"max_slots": 4},
        )

    def health(self, timeout: float = 5.0) -> dict:
        return {"ok": True, "backend": "mock_hotswap", "latency_ms": 0.2}

    def _sse(self, text: str) -> ListByteStream:
        chunk = json.dumps({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}],
        })
        return ListByteStream([f"data: {chunk}\n\n".encode(), b"data: [DONE]\n\n"])

    def open_passthrough(self, payload: dict, *, ephemeral: bool = False) -> ListByteStream:
        self.last_passthrough_payload = payload
        return self._sse("PASSTHROUGH_OK")

    def probe_turn(self, base_payload: dict, *, has_memories: bool, enable_skill_gate: bool, manifest: BankManifest) -> ProbeStreamResult:
        self.last_probe_payload = base_payload
        return ProbeStreamResult(
            signal=FOKSignal(
                did_read=self.force_did_read,
                did_write=False,
                routed_category="project_state" if self.force_did_read else None,
                skill=self.force_skill if enable_skill_gate else None,
                latency_ms=1.0,
            ),
            prebuffered_sse=[],
            stream=self._sse("BASE_OK"),
        )

    def open_adapter_replay(self, base_payload: dict, *, slot: int, scale: float = 1.0, fok_prefill: str | None = None) -> ListByteStream:
        self.last_replay_payload = base_payload
        self.last_replay_slot = slot
        self.last_replay_scale = scale
        self.last_replay_prefill = fok_prefill
        return self._sse(f"REPLAY_SLOT_{slot}_SC_{scale:.2f}")

    def run_completion(self, payload: dict) -> dict:
        return {"choices": [{"message": {"content": "[]"}}]}

    def hot_swap_slot(self, slot: int, *, name: str, wg, wu, wd, probe_w=None, probe_b=None, scale: float = 1.0) -> dict:
        assert wg.shape == (1024, 2304)
        assert wu.shape == (1024, 2304)
        assert wd.shape == (2304, 1024)
        self.swaps.append({"slot": slot, "name": name, "scale": scale, "has_probe": probe_w is not None})
        return {"mode": "mock_swap", "slot": slot, "name": name}

    def clear_slots(self, slots: list[int]) -> dict:
        if not hasattr(self, "clears"):
            self.clears = []
        self.clears.append(list(slots))
        return {"mode": "mock_clear", "cleared_slots": list(slots)}


def _http_json(
    url: str,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req_headers = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


class TestHotSwapCartridges(unittest.TestCase):
    def test_fokpkg_v2_build_verify_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            db = _make_ref_db(tmp_path / "m.db", "ref:test", [("k1", "Wilkinson divider 70.71 ohm", ["rf"])])
            gg = _make_adapter_gguf(tmp_path / "a.gguf", h=16, seed=1)
            pr = _make_probe_npz(tmp_path / "p.npz", seed=1)
            pkg = tmp_path / "rf.fokpkg"

            man = build_fokpkg_v2(
                pkg, name="rf-test", scope="ref:test", kind="hybrid",
                description="Test RF hybrid", recommended_scale=0.8,
                memories_db=db, adapter_gguf=gg, router_probe_npz=pr,
            )
            self.assertEqual(man["schema_version"], "2.0")
            ok, msg, verified = verify_fokpkg_v2(pkg)
            self.assertTrue(ok)
            self.assertEqual(msg, "ok")
            self.assertIsNotNone(verified)

            # Tamper with adapter.gguf -> must fail closed!
            tampered = tmp_path / "tampered.fokpkg"
            with zipfile.ZipFile(pkg, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
                for item in zin.infolist():
                    raw = b"CORRUPTED" if item.filename == "adapter.gguf" else zin.read(item.filename)
                    zout.writestr(item, raw)
            ok2, msg2, _ = verify_fokpkg_v2(tampered)
            self.assertFalse(ok2)
            self.assertIn("sha256 mismatch", msg2)

    def test_hot_swap_proxy_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shelf = tmp_path / "shelf"
            shelf.mkdir()
            ref_db = _make_ref_db(
                tmp_path / "forge.db", "ref:fok_forge",
                [("fok_ctrl_encoding", "magic 0x7 bits 31:28 slot 17:16 aq 12:0", ["fok_ctrl", "slot", "packing"])],
            )
            build_fokpkg_v2(
                shelf / "cartridge-forge.fokpkg", name="cartridge-forge", scope="ref:fok_forge",
                kind="reference_only", recommended_scale=0.0, memories_db=ref_db,
            )
            rf_db = _make_ref_db(
                tmp_path / "rf.db", "ref:rf",
                [("rf_wilkinson", "Wilkinson 70.71 ohm quarter-wave 100 ohm isolation resistor", ["wilkinson", "rf", "divider"])],
            )
            rf_gg = _make_adapter_gguf(tmp_path / "rf.gguf", h=16, seed=42)
            rf_pr = _make_probe_npz(tmp_path / "rf.npz", seed=42)
            build_fokpkg_v2(
                shelf / "rf-microwave.fokpkg", name="rf-microwave", scope="ref:rf",
                kind="hybrid", recommended_scale=0.8, memories_db=rf_db, adapter_gguf=rf_gg, router_probe_npz=rf_pr,
            )

            backend = _MockHotSwapBackend()
            state = FOKProxyState(
                "http://127.0.0.1:1",
                "mock-model",
                "inkling-fok-memory",
                tmp_path / "mem.db",
                enable_skills=False,
                backend=backend,
                manifest=BankManifest.default(),
                enable_dashboard=True,
                cartridge_dir=shelf,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                # 1. Shelf discovered both .fokpkg bundles
                code, snap = _http_json(f"{base_url}/fok/cartridges")
                self.assertEqual(code, 200)
                names = {c["name"] for c in snap["shelf"]}
                self.assertEqual(names, {"cartridge-forge", "rf-microwave"})
                self.assertTrue(snap["supports_hot_swap"])

                # 2. Hot-mount Reference-Only cartridge (<2ms) -> injects [FOK_MEMORY] via KV-safe fok_prefill!
                code, res = _http_json(f"{base_url}/fok/cartridges/mount", "POST", {"name": "cartridge-forge"})
                self.assertEqual(code, 200)
                self.assertEqual(res["result"]["cards"], 1)
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Explain fok_ctrl slot packing bit offsets"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(backend.last_replay_scale, 0.0)
                self.assertIsNotNone(backend.last_replay_prefill)
                self.assertIn("magic 0x7", backend.last_replay_prefill)
                self.assertIn("cartridge-forge", backend.last_replay_prefill)
                # Ensure messages[0] was NOT mutated (KV prefix cache preserved!)
                self.assertEqual(len(backend.last_replay_payload["messages"]), 1)
                self.assertEqual(backend.last_replay_payload["messages"][0]["role"], "user")

                # 3. Live GPU hot-swap Hybrid cartridge into Slot 1 -> auto-mounts its ref DB + updates manifest!
                code, sw = _http_json(
                    f"{base_url}/fok/cartridges/mount", "POST",
                    {"name": "rf-microwave", "slot": 1, "scale": 0.8},
                )
                self.assertEqual(code, 200)
                self.assertEqual(sw["result"]["status"], "swapped")
                self.assertEqual(len(backend.swaps), 1)
                self.assertEqual(backend.swaps[0]["name"], "rf-microwave")
                self.assertEqual(state.manifest.skill_by_name("rf-microwave").slot, 1)

                # 4. Pin rf-microwave + adjust scale via PATCH /fok/cartridges/config -> triggers Hybrid replay!
                code, cfg = _http_json(
                    f"{base_url}/fok/cartridges/config", "PATCH",
                    {"enable_skills": True, "pinned_skill": "rf-microwave", "slot_scales": {"1": 0.75}},
                )
                self.assertEqual(code, 200)
                self.assertEqual(cfg["pinned_skill"], "rf-microwave")
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Design a 2.4 GHz Wilkinson divider"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(backend.last_replay_slot, 1)
                self.assertAlmostEqual(backend.last_replay_scale, 0.75, places=6)
                self.assertIsNotNone(backend.last_replay_prefill)
                self.assertIn("70.71 ohm", backend.last_replay_prefill)

                # 5. Unmount reference-only cartridge cleanly
                code, unm = _http_json(f"{base_url}/fok/cartridges/unmount", "POST", {"name": "cartridge-forge"})
                self.assertEqual(code, 200)
                self.assertEqual(unm["result"]["status"], "unmounted")
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()

    def test_read_fok_composes_with_pinned_skill(self) -> None:
        """Pinned/header skill MUST compose with Read-FOK memories instead of being overridden by Slot 0."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shelf = tmp_path / "shelf"
            shelf.mkdir()
            hw_gg = _make_adapter_gguf(tmp_path / "hw.gguf", h=16, seed=7)
            build_fokpkg_v2(
                shelf / "humanwrite-v2.fokpkg", name="humanwrite-v2", scope="style:hw",
                kind="style", recommended_scale=1.0, adapter_gguf=hw_gg,
            )
            backend = _MockHotSwapBackend(force_did_read=True)
            state = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=True, backend=backend, manifest=BankManifest.default(), cartridge_dir=shelf,
            )
            state.store.add(MemoryItem(
                "m_01", "project_state", "moonshine_overview",
                "Moonshine streams Kimi K3 SafeTensors on AMD Strix Halo.", ["moonshine", "project"],
                {"tenant_id": "default", "scope": "default"},
            ))
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                _http_json(f"{base_url}/fok/cartridges/mount", "POST", {"name": "humanwrite-v2", "slot": 1, "scale": 0.95})
                _http_json(f"{base_url}/fok/cartridges/config", "PATCH", {"pinned_skill": "humanwrite-v2"})
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Write a Twitter thread about Moonshine"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(backend.last_replay_slot, 1)
                self.assertAlmostEqual(backend.last_replay_scale, 0.95, places=6)
                self.assertIsNotNone(backend.last_replay_prefill)
                self.assertIn("Moonshine streams Kimi K3", backend.last_replay_prefill)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()

    def test_trailing_harness_wrapper_reordering_and_effective_user_text(self) -> None:
        """Trailing <system-reminder> / runtime context user turns must not hide the human request from Pass-0 or FTS."""
        msgs = [
            {"role": "system", "content": "You are an autonomous coding agent."},
            {"role": "user", "content": "Create a self-contained Three.js voxel lighthouse HTML page."},
            {"role": "user", "content": "<system-reminder>\n# AGENTS.md workspace instructions\n</system-reminder>"},
            {"role": "user", "content": "Current runtime context: file policy = workspace-write; approval = ask."},
        ]
        self.assertEqual(
            extract_effective_user_text(msgs),
            "Create a self-contained Three.js voxel lighthouse HTML page.",
        )
        norm_p, is_aux = normalize_loom_payload({"model": "m", "messages": msgs}, "m")
        self.assertFalse(is_aux)
        self.assertEqual([m["role"] for m in norm_p["messages"]], ["system", "system", "system", "user"])
        self.assertEqual(
            norm_p["messages"][-1]["content"],
            "Create a self-contained Three.js voxel lighthouse HTML page.",
        )

        # Verify proxy passes reordered tail to probe_turn while preserving untouched base_payload on (0,0) passthrough!
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            backend = _MockHotSwapBackend(force_did_read=False)
            state = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=True, backend=backend, manifest=BankManifest.default(),
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": msgs},
                )
                self.assertEqual(code, 200)
                # Both <system-reminder> and Current runtime context were promoted to system AHEAD of the real user turn!
                p_msgs = backend.last_probe_payload["messages"]
                self.assertEqual(len(p_msgs), 4)
                self.assertEqual([m["role"] for m in p_msgs], ["system", "system", "system", "user"])
                self.assertIn("lighthouse", p_msgs[-1]["content"])
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()

    def test_startup_bank_audit_reconciles_drifted_slot(self) -> None:
        """If disk bank Slot 2 holds humanwrite-v2 while manifest defaults to threejs, startup audit reconciles it."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shelf = tmp_path / "shelf"
            shelf.mkdir()
            g_rust = _make_adapter_gguf(tmp_path / "rust.gguf", h=16, seed=11)
            g_hw = _make_adapter_gguf(tmp_path / "hw.gguf", h=16, seed=22)
            build_fokpkg_v2(shelf / "rust.fokpkg", name="rust", scope="s:r", kind="skill", recommended_scale=1.0, adapter_gguf=g_rust)
            build_fokpkg_v2(shelf / "humanwrite-v2.fokpkg", name="humanwrite-v2", scope="s:hw", kind="style", recommended_scale=1.0, adapter_gguf=g_hw)

            # Build simulated 4-slot bank where Slot 1=rust, Slot 2=humanwrite-v2 (drifted from default 'threejs'!)
            r1 = {t.name: np.array(t.data, dtype=np.float32) for t in gguf.GGUFReader(str(g_rust)).tensors}["fok.ad_wg"]
            r2 = {t.name: np.array(t.data, dtype=np.float32) for t in gguf.GGUFReader(str(g_hw)).tensors}["fok.ad_wg"]
            bank_wg = np.zeros((4, 16, 2304), dtype=np.float32)
            bank_wg[1] = r1
            bank_wg[2] = r2

            backend = _MockHotSwapBackend(bank_weights=bank_wg)
            mgr = CartridgeManager(manifest=BankManifest.default(), cartridge_dir=shelf, backend=backend)
            snap = mgr.snapshot(enable_skills=True)
            slot2 = next(s for s in snap["active_slots"] if s["slot"] == 2)
            self.assertEqual(slot2["name"], "humanwrite-v2")
            self.assertEqual(len(snap["bank_audit"]["reconciled"]), 1)
            mgr.close()

    def test_loom_hot_swap_transactional_rollback_and_409_recovery(self) -> None:
        """Verify LoomBackend rolls back bank file on register failure and recovers from 409 via abort-unregister."""
        from http.server import BaseHTTPRequestHandler

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            pkg_dir = tmp_path / "pkg"
            pkg_dir.mkdir()
            (pkg_dir / "model.json").write_text("{}", encoding="utf-8")
            bank_path = pkg_dir / "fok_coda_adapter.gguf"
            rng = np.random.default_rng(5)
            orig_wg = rng.normal(scale=0.01, size=(4, 16, 2304)).astype(np.float32)
            orig_wu = rng.normal(scale=0.01, size=(4, 16, 2304)).astype(np.float32)
            orig_wd = rng.normal(scale=0.01, size=(4, 2304, 16)).astype(np.float32)
            w = gguf.GGUFWriter(str(bank_path), "inkling2_fok_coda_adapter")
            w.add_tensor("fok.ad_wg", orig_wg); w.add_tensor("fok.ad_wu", orig_wu); w.add_tensor("fok.ad_wd", orig_wd)
            w.add_tensor("fok.skill_probe_w", np.zeros((3, 4608), dtype=np.float32))
            w.add_tensor("fok.skill_probe_b", np.full((3,), -5.0, dtype=np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            orig_bytes = bank_path.read_bytes()

            dep_path = tmp_path / "deploy.json"
            dep_path.write_text(json.dumps({"name": "m1", "model": {"path": str(pkg_dir / "model.json")}}))

            sim_state = {"registered": True, "fail_mode": "always_500", "reg_calls": 0, "abort_calls": 0}

            class _FakeLoom(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    data = [{"id": "m1", "loom": {"registration": "ready"}}] if sim_state["registered"] else []
                    raw = json.dumps({"data": data}).encode()
                    self.send_response(200); self.end_headers(); self.wfile.write(raw)

                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(n).decode()) if n else {}
                    if self.path == "/v1/models/unregister":
                        if body.get("mode") == "abort":
                            sim_state["abort_calls"] += 1
                        sim_state["registered"] = False
                        self.send_response(202); self.end_headers(); self.wfile.write(b"{}")
                    elif self.path == "/v1/models/register":
                        sim_state["reg_calls"] += 1
                        if sim_state["fail_mode"] == "always_500" and sim_state["reg_calls"] == 1:
                            self.send_response(500); self.end_headers(); self.wfile.write(b'{"error":"boom"}')
                        elif sim_state["fail_mode"] == "409_once" and sim_state["reg_calls"] == 1:
                            sim_state["registered"] = True
                            self.send_response(409); self.end_headers(); self.wfile.write(b'{"error":"already registered"}')
                        else:
                            sim_state["registered"] = True
                            self.send_response(202); self.end_headers(); self.wfile.write(b"{}")

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLoom)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                lb = LoomBackend(base_url=f"http://127.0.0.1:{port}", model="m1", deploy_json=dep_path)
                new_wg = np.ones((16, 2304), dtype=np.float32) * 0.42
                new_wu = np.ones((16, 2304), dtype=np.float32) * 0.42
                new_wd = np.ones((2304, 16), dtype=np.float32) * 0.42

                # Case A: register 500 -> bank MUST be rolled back identically to pre-swap!
                with self.assertRaises(RuntimeError):
                    lb.hot_swap_slot(2, name="bad", wg=new_wg, wu=new_wu, wd=new_wd)
                self.assertEqual(bank_path.read_bytes(), orig_bytes)

                # Case B: register 409 once -> recovers cleanly via retry & commits new weights!
                sim_state["fail_mode"] = "409_once"
                sim_state["reg_calls"] = 0
                sim_state["registered"] = True
                res = lb.hot_swap_slot(2, name="good", wg=new_wg, wu=new_wu, wd=new_wd)
                self.assertEqual(res["slot"], 2)
                self.assertEqual(sim_state["reg_calls"], 2)
                t_after = {t.name: np.array(t.data, dtype=np.float32) for t in gguf.GGUFReader(str(bank_path)).tensors}
                self.assertTrue(np.allclose(t_after["fok.ad_wg"][2], new_wg))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_agent_agnostic_router_trainer_envelopes_and_calibration(self) -> None:
        """Verify 4-regime envelopes are agent-agnostic, flag prefix bias, and calibrate cross-slot margins."""
        import importlib.util

        trainer_path = Path(__file__).resolve().parent.parent / "server" / "train_skill_router.py"
        spec = importlib.util.spec_from_file_location("train_skill_router", trainer_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        variants = mod.render_variants("Write a Three.js lighthouse scene")
        self.assertEqual(len(variants), 5)  # E0(2) + E1(1) + E2(2)
        joined = "\n".join(variants).lower()
        # Must NOT contain client-specific harness branding.
        for forbidden in ("deepseek harness", "dsh", "claude code", "cursor"):
            self.assertNotIn(forbidden, joined)
        # Every variant must end with the user prompt right before <|message_model|>.
        for v in variants:
            self.assertIn("Write a Three.js lighthouse scene<|end_message|><|message_model|>", v)

        mt = mod.render_multiturn_variants("Draft a tweet thread", "Here is a draft.", "Make it punchier.")
        self.assertEqual(len(mt), 3)

        # Prefix-bias check catches single-template prompts like "Spark: ..."
        ok_bad, msg_bad = mod.check_prompt_diversity(["Spark: one", "Spark: two", "Spark: three", "Spark: four", "Other"])
        self.assertFalse(ok_bad)
        self.assertIn("spark:", msg_bad)
        ok_good, _ = mod.check_prompt_diversity([
            "Write a short thread on local AI",
            "Can you rewrite this paragraph to sound human?",
            "Hey, draft a launch post for our open-core project",
            "Polish these release notes without corporate buzzwords",
        ])
        self.assertTrue(ok_good)

        # Cross-slot affine calibration aligns max hard negative -> -1.5 and median positive -> +4.0
        rng = np.random.default_rng(7)
        w_raw = rng.normal(size=(4608,)).astype(np.float32)
        b_raw = 1.193  # e.g. hot rust probe bias
        oof = np.array([-3.0, -1.2, -0.4, 0.5, 4.0, 6.0, 8.0, 10.0], dtype=np.float64)
        yb = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        w_cal, b_cal, meta = mod.calibrate_probe_margin(
            w_raw, b_raw, oof, yb, target_neg_margin=-1.5, target_pos_median=4.0
        )
        self.assertGreater(meta["gamma"], 0.0)
        self.assertAlmostEqual(meta["cal_neg_max"], -1.5, places=3)
        self.assertAlmostEqual(meta["cal_pos_med"], 4.0, places=3)
        self.assertEqual(meta["cal_fp"], 0)
        self.assertEqual(meta["cal_tp"], 4)
        self.assertTrue(np.allclose(w_cal, w_raw * meta["gamma"], rtol=1e-4, atol=1e-5))
        self.assertAlmostEqual(b_cal, meta["gamma"] * b_raw + meta["delta"], places=4)

    def test_reference_lexical_gate_rejects_stopwords_and_substrings(self) -> None:
        """Stopwords and accidental substrings must not trigger reference cartridge injection."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shelf = tmp_path / "shelf"
            shelf.mkdir()
            db_p = _make_ref_db(
                tmp_path / "forge.db",
                "ref:cartridge-forge",
                [
                    (
                        "fokpkg_v2_bundle_format",
                        "Pack adapter.gguf and memories.db into a SHA-256 verified fokpkg archive for hot swapping.",
                        ["fokpkg", "bundle", "sha256"],
                    ),
                    (
                        "fok_loom_deploy_and_trap",
                        "Deploy JSON uses preset: chat and draft_depth: 3 with trap cleanup EXIT.",
                        ["loom", "deploy", "systemd", "trap"],
                    ),
                ],
            )
            build_fokpkg_v2(
                shelf / "cartridge-forge.fokpkg",
                name="cartridge-forge",
                scope="ref:cartridge-forge",
                kind="reference_only",
                recommended_scale=0.0,
                memories_db=db_p,
            )
            mgr = CartridgeManager(manifest=BankManifest.default(), cartridge_dir=shelf)
            try:
                mgr.mount_reference("cartridge-forge")
                # Casual prompt containing only stopwords ("how", "can", "you", "for", "this") & substring ("car" in "cartridge")
                blk_casual, meta_casual = mgr.retrieve_reference_context("How can you fix my car for this weekend?")
                self.assertEqual(blk_casual, "")
                self.assertEqual(meta_casual, [])

                # Real production regression: conversational "draft" + "chat" MUST NOT trigger fok_loom_deploy_and_trap!
                blk_draft, meta_draft = mgr.retrieve_reference_context("Let's delete the old draft, and give me the new one in chat")
                self.assertEqual(blk_draft, "")
                self.assertEqual(meta_draft, [])

                # Real domain query triggers cleanly via calibrated ref_gate (with positive gate_score!)
                blk_hit, meta_hit = mgr.retrieve_reference_context("How do I build a fokpkg bundle?")
                self.assertIn("fokpkg_v2_bundle_format", blk_hit)
                self.assertEqual(len(meta_hit), 1)
                self.assertGreater(meta_hit[0]["gate_score"], 0.0)

                # Verify ref_gate.npz was auto-packed and SHA-256 verified inside the .fokpkg bundle
                rec = mgr.get_record("cartridge-forge")
                self.assertIsNotNone(rec)
                self.assertTrue(rec.has_ref_gate)
            finally:
                mgr.close()

    def test_cartridge_state_persistence_and_stale_pin_reset_on_swap(self) -> None:
        """Runtime config persists across restarts via cartridge_state.json; swapping out a pinned slot clears the pin."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shelf = tmp_path / "shelf"
            shelf.mkdir()
            db_ref = _make_ref_db(
                tmp_path / "ref.db",
                "ref:forge",
                [("fokpkg_rule", "Always run high/16384 gate.", ["fokpkg"])],
            )
            build_fokpkg_v2(
                shelf / "forge.fokpkg", name="forge", scope="ref:forge", kind="reference_only",
                recommended_scale=0.0, memories_db=db_ref,
            )
            g_rf = _make_adapter_gguf(tmp_path / "rf.gguf", h=16, seed=99)
            build_fokpkg_v2(
                shelf / "rf-microwave.fokpkg", name="rf-microwave", scope="domain:rf", kind="skill",
                recommended_scale=0.8, adapter_gguf=g_rf,
            )

            # Session 1: configure enable_skills, pin rust, tweak scale, mount ref, then close
            backend1 = _MockHotSwapBackend()
            state1 = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=False, backend=backend1, manifest=BankManifest.default(), cartridge_dir=shelf,
            )
            state1.enable_skills = True
            state1.cartridges.save_state(enable_skills=True)
            state1.cartridges.set_pinned_skill("rust")
            state1.cartridges.set_slot_scale(1, 0.75)
            state1.cartridges.mount_reference("forge")
            state1.close()

            # Session 2: boot with enable_skills=False -> must restore enable_skills=True, pin, scale, and ref!
            backend2 = _MockHotSwapBackend()
            state2 = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=False, backend=backend2, manifest=BankManifest.default(), cartridge_dir=shelf,
            )
            try:
                self.assertTrue(state2.enable_skills)
                self.assertEqual(state2.cartridges.pinned_skill, "rust")
                self.assertAlmostEqual(state2.manifest.skill_by_name("rust").scale, 0.75)
                snap2 = state2.cartridges.snapshot(enable_skills=state2.enable_skills)
                self.assertEqual([r["name"] for r in snap2["mounted_references"]], ["forge"])

                # Swapping rf-microwave into Slot 1 (evicting pinned rust) MUST clear pinned_skill to None!
                state2.cartridges.swap_gpu_slot("rf-microwave", 1, scale=0.8)
                self.assertIsNone(state2.cartridges.pinned_skill)
            finally:
                state2.close()

    def test_path_redaction_and_doctor_cartridge_health(self) -> None:
        """api_key/redact hides host paths in cartridge snapshots; `doctor` flags swap errors."""
        import io
        from contextlib import redirect_stdout
        from looped_fok.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shelf = tmp_path / "shelf"
            shelf.mkdir()
            db_ref = _make_ref_db(tmp_path / "ref.db", "ref:x", [("k", "v", ["t"])])
            build_fokpkg_v2(
                shelf / "refx.fokpkg", name="refx", scope="ref:x", kind="reference_only",
                recommended_scale=0.0, memories_db=db_ref,
            )
            backend = _MockHotSwapBackend()
            state = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=True, backend=backend, manifest=BankManifest.default(),
                cartridge_dir=shelf, api_key="secret-k",
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                code, cart = _http_json(
                    f"{base_url}/fok/cartridges",
                    headers={"Authorization": "Bearer secret-k"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(cart["cartridge_dir"], "")
                self.assertEqual(cart["shelf"][0]["path"], "refx.fokpkg")

                # Doctor passes when healthy
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["doctor", "--url", base_url, "--api-key", "secret-k"])
                self.assertEqual(rc, 0)
                doc_ok = json.loads(buf.getvalue())
                self.assertTrue(doc_ok["ok"])
                c_chk = next(c for c in doc_ok["checks"] if c["check"] == "cartridges")
                self.assertTrue(c_chk["ok"])

                # Doctor fails loudly when last_swap_error is present
                state.cartridges._last_swap_error = {"error": "409 wedged"}
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = cli_main(["doctor", "--url", base_url, "--api-key", "secret-k"])
                self.assertEqual(rc2, 1)
                doc_bad = json.loads(buf2.getvalue())
                self.assertFalse(doc_bad["ok"])
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()

    def test_dashboard_ops_lock_gates_cartridge_mutations(self) -> None:
        """Dashboard HTML gates Cartridge Bay mutations behind OPS UNLOCKED."""
        from looped_fok.dashboard import render_dashboard_html
        from looped_fok.proxy import derive_workspace_scope

        html = render_dashboard_html(require_auth=False)
        self.assertIn("function requireOpsUnlocked()", html)
        self.assertGreaterEqual(html.count("if (!requireOpsUnlocked()) return;"), 4)
        self.assertEqual(
            derive_workspace_scope([{"role": "system", "content": 'modify files under the session workspace: "/home/alex/Obsidian/beelink-knowledge/Projects/Looped FOK Memory".'}]),
            "repo:looped-fok-memory",
        )
        self.assertEqual(
            derive_workspace_scope([{"role": "system", "content": "Your working directory is /home/alex/Workspace/moonshine."}]),
            "repo:moonshine",
        )

    def test_tool_loop_skill_carryover_and_pinned_skill(self) -> None:
        """Active skill on Turn 1 (or pinned/header skill) MUST carry into subsequent last_role=tool turns."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            manifest = BankManifest.default()
            backend = _MockHotSwapBackend(force_did_read=False)
            backend.force_skill = manifest.skill_by_name("rust")
            state = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=True, backend=backend, manifest=manifest,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                hdrs = {"X-FOK-Scope": "repo:demo"}
                # Turn 1 (user): Pass-0 triggers rust (Slot 1)
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Check out this repo and refactor cache.rs"}]},
                    headers=hdrs,
                )
                self.assertEqual(code, 200)
                self.assertEqual(backend.last_replay_slot, 1)

                # Turn 2 (tool result for SAME user prompt): MUST carry Slot 1 automatically!
                backend.last_replay_slot = None
                backend.last_passthrough_payload = None
                tool_msgs = [
                    {"role": "user", "content": "Check out this repo and refactor cache.rs"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                    {"role": "tool", "name": "read_file", "tool_call_id": "tc1", "content": "pub fn foo() {}"},
                ]
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": tool_msgs},
                    headers=hdrs,
                )
                self.assertEqual(code, 200)
                self.assertEqual(backend.last_replay_slot, 1)
                self.assertIsNone(backend.last_passthrough_payload)

                # Turn 3 (NEW user turn with no skill): MUST clear sticky skill!
                backend.force_skill = None
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Check disk usage"}]},
                    headers=hdrs,
                )
                self.assertEqual(code, 200)
                backend.last_replay_slot = None
                tool_msgs2 = [
                    {"role": "user", "content": "Check disk usage"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "tc2", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}]},
                    {"role": "tool", "name": "run_command", "tool_call_id": "tc2", "content": "10G free"},
                ]
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": tool_msgs2},
                    headers=hdrs,
                )
                self.assertEqual(code, 200)
                self.assertIsNone(backend.last_replay_slot)
                self.assertIsNotNone(backend.last_passthrough_payload)

                # Turn 4 (pinned skill on tool turn): MUST apply pinned skill even without Turn 1 Pass-0!
                state.cartridges.set_pinned_skill("threejs")
                backend.last_replay_slot = None
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": tool_msgs2},
                    headers=hdrs,
                )
                self.assertEqual(code, 200)
                self.assertEqual(backend.last_replay_slot, 2)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()

    def test_eject_single_slot_and_clear_all_slots_preserves_memory(self) -> None:
        """POST /fok/cartridges/clear ejects 1 slot or all non-memory slots while preserving Slot 0."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            cdir = tmp_path / "cartridges"
            cdir.mkdir()
            sp_db = _make_ref_db(
                tmp_path / "spice.db", "ref:spice",
                [("ngspice_buck", "Buck converter transient startup simulation", ["spice", "buck"])],
            )
            sp_gg = _make_adapter_gguf(tmp_path / "spice.gguf", h=1024, seed=7)
            sp_pr = _make_probe_npz(tmp_path / "spice.npz", seed=7)
            build_fokpkg_v2(
                cdir / "spice.fokpkg",
                name="spice",
                scope="ref:spice",
                kind="hybrid",
                recommended_scale=0.8,
                memories_db=sp_db,
                adapter_gguf=sp_gg,
                router_probe_npz=sp_pr,
            )
            manifest = BankManifest.default()
            backend = _MockHotSwapBackend(force_did_read=False)
            state = FOKProxyState(
                "http://127.0.0.1:1", "mock", "inkling-fok-memory", tmp_path / "mem.db",
                enable_skills=True, backend=backend, manifest=manifest, cartridge_dir=cdir,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base_url = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                # Mount hybrid cartridge into Slot 2 (also mounts its reference DB)
                code, d = _http_json(f"{base_url}/fok/cartridges/mount", "POST", {"name": "spice", "slot": 2, "scale": 0.8})
                self.assertEqual(code, 200)
                self.assertIn("spice", state.manifest.slots)
                self.assertIn("spice", state.cartridges._mounted_refs)

                # Slot 0 (Memory) MUST be rejected with 400
                code, _ = _http_json(f"{base_url}/fok/cartridges/clear", "POST", {"slot": 0})
                self.assertEqual(code, 400)
                self.assertIn("memory", state.manifest.slots)

                # Eject Slot 2 cleanly -> removes spice from manifest + unmounts its hybrid ref DB
                code, d = _http_json(f"{base_url}/fok/cartridges/clear", "POST", {"slot": 2})
                self.assertEqual(code, 200)
                self.assertEqual(d["result"]["status"], "cleared")
                self.assertEqual(d["result"]["cleared_slots"], [2])
                self.assertNotIn("spice", state.manifest.slots)
                self.assertNotIn("spice", state.cartridges._mounted_refs)
                self.assertEqual(backend.clears[-1], [2])

                # Clear all remaining non-memory slots (Slots 1 and 3) -> only Slot 0 Memory remains
                code, d = _http_json(f"{base_url}/fok/cartridges/clear", "POST", {"all": True})
                self.assertEqual(code, 200)
                self.assertEqual(d["result"]["status"], "cleared")
                self.assertEqual(sorted(d["result"]["cleared_slots"]), [1, 3])
                self.assertEqual(list(state.manifest.slots.keys()), ["memory"])
                self.assertEqual(state.manifest.slots["memory"].slot, 0)
                self.assertEqual(backend.clears[-1], [1, 3])

                # Calling clear all again when already empty is a clean noop
                code, d = _http_json(f"{base_url}/fok/cartridges/clear", "POST", {"all": True})
                self.assertEqual(code, 200)
                self.assertEqual(d["result"]["status"], "noop")
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
