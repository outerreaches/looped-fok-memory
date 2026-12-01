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
from looped_fok.cartridges import (
    CartridgeManager,
    build_fokpkg_v2,
    verify_fokpkg_v2,
)
from looped_fok.manifest import BankManifest
from looped_fok.proxy import FOKProxyState, make_handler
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
    def __init__(self) -> None:
        self.swaps: list[dict] = []
        self.last_replay_payload: dict | None = None
        self.last_replay_slot: int | None = None
        self.last_replay_scale: float | None = None
        self.last_passthrough_payload: dict | None = None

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
        return ProbeStreamResult(
            signal=FOKSignal(did_read=False, did_write=False, latency_ms=1.0),
            prebuffered_sse=[],
            stream=self._sse("BASE_OK"),
        )

    def open_adapter_replay(self, base_payload: dict, *, slot: int, scale: float = 1.0, fok_prefill: str | None = None) -> ListByteStream:
        self.last_replay_payload = base_payload
        self.last_replay_slot = slot
        self.last_replay_scale = scale
        return self._sse(f"REPLAY_SLOT_{slot}_SC_{scale:.2f}")

    def run_completion(self, payload: dict) -> dict:
        return {"choices": [{"message": {"content": "[]"}}]}

    def hot_swap_slot(self, slot: int, *, name: str, wg, wu, wd, probe_w=None, probe_b=None, scale: float = 1.0) -> dict:
        assert wg.shape == (1024, 2304)
        assert wu.shape == (1024, 2304)
        assert wd.shape == (2304, 1024)
        self.swaps.append({"slot": slot, "name": name, "scale": scale, "has_probe": probe_w is not None})
        return {"mode": "mock_swap", "slot": slot, "name": name}


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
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

                # 2. Hot-mount Reference-Only cartridge (<2ms) -> injects [FOK_MEMORY] on matching query!
                code, res = _http_json(f"{base_url}/fok/cartridges/mount", "POST", {"name": "cartridge-forge"})
                self.assertEqual(code, 200)
                self.assertEqual(res["result"]["cards"], 1)
                code, _ = _http_json(
                    f"{base_url}/v1/chat/completions", "POST",
                    {"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Explain fok_ctrl slot packing bit offsets"}]},
                )
                self.assertEqual(code, 200)
                self.assertIsNotNone(backend.last_passthrough_payload)
                sys_text = backend.last_passthrough_payload["messages"][0]["content"]
                self.assertIn("magic 0x7", sys_text)
                self.assertIn("cartridge-forge", sys_text)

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
                self.assertIn("70.71 ohm", backend.last_replay_payload["messages"][0]["content"])

                # 5. Unmount reference-only cartridge cleanly
                code, unm = _http_json(f"{base_url}/fok/cartridges/unmount", "POST", {"name": "cartridge-forge"})
                self.assertEqual(code, 200)
                self.assertEqual(unm["result"]["status"], "unmounted")
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
