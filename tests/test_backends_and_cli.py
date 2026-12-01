#!/usr/bin/env python3
"""
Contract & Hardening Tests for `BankManifest`, `FOKBackend` (Loom + Native-Skill MLX-style),
Hardened Proxy APIs (multimodal, CRUD, history, stats, auth, chunked bodies), Store JSONL
portability, CLI (`looped-fok`), and Cross-Backend Parity Runner.
"""

from __future__ import annotations

import http.client
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from looped_fok import (
    BackendCapabilities,
    BankManifest,
    FOKBackend,
    FOKSignal,
    GeneralMemoryStore,
    MemoryItem,
    SQLiteMemoryStore,
    ScopePolicyFilter,
    SkillSlotSpec,
)
from looped_fok.backends import ListByteStream, ProbeStreamResult, create_backend
from looped_fok.cli import main as cli_main
from looped_fok.manifest import SidecarArtifact, sha256_file
from looped_fok.parity import run_parity_suite
from looped_fok.proxy import FOKProxyState, make_handler, normalize_loom_payload

try:
    from tests.test_proxy_integration import MockLoomUpstream
except ImportError:
    from test_proxy_integration import MockLoomUpstream


def _sse_lines(deltas: list[dict[str, Any]]) -> list[bytes]:
    out: list[bytes] = []
    for d in deltas:
        chunk = {
            "id": "native-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "native-mlx",
            "choices": [{"index": 0, "delta": d, "finish_reason": None}],
        }
        out.append(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
    out.append(b"data: [DONE]\n\n")
    return out


class MockNativeSkillBackend(FOKBackend):
    """Simulates Phase 2 `MLXBackend`: Pass-0 activates Skill Slot 1..3 in-pass (0 replay!)."""

    def __init__(self) -> None:
        self.probe_calls: list[dict[str, Any]] = []
        self.replay_calls: list[dict[str, Any]] = []
        self.passthrough_calls: list[dict[str, Any]] = []

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="mlx-mock",
            supports_native_skill_activation=True,
            supports_sentinel_protocol=False,
            supports_multimodal=True,
            supports_prefix_cache=True,
        )

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        return {"ok": True, "backend": "mlx-mock", "latency_ms": 0.1}

    def open_passthrough(self, payload: dict[str, Any], *, ephemeral: bool = False) -> ListByteStream:
        self.passthrough_calls.append(payload)
        return ListByteStream(_sse_lines([{"content": "passthrough ok"}]))

    def probe_turn(
        self,
        base_payload: dict[str, Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> ProbeStreamResult:
        self.probe_calls.append({"payload": base_payload, "has_memories": has_memories, "enable_skill_gate": enable_skill_gate})
        skill = manifest.skill_by_name("rust") if enable_skill_gate else None
        lines = _sse_lines([{"content": "pub fn zero_replay() -> i32 { 42 }"}])
        sig = FOKSignal(
            did_read=False,
            did_write=False,
            routed_category=None,
            skill=skill,
            skill_applied_in_pass=(skill is not None),
            raw_token=None,
            latency_ms=1.2,
        )
        return ProbeStreamResult(signal=sig, prebuffered_sse=lines[:1], stream=ListByteStream(lines[1:]))

    def open_adapter_replay(
        self,
        base_payload: dict[str, Any],
        *,
        slot: int,
        scale: float = 1.0,
        fok_prefill: str | None = None,
    ) -> ListByteStream:
        self.replay_calls.append({"payload": base_payload, "slot": slot, "scale": scale, "fok_prefill": fok_prefill})
        return ListByteStream(_sse_lines([{"content": f"replayed slot={slot} scale={scale}"}]))

    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "[]"}}]}


class TestManifestAndBackends(unittest.TestCase):
    def test_manifest_json_and_sha256_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            art = td_p / "sidecar.gguf"
            art.write_bytes(b"GGUF-test-payload")
            good_hash = sha256_file(art)

            m = BankManifest(
                name="custom-2slot",
                slots={
                    "memory": SkillSlotSpec("memory", slot=0, scale=1.0),
                    "hip": SkillSlotSpec("hip", slot=1, scale=0.9, sentinel_token="<|unused_200025|>"),
                },
                artifacts=[SidecarArtifact(path="sidecar.gguf", sha256=good_hash, role="hip_slot")],
            )
            mp = td_p / "bank.json"
            mp.write_text(json.dumps(m.to_dict()), encoding="utf-8")

            loaded = BankManifest.from_file(mp)
            self.assertEqual(loaded.skill_names(), ["hip"])
            self.assertEqual(loaded.skill_tokens()["<|unused_200025|>"].scale, 0.9)
            verified = loaded.verify_artifacts(base_dir=td_p)
            self.assertEqual(len(verified), 1)
            self.assertEqual(verified[0]["status"], "ok")

            # Corrupt file -> MUST fail closed!
            art.write_bytes(b"TAMPERED")
            with self.assertRaises(ValueError):
                loaded.verify_artifacts(base_dir=td_p)

            # Missing file -> MUST fail closed!
            art.unlink()
            with self.assertRaises(FileNotFoundError):
                loaded.verify_artifacts(base_dir=td_p)

    def test_backend_factory_stubs_and_native_skill_zero_replay(self) -> None:
        # On non-Apple hosts raises RuntimeError (missing mlx); on macOS raises FileNotFoundError/ValueError on bogus path
        with self.assertRaises(Exception):
            create_backend("mlx", model_path="/nonexistent/looped-fok-test-model")
        with self.assertRaises(NotImplementedError):
            create_backend("llamacpp")
        with self.assertRaises(ValueError):
            create_backend("bogus")

        with tempfile.TemporaryDirectory() as td:
            backend = MockNativeSkillBackend()
            state = FOKProxyState(
                "http://127.0.0.1:1",
                "native-mlx",
                "inkling-fok-memory",
                Path(td) / "mem.db",
                enable_skills=True,
                backend=backend,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Native in-pass skill hit: MUST stream with 0 replay calls!
                req = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps({"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Write Rust"}], "stream": False}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    obj = json.loads(resp.read().decode())
                self.assertIn("zero_replay", obj["choices"][0]["message"]["content"])
                self.assertEqual(len(backend.probe_calls), 1)
                self.assertEqual(len(backend.replay_calls), 0)

                # 2. Explicit X-Fok-Skill: z3 header still forces Slot 3 replay cleanly
                req2 = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps({"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Solve"}], "stream": False}).encode(),
                    headers={"Content-Type": "application/json", "X-Fok-Skill": "z3"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=10) as resp2:
                    obj2 = json.loads(resp2.read().decode())
                self.assertIn("replayed slot=3", obj2["choices"][0]["message"]["content"])
                self.assertEqual(len(backend.replay_calls), 1)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()


class TestHardenedProxyAndCLI(unittest.TestCase):
    def test_multimodal_image_parts_preserved(self) -> None:
        mm_content = [
            {"type": "text", "text": "What is in this diagram?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        ]
        norm, is_aux = normalize_loom_payload(
            {"messages": [{"role": "user", "content": mm_content}]},
            "inkling-stage-e",
        )
        self.assertFalse(is_aux)
        self.assertIsInstance(norm["messages"][0]["content"], list)
        self.assertEqual(norm["messages"][0]["content"][1]["type"], "image_url")

        # Pure-text lists still flatten to string for Loom text compatibility
        text_list = [{"type": "text", "text": "Hello"}, {"type": "text", "text": "World"}]
        norm_txt, _ = normalize_loom_payload({"messages": [{"role": "user", "content": text_list}]}, "inkling-stage-e")
        self.assertEqual(norm_txt["messages"][0]["content"], "Hello\nWorld")

    def test_crud_history_auth_stats_chunked_and_store_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "mem.db"
            mock = MockLoomUpstream()
            state = FOKProxyState(
                mock.url, "inkling-stage-e", "inkling-fok-memory", db_path,
                api_key="secret-token", cors_origin="*",
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            url = f"http://127.0.0.1:{port}"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Missing Bearer token -> 401; /health stays open without leaking store_path
                with self.assertRaises(urllib.error.HTTPError) as e401:
                    urllib.request.urlopen(f"{url}/fok/memories", timeout=5)
                self.assertEqual(e401.exception.code, 401)

                with urllib.request.urlopen(f"{url}/health", timeout=5) as rh:
                    h = json.loads(rh.read().decode())
                self.assertEqual(h["status"], "ok")
                self.assertNotIn("store_path", h)

                auth = {"Authorization": "Bearer secret-token", "Content-Type": "application/json", "X-FOK-Scope": "proj:a"}

                # 2. POST /fok/memories -> 201 Created
                req_post = urllib.request.Request(
                    f"{url}/fok/memories",
                    data=json.dumps({"category": "project_state", "key": "db", "value": "DuckDB 1.2", "tags": ["duckdb"]}).encode(),
                    headers=auth,
                    method="POST",
                )
                with urllib.request.urlopen(req_post, timeout=5) as rp:
                    self.assertEqual(rp.status, 201)
                    created = json.loads(rp.read().decode())["created"]
                mid = created["id"]

                # 3. Cross-scope PATCH -> 403 Forbidden
                req_bad_patch = urllib.request.Request(
                    f"{url}/fok/memories/{mid}",
                    data=json.dumps({"value": "Hacked"}).encode(),
                    headers={**auth, "X-FOK-Scope": "proj:b"},
                    method="PATCH",
                )
                with self.assertRaises(urllib.error.HTTPError) as e403:
                    urllib.request.urlopen(req_bad_patch, timeout=5)
                self.assertEqual(e403.exception.code, 403)

                # 4. Same-scope PATCH -> 200 (version 2) + history shows v1 superseded -> v2 active
                req_patch = urllib.request.Request(
                    f"{url}/fok/memories/{mid}",
                    data=json.dumps({"value": "ClickHouse Local"}).encode(),
                    headers=auth,
                    method="PATCH",
                )
                with urllib.request.urlopen(req_patch, timeout=5) as rpu:
                    upd = json.loads(rpu.read().decode())["updated"]
                self.assertEqual(upd["version"], 2)

                req_hist = urllib.request.Request(f"{url}/fok/memories/{upd['id']}/history", headers={"Authorization": "Bearer secret-token"})
                with urllib.request.urlopen(req_hist, timeout=5) as rhi:
                    hist = json.loads(rhi.read().decode())["history"]
                self.assertEqual([(x["version"], x["status"]) for x in hist], [(1, "superseded"), (2, "active")])

                # 5. Chunked Transfer-Encoding POST /v1/chat/completions
                mock.enqueue({"deltas": [{"content": "Chunked ok!"}]})
                payload_bytes = json.dumps({
                    "model": "inkling-fok-memory",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                }).encode("utf-8")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.putrequest("POST", "/v1/chat/completions")
                conn.putheader("Authorization", "Bearer secret-token")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Transfer-Encoding", "chunked")
                conn.endheaders()
                half = len(payload_bytes) // 2
                for part in (payload_bytes[:half], payload_bytes[half:]):
                    conn.send(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                conn.send(b"0\r\n\r\n")
                c_resp = conn.getresponse()
                c_body = json.loads(c_resp.read().decode())
                conn.close()
                self.assertEqual(c_resp.status, 200)
                self.assertEqual(c_body["choices"][0]["message"]["content"], "Chunked ok!")

                # 6. GET /fok/stats reports telemetry
                req_st = urllib.request.Request(f"{url}/fok/stats", headers={"Authorization": "Bearer secret-token"})
                with urllib.request.urlopen(req_st, timeout=5) as rst:
                    st = json.loads(rst.read().decode())
                self.assertEqual(st["engine"]["name"], "loom")
                self.assertEqual(st["telemetry"]["quadrants"]["(0,0)"], 1)

                # 7. CLI export / import / search / history round-trip on SQLite store
                jsonl_path = Path(td) / "export.jsonl"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc1 = cli_main(["mem", "--store", str(db_path), "export", str(jsonl_path)])
                self.assertEqual(rc1, 0)
                self.assertEqual(json.loads(buf.getvalue())["exported"], 1)

                db2_path = Path(td) / "imported.db"
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = cli_main(["mem", "--store", str(db2_path), "import", str(jsonl_path)])
                self.assertEqual(rc2, 0)
                self.assertEqual(json.loads(buf2.getvalue())["imported"], 1)

                buf3 = io.StringIO()
                with redirect_stdout(buf3):
                    rc3 = cli_main(["mem", "--store", str(db2_path), "search", "ClickHouse"])
                self.assertEqual(rc3, 0)
                self.assertEqual(json.loads(buf3.getvalue())["count"], 1)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()
                mock.close()

    def test_parity_suite_end_to_end_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = MockLoomUpstream()

            # Add GET /readyz to MockLoomUpstream dynamically for deep health check
            orig_handler_cls = mock.server.RequestHandlerClass
            def _do_get(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "15")
                self.end_headers()
                self.wfile.write(b'{"ready": true}')
            orig_handler_cls.do_GET = _do_get

            state = FOKProxyState(
                mock.url, "inkling-stage-e", "inkling-fok-memory",
                Path(td) / "parity.db", enable_skills=True,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # Script all 7 parity checks:
                # 2. (0,0) silent
                mock.enqueue({"deltas": [{"content": "FIN closes gracefully; RST aborts immediately."}]})
                # 3. (0,1) write + inline memory_op
                mock.enqueue({"deltas": [{"reasoning_content": "<|unused_200016|>"}]})
                mock.enqueue({"deltas": [
                    {"reasoning_content": '<memory_op>[{"op":"add","category":"project_state","key":"orbital_kestrel","value":"Rust 1.84 + DuckDB 1.2 on port 9417, never Docker","tags":["orbital-kestrel","rust","duckdb","9417"]}]</memory_op>'},
                    {"content": "Saved orbital-kestrel."},
                ]})
                # 4. (1,0) recall
                mock.enqueue({"deltas": [{"reasoning_content": "<|unused_200012|>"}]})
                mock.enqueue({"deltas": [{"content": "orbital-kestrel uses Rust 1.84, DuckDB 1.2, and port 9417."}]})
                # 5. isolation in disjoint scope (0,0)
                mock.enqueue({"deltas": [{"content": "I do not have any record of orbital-kestrel."}]})
                # 6. (1,1) update + recall
                mock.enqueue({"deltas": [{"reasoning_content": "<|unused_200019|>"}]})
                mock.enqueue({"deltas": [
                    {"reasoning_content": '<memory_op>[{"op":"update","target_id":"m_01","category":"project_state","key":"orbital_kestrel","value":"Rust 1.84 + DuckDB 1.2 on port 9522","tags":["orbital-kestrel","9522"]}]</memory_op>'},
                    {"content": "Updated port to 9522."},
                ]})
                mock.enqueue({"deltas": [{"reasoning_content": "<|unused_200012|>"}]})
                mock.enqueue({"deltas": [{"content": "orbital-kestrel now uses port 9522."}]})
                # 7. Stage H skill routing (Rust -> 200025 + replay) + iron-corrosion hard neg (0,0)
                mock.enqueue({"deltas": [{"content": "<|unused_200025|>"}]})
                mock.enqueue({"deltas": [{"content": "pub fn clamp_u8(x: i32) -> u8 { x.clamp(0, 255) as u8 }"}]})
                mock.enqueue({"deltas": [{"content": "Iron oxidizes into hydrated iron(III) oxide."}]})

                rep = run_parity_suite(url, check_skills=True)
                self.assertTrue(rep["passed"], json.dumps(rep, indent=2))
                self.assertEqual(rep["passed_count"], 7)
                # Temporary parity scopes must be completely cleaned up!
                self.assertEqual(state.store.count_active(), 0)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()
                mock.close()

    def test_optional_dashboard_disabled_by_default_and_snapshot_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = MockLoomUpstream()
            orig_handler_cls = mock.server.RequestHandlerClass
            def _do_get(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "15")
                self.end_headers()
                self.wfile.write(b'{"ready": true}')
            orig_handler_cls.do_GET = _do_get

            # 1. Default production mode (enable_dashboard=False) -> /dashboard returns 404
            state_off = FOKProxyState(mock.url, "inkling-stage-e", "inkling-fok-memory", Path(td) / "off.db")
            srv_off = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state_off))
            url_off = f"http://127.0.0.1:{srv_off.server_address[1]}"
            th_off = threading.Thread(target=srv_off.serve_forever, daemon=True)
            th_off.start()
            try:
                with self.assertRaises(urllib.error.HTTPError) as e404:
                    urllib.request.urlopen(f"{url_off}/dashboard", timeout=5)
                self.assertEqual(e404.exception.code, 404)
            finally:
                srv_off.shutdown()
                state_off.close()
                srv_off.server_close()

            # 2. Opt-in dashboard enabled + query redaction + Bearer auth
            state_on = FOKProxyState(
                mock.url, "inkling-stage-e", "inkling-fok-memory", Path(td) / "on.db",
                enable_skills=True, enable_dashboard=True, dashboard_redact_queries=True, api_key="dash-key",
            )
            state_on.store.add(MemoryItem("m_01", "project_state", "stack", "Rust 1.84", ["rust"], {"tenant_id": "default", "scope": "repo:x"}))
            srv_on = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state_on))
            url_on = f"http://127.0.0.1:{srv_on.server_address[1]}"
            th_on = threading.Thread(target=srv_on.serve_forever, daemon=True)
            th_on.start()
            try:
                # HTML shell loads without auth (so browser can prompt for key)
                with urllib.request.urlopen(f"{url_on}/dashboard", timeout=5) as r_html:
                    html = r_html.read().decode("utf-8")
                    self.assertEqual(r_html.status, 200)
                    self.assertIn("LOOPED FOK", html)
                    self.assertIn("flowCanvas", html)
                    self.assertIn("REQUIRE_AUTH = true", html)

                # Snapshot requires Bearer auth
                with self.assertRaises(urllib.error.HTTPError) as e401:
                    urllib.request.urlopen(f"{url_on}/fok/dashboard/snapshot", timeout=5)
                self.assertEqual(e401.exception.code, 401)

                # Trigger one (1,0) read turn to verify recent_turns + surfaced_ids + redaction
                mock.enqueue({"deltas": [{"reasoning_content": "<|unused_200012|>"}]})
                mock.enqueue({"deltas": [{"content": "Rust 1.84."}]})
                req_c = urllib.request.Request(
                    f"{url_on}/v1/chat/completions",
                    data=json.dumps({"model": "inkling-fok-memory", "messages": [{"role": "user", "content": "Secret user query"}], "stream": False}).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer dash-key", "X-FOK-Scope": "repo:x"},
                    method="POST",
                )
                with urllib.request.urlopen(req_c, timeout=5) as rc:
                    self.assertEqual(rc.status, 200)

                req_snap = urllib.request.Request(f"{url_on}/fok/dashboard/snapshot", headers={"Authorization": "Bearer dash-key"})
                with urllib.request.urlopen(req_snap, timeout=5) as rs:
                    snap = json.loads(rs.read().decode("utf-8"))
                self.assertEqual(snap["status"], "ok")
                self.assertEqual(snap["memory_summary"]["total_active"], 1)
                self.assertEqual(len(snap["manifest"]["slots"]), 4)
                turns = snap["telemetry"]["recent_turns"]
                self.assertEqual(len(turns), 1)
                self.assertEqual(turns[0]["quadrant"], "(1,0)")
                self.assertEqual(turns[0]["surfaced_ids"], ["m_01"])
                self.assertEqual(turns[0]["query_preview"], "[redacted]")
            finally:
                srv_on.shutdown()
                state_on.close()
                srv_on.server_close()
                mock.close()

    def test_agentic_write_only_skips_slot0_and_uses_non_greedy_extractor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = MockLoomUpstream()
            state = FOKProxyState(mock.url, "inkling-stage-e", "inkling-fok-memory", Path(td) / "ag.db")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                mock.enqueue({"deltas": [{"reasoning_content": "<|unused_200016|>"}]})
                mock.enqueue({"deltas": [{"content": "Inspecting cartridge docs."}]})
                mock.enqueue({"content": "[]"})
                req = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps({
                        "model": "inkling-fok-memory",
                        "messages": [{"role": "user", "content": "I'll update the notes later. Check cartridges."}],
                        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                        "stream": False,
                    }).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Scope": "repo:dsh-web"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    obj = json.loads(resp.read().decode())
                self.assertEqual(obj["choices"][0]["message"]["content"], "Inspecting cartridge docs.")
                state.drain_pending_writes()
                self.assertEqual(len(mock.requests), 3)
                # Replay kept persistent-memory fok_prefill at scale=0.0 (zero Slot-0 logit shift!)
                from looped_fok.backends.loom import pack_adapter_ctrl
                self.assertEqual(mock.requests[1]["fok_ctrl"], pack_adapter_ctrl(0.0, slot=0))
                self.assertIn("Persistent memory active", mock.requests[1]["fok_prefill"])
                # Background extractor used non-greedy sampling + reasoning_effort=none + 1280 max_tokens
                ext_req = mock.requests[2]
                self.assertGreater(ext_req["temperature"], 0.0)
                self.assertEqual(ext_req["reasoning_effort"], "none")
                self.assertEqual(ext_req["max_tokens"], 1280)
                self.assertNotIn("fok_prefill", ext_req)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()
                mock.close()

    def test_loom_checkpoint_rewind_409_retry_400_fallback_and_ephemeral(self) -> None:
        from http.server import BaseHTTPRequestHandler
        from looped_fok.backends.loom import LoomBackend, session_id_for_messages

        events: list[tuple[str, str, dict[str, str]]] = []
        state_box = {"replay_409_once": True, "mismatch_400_once": False}

        class CheckpointMockHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt, *args):
                pass
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                events.append(("POST", self.path, hdrs))
                if self.path.startswith("/v1/checkpoints/"):
                    body = json.dumps({"checkpoint": self.path.rsplit("/", 1)[-1], "position": 1000, "pinned": True}).encode()
                    self.send_response(201)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/chat/completions":
                    req = json.loads(raw.decode("utf-8"))
                    if hdrs.get("x-loom-checkpoint") and state_box["replay_409_once"]:
                        state_box["replay_409_once"] = False
                        err = b'{"error":"session already has an active or queued request"}'
                        self.send_response(409)
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    if hdrs.get("x-loom-checkpoint") and state_box["mismatch_400_once"]:
                        state_box["mismatch_400_once"] = False
                        err = b'{"error":"checkpoint history mismatch"}'
                        self.send_response(400)
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    if "fok_ctrl" in req and len(req["messages"]) >= 3:
                        # Trigger Write-FOK (0,1) on turn 2/3 probe
                        deltas = [{"reasoning_content": "<|unused_200016|>"}] if len(req["messages"]) in (3, 5) else [{"content": "clean-00-tok0"}, {"content": "-tok1"}]
                    else:
                        deltas = [{"content": "ok"}]
                    sse = b"".join(_sse_lines(deltas))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_DELETE(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length > 0:
                    self.rfile.read(length)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                events.append(("DELETE", self.path, hdrs))
                body = b'{"pinned":false}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), CheckpointMockHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        backend = LoomBackend(f"http://127.0.0.1:{srv.server_address[1]}", "inkling-stage-e")
        manifest = BankManifest.default()
        try:
            # Turn 1: establishes session
            m1 = [{"role": "user", "content": "Hello project"}]
            sid = session_id_for_messages(m1)
            self.assertTrue(sid and sid.startswith("fok-"))
            with backend.open_passthrough({"messages": m1}) as s1:
                list(s1)

            # Ephemeral aux call must NOT carry X-Loom-Session
            with backend.open_passthrough({"messages": [{"role": "user", "content": "Make a title"}]}, ephemeral=True) as sa:
                list(sa)
            self.assertNotIn("x-loom-session", events[-1][2])

            # Turn 2: probe pins checkpoint, hits W=1, replay hits 409 once -> retries -> rewinds via X-Loom-Checkpoint -> deletes ckpt on close!
            m2 = m1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Remember port 9090"}]
            self.assertEqual(session_id_for_messages(m2), sid)
            p2 = backend.probe_turn({"messages": m2}, has_memories=False, enable_skill_gate=False, manifest=manifest)
            self.assertTrue(p2.signal.did_write)
            p2.close()
            with backend.open_passthrough({"messages": m2}) as r2:
                list(r2)
            pin_posts = [p for m, p, _ in events if m == "POST" and p.startswith("/v1/checkpoints/")]
            self.assertEqual(len(pin_posts), 1)
            ckpt_name = pin_posts[0].rsplit("/", 1)[-1]
            # Verify replay sent X-Loom-Checkpoint twice (409 then 200) and then deleted it
            ckpt_replays = [h for m, p, h in events if m == "POST" and p == "/v1/chat/completions" and h.get("x-loom-checkpoint") == ckpt_name]
            self.assertEqual(len(ckpt_replays), 2)
            dels = [p for m, p, _ in events if m == "DELETE" and p == f"/v1/checkpoints/{ckpt_name}"]
            self.assertEqual(len(dels), 1)

            # Turn 3: HTTP 400 history-mismatch fallback retries cleanly without X-Loom-Checkpoint!
            state_box["mismatch_400_once"] = True
            m3 = m2 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Edited history write"}]
            p3 = backend.probe_turn({"messages": m3}, has_memories=False, enable_skill_gate=False, manifest=manifest)
            self.assertTrue(p3.signal.did_write)
            p3.close()
            with backend.open_adapter_replay({"messages": m3}, slot=0, scale=1.0) as r3:
                list(r3)
            self.assertFalse(state_box["mismatch_400_once"])
            self.assertEqual(events[-1][0], "POST")
            self.assertNotIn("x-loom-checkpoint", events[-1][2])
            self.assertEqual(events[-1][2].get("x-loom-session"), sid)

            # Turn 4: clean (0,0) continuation releases its pinned checkpoint on stream resume!
            m4 = m3 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Normal question"}]
            p4 = backend.probe_turn({"messages": m4}, has_memories=False, enable_skill_gate=False, manifest=manifest)
            self.assertFalse(p4.signal.did_read)
            self.assertFalse(p4.signal.did_write)
            rem = list(p4.stream)
            self.assertTrue(rem)
            self.assertEqual(len([m for m, p, _ in events if m == "DELETE" and p.startswith("/v1/checkpoints/")]), 3)
        finally:
            backend.close()
            srv.shutdown()
            srv.server_close()

    def test_auto_learn_post_exploration_streaming_guard_and_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = MockLoomUpstream()
            state = FOKProxyState(
                mock.url, "inkling-stage-e", "inkling-fok-memory", Path(td) / "al.db",
                auto_learn=True, auto_learn_min_tools=2, auto_learn_min_chars=120,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # Seed an existing memory to confirm auto_explore NEVER deletes existing memories
                req_seed = urllib.request.Request(
                    f"{url}/fok/memories",
                    data=json.dumps({"category": "user_preference", "key": "editor_pref", "value": "Prefer Neovim."}).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Scope": "repo:demo"},
                    method="POST",
                )
                with urllib.request.urlopen(req_seed, timeout=5) as rseed:
                    seed_id = json.loads(rseed.read().decode())["created"]["id"]

                # 1. Intermediate tool turn (emits tool_calls) -> must NOT trigger auto-learn
                mock.enqueue({"deltas": [{"tool_calls": [{"index": 0, "id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}}]}]})
                msgs_mid = [
                    {"role": "user", "content": "Explore this repo"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]},
                    {"role": "tool", "name": "list_dir", "tool_call_id": "c1", "content": "Cargo.toml\nsrc/"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                    {"role": "tool", "name": "read_file", "tool_call_id": "c2", "content": "[package] name='demo'"},
                ]
                req1 = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps({"model": "inkling-fok-memory", "messages": msgs_mid, "stream": True}).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Scope": "repo:demo"},
                    method="POST",
                )
                with urllib.request.urlopen(req1, timeout=5) as r1:
                    r1.read()
                state.drain_pending_writes()
                self.assertEqual(len(mock.requests), 1)

                # 2. Final exploration summary (streaming, >=2 tools, >=120 chars, no tool_calls) -> triggers auto_explore!
                # Even if extractor tries to emit a `delete`, allow_delete=False must block it while committing `add`!
                long_summary = (
                    "I explored the `demo` repository. It uses a Rust/Axum API server in `crates/demo-api` listening on port 4040 "
                    "with a SQLite store at `~/.local/share/demo/state.db`. Run `cargo test --workspace` to execute the test suite."
                )
                mock.enqueue({"deltas": [{"content": long_summary[:80]}, {"content": long_summary[80:]}]})
                mock.enqueue({"content": json.dumps([
                    {"op": "add", "target_id": None, "category": "project_state", "key": "demo_api_stack", "value": "Rust/Axum API server in `crates/demo-api` on port 4040 with SQLite at `~/.local/share/demo/state.db`.", "tags": ["demo", "rust", "axum", "sqlite"]},
                    {"op": "delete", "target_id": seed_id, "category": "user_preference", "key": "editor_pref", "value": "", "tags": []},
                ])})
                req2 = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps({"model": "inkling-fok-memory", "messages": msgs_mid, "stream": True}).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Scope": "repo:demo"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=5) as r2:
                    raw_sse = r2.read().decode("utf-8")
                self.assertIn("Rust/Axum API server", raw_sse)
                self.assertIn("port 4040", raw_sse)
                state.drain_pending_writes()
                self.assertEqual(len(mock.requests), 3)
                # Confirm auto_learn memory saved AND seeded memory NOT deleted!
                with urllib.request.urlopen(urllib.request.Request(f"{url}/fok/memories?scope=repo:demo"), timeout=5) as rm:
                    mems = json.loads(rm.read().decode())["memories"]
                keys = {m["key"] for m in mems}
                self.assertIn("demo_api_stack", keys)
                self.assertIn("editor_pref", keys)
                with urllib.request.urlopen(f"{url}/fok/stats", timeout=5) as rs:
                    writes = json.loads(rs.read().decode())["telemetry"]["recent_writes"]
                self.assertEqual(writes[-1]["source"], "auto_explore")

                # 3. Disabling auto_learn (--no-auto-learn) prevents background extraction
                state.auto_learn = False
                mock.enqueue({"deltas": [{"content": long_summary}]})
                req3 = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=json.dumps({"model": "inkling-fok-memory", "messages": msgs_mid, "stream": False}).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Scope": "repo:demo"},
                    method="POST",
                )
                with urllib.request.urlopen(req3, timeout=5) as r3:
                    r3.read()
                state.drain_pending_writes()
                self.assertEqual(len(mock.requests), 4)
            finally:
                srv.shutdown()
                state.close()
                srv.server_close()
                mock.close()


if __name__ == "__main__":
    unittest.main()
