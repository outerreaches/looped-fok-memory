"""Unit & end-to-end tests for 16-slot layered pack_ctrl v2, Generalized Probe Bus, per-session pins, and MCP tool."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from looped_fok.backends.base import (
    BackendCapabilities,
    ByteLineStream,
    FOKBackend,
    FOKSignal,
    ListByteStream,
    ProbeStreamResult,
)
from looped_fok.backends.loom import (
    BUS_TOKEN_TO_CHANNEL,
    inspect_bus_token,
    pack_adapter_ctrl,
    pack_bus_sweep_ctrl,
    pack_bus_target_ctrl,
)
from looped_fok.manifest import (
    BankManifest,
    CHANNEL_TOKEN_IDS,
    SkillSlotSpec,
    TARGETED_BUS_HIT_TOKEN,
    TARGETED_BUS_HIT_TOKEN_ID,
    sentinel_token_for_slot,
)
from looped_fok.mcp_cartridges import CartridgeMCPClient, handle_jsonrpc_request
from looped_fok.probe_bus import (
    ProbeBusRegistry,
    SessionCapabilityManager,
    parse_layered_skill_header,
)
from looped_fok.proxy import FOKProxyState, make_handler
from http.server import ThreadingHTTPServer


class _LayeredFakeBackend(FOKBackend):
    def __init__(self) -> None:
        self.replay_calls: list[dict[str, Any]] = []
        self.bus_hits_by_channel: dict[int, float] = {}
        self.next_signal = FOKSignal(did_read=False, did_write=False)

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="fake-16slot",
            supports_native_skill_activation=False,
            supports_sentinel_protocol=True,
            supports_hot_swap=False,
            extra={
                "max_slots": 16,
                "num_probe_channels": 32,
                "supports_layering": True,
                "supports_probe_bus": True,
            },
        )

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        return {"ok": True, "backend": "fake-16slot"}

    def _sse(self, text: str) -> ByteLineStream:
        chunk = json.dumps({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})
        done = json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        return ListByteStream([f"data: {chunk}\n\n".encode(), f"data: {done}\n\n".encode(), b"data: [DONE]\n\n"])

    def open_passthrough(self, payload: dict[str, Any], *, ephemeral: bool = False) -> ByteLineStream:
        return self._sse("passthrough")

    def probe_turn(
        self,
        base_payload: dict[str, Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> ProbeStreamResult:
        return ProbeStreamResult(signal=self.next_signal, prebuffered_sse=[], stream=self._sse("autopilot"))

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
        self.replay_calls.append(
            {
                "slot": slot,
                "scale": scale,
                "slot_b": slot_b,
                "scale_b": scale_b,
                "mem_scale": mem_scale,
                "fok_prefill": fok_prefill,
            }
        )
        return self._sse(f"replay(slot={slot},slot_b={slot_b},mem={mem_scale})")

    def probe_bus(
        self,
        base_payload: dict[str, Any],
        *,
        channel: int | None = None,
        fok_prefill: str | None = None,
    ) -> dict[int, float]:
        self.last_bus_prefill = fok_prefill
        if channel is not None:
            return {channel: self.bus_hits_by_channel[channel]} if channel in self.bus_hits_by_channel else {}
        return dict(self.bus_hits_by_channel)

    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "[]"}}]}


class TestProbeBusAndLayering(unittest.TestCase):
    def test_pack_ctrl_v2_backward_compat_and_3layer(self) -> None:
        # Legacy single-slot bit-exactness for slots 0..3
        for sl in range(4):
            for sc in (0.0, 0.8, 1.0, 1.25):
                legacy = (0x7 << 28) | ((sl & 0x3) << 16) | int(round(sc * 256.0))
                self.assertEqual(pack_adapter_ctrl(sc, slot=sl), legacy)

        # Full 3-layer 16-slot encoding: slot_a=5 (0.8), slot_b=13 (0.75), mem_scale=1.0
        w = pack_adapter_ctrl(0.8, slot=5, slot_b=13, scale_b=0.75, mem_scale=1.0)
        u = w & 0xFFFFFFFF
        self.assertEqual((u >> 28) & 0xF, 0x7)
        self.assertEqual((u >> 24) & 0xF, 8)     # 1.0 * 8
        self.assertEqual((u >> 20) & 0xF, 13)    # slot_b
        self.assertEqual((u >> 16) & 0xF, 5)     # slot_a
        self.assertEqual((u >> 10) & 0x3F, 24)   # 0.75 * 32
        self.assertEqual(u & 0x3FF, 205)         # round(0.8 * 256)

    def test_non_colliding_channel_token_map(self) -> None:
        reserved_gaps = {200008, 200010, 200022, 200024, 200028, 200049}
        self.assertEqual(len(CHANNEL_TOKEN_IDS), 32)
        self.assertEqual(len(set(CHANNEL_TOKEN_IDS)), 32)
        self.assertTrue(reserved_gaps.isdisjoint(set(CHANNEL_TOKEN_IDS)))
        self.assertNotIn(TARGETED_BUS_HIT_TOKEN_ID, set(CHANNEL_TOKEN_IDS))
        self.assertEqual(sentinel_token_for_slot(1), "<|unused_200025|>")
        self.assertEqual(sentinel_token_for_slot(3), "<|unused_200027|>")
        self.assertEqual(sentinel_token_for_slot(4), "<|unused_200029|>")
        self.assertEqual(sentinel_token_for_slot(13), "<|unused_200038|>")
        self.assertEqual(BUS_TOKEN_TO_CHANNEL["<|unused_200038|>"], 12)
        self.assertEqual(BUS_TOKEN_TO_CHANNEL["<|unused_200041|>"], 15)
        self.assertEqual(inspect_bus_token({"content": TARGETED_BUS_HIT_TOKEN}), (TARGETED_BUS_HIT_TOKEN, None, True))
        self.assertEqual(inspect_bus_token({"content": "<|unused_200041|>"}), ("<|unused_200041|>", 15, False))

    def test_bus_sweep_and_targeted_ctrl_encoding(self) -> None:
        sw = pack_bus_sweep_ctrl() & 0xFFFFFFFF
        self.assertEqual((sw >> 28) & 0xF, 0x6)
        self.assertEqual((sw >> 20) & 0x7, 6)
        for ch in (0, 12, 15, 16, 20, 31):
            t = pack_bus_target_ctrl(ch) & 0xFFFFFFFF
            self.assertEqual((t >> 28) & 0xF, 0x6)
            self.assertEqual((t >> 20) & 0x7, 4)
            self.assertNotIn((t >> 20) & 0xF, (7, 15))
            decoded_ch = ((t >> 16) & 0xF) | ((((t >> 23) & 0x1)) << 4)
            self.assertEqual(decoded_ch, ch)

    def test_layered_header_and_session_manager(self) -> None:
        self.assertEqual(parse_layered_skill_header("rust"), ("rust", None, None, None))
        self.assertEqual(parse_layered_skill_header("rust+humanwrite-v2"), ("rust", None, "humanwrite-v2", None))
        self.assertEqual(parse_layered_skill_header("rust:0.9+humanwrite-v2:0.7"), ("rust", 0.9, "humanwrite-v2", 0.7))
        self.assertEqual(parse_layered_skill_header("auto"), (None, None, None, None))

        mgr = SessionCapabilityManager(default_ttl_s=60.0)
        self.assertIsNone(mgr.get("s1"))
        st = mgr.set_pin("s1", skill_a="rust", scale_a=0.9, skill_b="humanwrite-v2", scale_b=0.7)
        self.assertEqual(st.skill_a, "rust")
        self.assertEqual(st.skill_b, "humanwrite-v2")
        self.assertEqual(mgr.get("s1").skill_b, "humanwrite-v2")
        self.assertTrue(mgr.release("s1"))
        self.assertIsNone(mgr.get("s1"))

    def test_proxy_session_layering_probe_bus_and_mcp_e2e(self) -> None:
        manifest = BankManifest(
            name="test-16slot",
            slots={
                "memory": SkillSlotSpec("memory", slot=0, scale=1.0, kind="memory"),
                "rust": SkillSlotSpec("rust", slot=1, scale=1.0, sentinel_token=sentinel_token_for_slot(1), kind="skill"),
                "humanwrite-v2": SkillSlotSpec("humanwrite-v2", slot=13, scale=1.0, sentinel_token=sentinel_token_for_slot(13), kind="style"),
            },
        )
        backend = _LayeredFakeBackend()
        with tempfile.TemporaryDirectory() as td:
            state = FOKProxyState(
                upstream_url="http://127.0.0.1:1",
                upstream_model="fake",
                public_model="Inkling-2-Mini",
                store_path=Path(td) / "mem.db",
                enable_skills=True,
                backend=backend,
                manifest=manifest,
            )
            # Register a Probe Bus sidecar for ch=17 (needs_web_search) and enable ch=15 (tool_return phase_synthesize)
            state.probe_bus.register_sidecar("web_search", lambda ctx: f"[SIDECAR_SEARCH: verified fact for {ctx['user_text'][:20]}]")
            state.probe_bus.set_enabled("needs_web_search", True)
            state.probe_bus.set_enabled("phase_synthesize", True)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                mcp_client = CartridgeMCPClient(base_url, default_session="sess-a")

                # 1. MCP initialize + tools/list + list cartridges
                init_r = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, mcp_client)
                self.assertIn("serverInfo", init_r["result"])
                tl_r = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, mcp_client)
                self.assertEqual(tl_r["result"]["tools"][0]["name"], "cartridge_control")

                # 2. MCP layer rust + humanwrite-v2 on sess-a ONLY
                lay_r = handle_jsonrpc_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "cartridge_control",
                            "arguments": {"action": "layer", "name": "rust", "layer_with": "humanwrite-v2", "scale": 0.9, "layer_scale": 0.75},
                        },
                    },
                    mcp_client,
                )
                self.assertFalse(lay_r["result"]["isError"])

                # 3. Chat completion on sess-a uses layered slot=1 + slot_b=13!
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps({"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "Write a parser"}]}).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Session": "sess-a"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    res = json.loads(r.read().decode())
                self.assertIn("slot=1,slot_b=13", res["choices"][0]["message"]["content"])
                self.assertEqual(backend.replay_calls[-1]["slot"], 1)
                self.assertEqual(backend.replay_calls[-1]["slot_b"], 13)
                self.assertAlmostEqual(backend.replay_calls[-1]["scale"], 0.9)
                self.assertAlmostEqual(backend.replay_calls[-1]["scale_b"], 0.75)

                # 4. Different session sess-b remains in autopilot + receives ch=17 Probe Bus sidecar prefill!
                backend.bus_hits_by_channel = {17: 2.4}
                req2 = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps({"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "Latest Rust release?"}]}).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Session": "sess-b"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=10) as r:
                    _ = json.loads(r.read().decode())
                self.assertIn("[SIDECAR_SEARCH: verified fact for Latest Rust release?]", backend.replay_calls[-1]["fok_prefill"])

                # 5. Tool-return turn triggers ch=15 phase_synthesize -> engages humanwrite-v2 (Slot 13)!
                backend.bus_hits_by_channel = {15: 3.1}
                req3 = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "Inkling-2-Mini",
                            "messages": [
                                {"role": "user", "content": "Explore repo and draft thread"},
                                {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                                {"role": "tool", "tool_call_id": "t1", "content": "README contents"},
                            ],
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json", "X-FOK-Session": "sess-b"},
                    method="POST",
                )
                with urllib.request.urlopen(req3, timeout=10) as r:
                    _ = json.loads(r.read().decode())
                self.assertEqual(backend.replay_calls[-1]["slot"], 13)

                # 6. MCP release restores sess-a to autopilot
                rel_r = handle_jsonrpc_request(
                    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "cartridge_control", "arguments": {"action": "release"}}},
                    mcp_client,
                )
                self.assertIn('"autopilot"', rel_r["result"]["content"][0]["text"])
            finally:
                srv.shutdown()
                srv.server_close()


    def test_end_thinking_needs_verify_sidecar_e2e(self) -> None:
        """Verify ch=16 (`needs_verify`) intercepts right at </thought> and injects verified note via KV-safe fok_prefill."""
        manifest = BankManifest.memory_only()
        backend = _LayeredFakeBackend()

        def _sse_think_then_answer(think_s: str, ans_s: str) -> ByteLineStream:
            c1 = json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": think_s}, "finish_reason": None}]})
            c2 = json.dumps({"choices": [{"index": 0, "delta": {"content": ans_s}, "finish_reason": None}]})
            done = json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            return ListByteStream([f"data: {c1}\n\n".encode(), f"data: {c2}\n\n".encode(), f"data: {done}\n\n".encode(), b"data: [DONE]\n\n"])

        backend.probe_turn = lambda *a, **kw: ProbeStreamResult(
            signal=FOKSignal(did_read=False, did_write=False),
            prebuffered_sse=[],
            stream=_sse_think_then_answer("Not sure if pin 5 is SCL or GND without checking datasheet.", "Maybe pin 5 is SCL?"),
        )
        backend.bus_hits_by_channel = {16: 3.4}

        with tempfile.TemporaryDirectory() as td:
            state = FOKProxyState(
                upstream_url="http://127.0.0.1:1",
                upstream_model="fake",
                public_model="Inkling-2-Mini",
                store_path=Path(td) / "mem.db",
                enable_skills=True,
                backend=backend,
                manifest=manifest,
            )
            state.probe_bus.register_sidecar("verify", lambda ctx: f"[FOK_VERIFY: INA219 pin 5 = VS (verified for {len(ctx['thinking'])}c thought)]")
            state.probe_bus.set_enabled("needs_verify", True)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "What is pin 5 of INA219?"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    res = json.loads(r.read().decode())
                self.assertIn("replay(", res["choices"][0]["message"]["content"])
                self.assertIn("Not sure if pin 5", backend.last_bus_prefill)
                self.assertIn("[FOK_VERIFY: INA219 pin 5 = VS", backend.replay_calls[-1]["fok_prefill"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_mlx_max_tokens_and_parser_mode(self) -> None:
        from looped_fok.backends.mlx import (
            DEFAULT_MLX_MAX_TOKENS,
            TOK_END_MSG,
            TOK_TEXT,
            TOK_THINK,
            _infer_initial_parser_mode,
            _resolve_max_tokens,
        )

        self.assertEqual(_resolve_max_tokens({}), DEFAULT_MLX_MAX_TOKENS)
        self.assertGreaterEqual(DEFAULT_MLX_MAX_TOKENS, 16384)
        self.assertEqual(_resolve_max_tokens({"max_tokens": None, "max_completion_tokens": 16384}), 16384)
        self.assertEqual(_resolve_max_tokens({"max_tokens": 4096, "max_completion_tokens": 16384}), 4096)
        self.assertEqual(_resolve_max_tokens({"max_tokens": 0}), DEFAULT_MLX_MAX_TOKENS)

        self.assertEqual(_infer_initial_parser_mode(None), "header")
        self.assertEqual(_infer_initial_parser_mode(f"{TOK_THINK}reasoning..."), "thinking")
        self.assertEqual(_infer_initial_parser_mode(f"{TOK_THINK}done{TOK_END_MSG}{TOK_TEXT}"), "text")
        self.assertEqual(_infer_initial_parser_mode(f"{TOK_THINK}done{TOK_END_MSG}"), "header")

    def test_fokpkg_v2_optional_tok_gate_roundtrip(self) -> None:
        import io
        import zipfile
        import numpy as np
        from looped_fok.cartridges import build_fokpkg_v2, load_tok_gate_from_bytes, verify_fokpkg_v2

        buf = io.BytesIO()
        w_in = np.linspace(-0.1, 0.1, 2304, dtype=np.float32)
        np.savez(buf, w=w_in, b=np.array([-1.25], dtype=np.float32))
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dummy_ad = tdp / "ad.gguf"
            dummy_ad.write_bytes(b"GGUFdummy")
            pkg = tdp / "gated.fokpkg"
            manifest = build_fokpkg_v2(
                pkg,
                name="rust",
                scope="skill:rust",
                kind="skill",
                adapter_gguf=dummy_ad,
                tok_gate_npz=buf.getvalue(),
            )
            self.assertIn("tok_gate.npz", manifest["files"])
            ok, msg, _ = verify_fokpkg_v2(pkg)
            self.assertTrue(ok, msg)
            with zipfile.ZipFile(pkg, "r") as zf:
                w_out, b_out = load_tok_gate_from_bytes(zf.read("tok_gate.npz"))
            self.assertTrue(np.allclose(w_in, w_out))
            self.assertAlmostEqual(b_out, -1.25, places=5)


if __name__ == "__main__":
    unittest.main()
