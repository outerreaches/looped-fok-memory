"""Unit & integration tests for Phase 3 L5 Sensory Audio Input Bus & `.fokpkg` v2 `sensory_audio`."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from looped_fok.backends.base import (
    BackendCapabilities,
    ByteLineStream,
    FOKBackend,
    FOKSignal,
    ListByteStream,
    ProbeStreamResult,
)
from looped_fok.cartridges import CartridgeManager, build_fokpkg_v2, verify_fokpkg_v2
from looped_fok.manifest import BankManifest
from looped_fok.proxy import FOKProxyState, make_handler
from looped_fok.sensory import (
    D_MODEL,
    SensoryAudioEngine,
    decode_input_audio_part,
    decode_wav_bytes_16k,
    has_input_audio,
    pack_l5_patch,
    unpack_l5_patch,
)
from looped_fok.store import GeneralMemoryStore


def _make_wav_bytes(sr: int = 16000, nch: int = 1, duration_s: float = 0.1, freq_hz: float = 440.0) -> bytes:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.5 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype("<i2")
    if nch > 1:
        sig = np.repeat(sig[:, None], nch, axis=1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return buf.getvalue()


def _make_dummy_ridge_npz(d_in: int = 16, k_slots: int = 4) -> bytes:
    rng = np.random.default_rng(42)
    buf = io.BytesIO()
    np.savez(
        buf,
        ast_env__w=rng.normal(0, 0.05, size=(d_in, k_slots * D_MODEL)).astype(np.float16),
        ast_env__z_mean=np.zeros((1, d_in), dtype=np.float32),
        ast_env__z_std=np.ones((1, d_in), dtype=np.float32),
        ast_env__h_mean=np.zeros((1, k_slots * D_MODEL), dtype=np.float32),
        ast_env__target_rms=np.array(6.0, dtype=np.float32),
        ast_env__k_slots=np.array(k_slots, dtype=np.int32),
        ast_env__inject_layer=np.array(5, dtype=np.int32),
        ast_env__encoder_id=np.array("MIT/ast-finetuned-audioset-10-10-0.4593"),
        ast_env__encoder_kind=np.array("ast"),
    )
    return buf.getvalue()


class _FakeSensoryBackend(FOKBackend):
    def __init__(self, *, reply_in_reasoning: bool = False) -> None:
        self.passthrough_payloads: list[dict[str, Any]] = []
        self.reply_in_reasoning = reply_in_reasoning

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="fake-sensory",
            supports_native_skill_activation=False,
            supports_sentinel_protocol=True,
            supports_hot_swap=True,
            extra={"supports_l5_patch": True},
        )

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        return {"ok": True, "backend": "fake-sensory"}

    def count_input_tokens(self, messages: list[dict[str, Any]]) -> int | None:
        # Deterministic token counter: 5 header tokens + word count of last message + 1 end token
        last = str((messages[-1] if messages else {}).get("content") or "")
        return 5 + len(last.split()) + 1

    def open_passthrough(self, payload: dict[str, Any], *, ephemeral: bool = False) -> ByteLineStream:
        self.passthrough_payloads.append(dict(payload))
        delta = (
            {"reasoning_content": "dog barking"}
            if self.reply_in_reasoning
            else {"content": "dog barking"}
        )
        chunks = [
            f"data: {json.dumps({'id': 'cmpl-1', 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n".encode(),
            f"data: {json.dumps({'id': 'cmpl-1', 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n".encode(),
            b"data: [DONE]\n",
        ]
        return ListByteStream(chunks)

    def probe_turn(
        self,
        base_payload: dict[str, Any],
        *,
        has_memories: bool,
        enable_skill_gate: bool,
        manifest: BankManifest,
    ) -> ProbeStreamResult:
        sig = FOKSignal(did_read=False, did_write=False, routed_category=None)
        return ProbeStreamResult(signal=sig, prebuffered_sse=[], stream=self.open_passthrough(base_payload))

    def open_adapter_replay(self, base_payload: dict[str, Any], *, slot: int, scale: float = 1.0, **kwargs: Any) -> ByteLineStream:
        return self.open_passthrough(base_payload)

    def run_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


class TestSensoryAudio(unittest.TestCase):
    def test_pack_unpack_single_and_dual_span(self) -> None:
        rng = np.random.default_rng(7)
        v1 = rng.normal(0, 1, size=(4, D_MODEL)).astype(np.float32)
        hx = pack_l5_patch(v1, pos0=12, layer_sel=5)
        lyr, pos0, k0, pos1, k1, out = unpack_l5_patch(hx)
        self.assertEqual((lyr, pos0, k0, pos1, k1), (5, 12, 4, 0, 0))
        self.assertEqual(out.shape, (4, D_MODEL))
        np.testing.assert_allclose(out, v1.astype(np.float16).astype(np.float32), atol=1e-3)

        v2 = rng.normal(0, 1, size=(8, D_MODEL)).astype(np.float32)
        hx2 = pack_l5_patch(v2, pos0=10, layer_sel=5, pos1=21, k1=4)
        lyr2, p0, c0, p1, c1, out2 = unpack_l5_patch(hx2)
        self.assertEqual((lyr2, p0, c0, p1, c1), (5, 10, 4, 21, 4))
        self.assertEqual(out2.shape, (8, D_MODEL))

        with self.assertRaises(ValueError):
            pack_l5_patch(np.zeros((17, D_MODEL), dtype=np.float32), pos0=0)
        with self.assertRaises(ValueError):
            unpack_l5_patch("00" * 16)

    def test_decode_wav_and_input_audio_part(self) -> None:
        wav16 = _make_wav_bytes(sr=16000, nch=1, duration_s=0.1)
        arr16 = decode_wav_bytes_16k(wav16)
        self.assertEqual(arr16.dtype, np.float32)
        self.assertEqual(len(arr16), 1600)

        wav44_stereo = _make_wav_bytes(sr=44100, nch=2, duration_s=0.1)
        arr_rs = decode_wav_bytes_16k(wav44_stereo)
        self.assertEqual(arr_rs.dtype, np.float32)
        self.assertAlmostEqual(len(arr_rs), 1600, delta=15)

        part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav16).decode(), "format": "wav"}}
        self.assertTrue(has_input_audio([{"role": "user", "content": [part]}]))
        self.assertFalse(has_input_audio([{"role": "user", "content": "hello"}]))
        decoded = decode_input_audio_part(part)
        self.assertEqual(len(decoded), 1600)

        with self.assertRaises(ValueError):
            decode_input_audio_part({"type": "input_audio", "input_audio": {"data": "AA==", "format": "mp3"}})

    def test_fokpkg_v2_sensory_audio_bundle_and_automount(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            pkg = cdir / "audio-test.fokpkg"
            build_fokpkg_v2(
                pkg,
                name="audio-test",
                kind="sensory_audio",
                scope="sensory:audio",
                description="Test L5 audio ridge cartridge",
                ridge_l5_npz=_make_dummy_ridge_npz(d_in=16, k_slots=4),
            )
            ok, msg, meta = verify_fokpkg_v2(pkg)
            self.assertTrue(ok, msg)
            self.assertEqual(meta["kind"], "sensory_audio")

            backend = _FakeSensoryBackend()
            mgr = CartridgeManager(cartridge_dir=cdir, manifest=BankManifest.default(), backend=backend)
            snap = mgr.snapshot()
            self.assertTrue(snap["supports_l5_patch"])
            self.assertEqual(len(snap["mounted_sensory"]), 1)
            self.assertEqual(snap["mounted_sensory"][0]["name"], "audio-test:ast_env")

            # Direct RidgeHead projection norm calibration check
            head = mgr.sensory.select_head("ast")
            self.assertIsNotNone(head)
            assert head is not None
            proj = head.project(np.ones(16, dtype=np.float32))
            self.assertEqual(proj.shape, (4, D_MODEL))
            rms = float(np.sqrt(np.mean(proj ** 2)))
            self.assertAlmostEqual(rms, 6.0, places=3)

            res = mgr.unmount_sensory("audio-test")
            self.assertEqual(res["status"], "unmounted")
            self.assertEqual(len(mgr.snapshot()["mounted_sensory"]), 0)

    def test_proxy_input_audio_single_and_dual_clip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            build_fokpkg_v2(
                cdir / "audio-test.fokpkg",
                name="audio-test",
                kind="sensory_audio",
                scope="sensory:audio",
                description="Test L5 audio ridge",
                ridge_l5_npz=_make_dummy_ridge_npz(d_in=16, k_slots=4),
            )
            backend = _FakeSensoryBackend(reply_in_reasoning=True)
            manifest = BankManifest.default()
            state = FOKProxyState(
                "http://127.0.0.1:1",
                "test-model",
                "test-public",
                cdir / "mem.db",
                backend=backend,
                manifest=manifest,
                cartridge_dir=cdir,
            )
            # Stub out HF encoder download in unit test; test full Ridge projection + packing + proxy wiring
            def _fake_encode(wav_16k: np.ndarray, *, preference: str | None = None):
                head = state.cartridges.sensory.select_head(preference)
                assert head is not None
                z = np.full((16,), float(np.mean(np.abs(wav_16k))) + 0.1, dtype=np.float32)
                return head, head.project(z)

            state.cartridges.sensory.encode_and_project = _fake_encode  # type: ignore[method-assign]

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                wav_b64 = base64.b64encode(_make_wav_bytes()).decode()

                # 1. Single-clip OpenAI input_audio request
                req1 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "test-public",
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                                {"type": "text", "text": "What sound is this?"},
                            ],
                        }],
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req1, timeout=10) as resp:
                    body = json.loads(resp.read().decode())
                self.assertEqual(body["choices"][0]["message"]["content"], "dog barking")
                self.assertEqual(body["fok_sensory"]["clips"], 1)
                self.assertEqual(body["fok_sensory"]["k0"], 4)
                self.assertEqual(body["fok_sensory"]["k1"], 0)
                sent1 = backend.passthrough_payloads[-1]
                self.assertIn("fok_l5_patch", sent1)
                self.assertEqual(sent1["reasoning_effort"], "none")
                self.assertIn("fok_prefill", sent1)
                lyr, pos0, k0, pos1, k1, vecs = unpack_l5_patch(sent1["fok_l5_patch"])
                self.assertEqual((lyr, k0, k1, vecs.shape), (5, 4, 0, (4, D_MODEL)))
                self.assertEqual(pos0, body["fok_sensory"]["pos0"])

                # 2. Dual-clip OpenAI input_audio request
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "test-public",
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                                {"type": "text", "text": "Which came first?"},
                            ],
                        }],
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req2, timeout=10) as resp:
                    body2 = json.loads(resp.read().decode())
                self.assertEqual(body2["fok_sensory"]["clips"], 2)
                self.assertEqual(body2["fok_sensory"]["k0"], 4)
                self.assertEqual(body2["fok_sensory"]["k1"], 4)
                sent2 = backend.passthrough_payloads[-1]
                lyr2, p0, c0, p1, c1, vecs2 = unpack_l5_patch(sent2["fok_l5_patch"])
                self.assertEqual((lyr2, c0, c1, vecs2.shape), (5, 4, 4, (8, D_MODEL)))
                self.assertGreater(p1, p0 + c0)

                # 3. Unmounted sensory cartridge -> clean HTTP 400
                state.cartridges.unmount_sensory("audio-test")
                # Restore real encode_and_project so it raises RuntimeError when no heads are mounted
                state.cartridges.sensory.encode_and_project = SensoryAudioEngine.encode_and_project.__get__(  # type: ignore[method-assign]
                    state.cartridges.sensory, SensoryAudioEngine
                )
                req3 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "test-public",
                        "messages": [{
                            "role": "user",
                            "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}],
                        }],
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req3, timeout=10)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
