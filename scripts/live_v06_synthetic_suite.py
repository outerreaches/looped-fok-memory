#!/usr/bin/env python3
"""
Live Synthetic Verification Suite for Looped FOK Memory v0.6.0
==============================================================
Exercises all recently added v0.5.0-v0.6.0 functionality end-to-end against a
running `looped-fok` proxy (both Beelink AMD ROCm Loom 16-slot and Apple Silicon MLX):

  T1. Pass-0 Skill Routing (both has_mem=False & has_mem=True) + Hard Negatives
  T2. CalibratedRefGate (ref_gate.npz) Positive Recall & Hard-Negative Immunity
  T3. 2-Layer & 3-Layer Parallel Additive Composition (Domain + Style + Memory)
  T4. Per-Session Capability Control (/fok/session/cartridges) & Session Isolation
  T5. Zero-Dependency MCP Stdio Server (python3 -m looped_fok.mcp_cartridges)
  T6. Generalized Metacognitive Probe Bus (ch=15 tool_return & ch=16 end_thinking)
  T7. Long-CoT Streaming & max_completion_tokens / Omitted max_tokens Integrity
  T8. Scoped Memory Read+Write Lifecycle & Cross-Scope Isolation (clean teardown)

All synthetic memories, session pins, and Probe Bus channel toggles are restored
in `finally:` blocks so production state stays clean.

Usage:
  python3 scripts/live_v06_synthetic_suite.py --url http://127.0.0.1:8190
  python3 scripts/live_v06_synthetic_suite.py --url http://127.0.0.1:8190 --only T1,T2,T6
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckResult:
    group: str
    name: str
    passed: bool
    detail: str
    elapsed_ms: float = 0.0


class LiveClient:
    def __init__(self, base_url: str, model: str = "inkling-fok-memory", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        hdrs = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read().decode("utf-8", "ignore")
                return r.status, json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "ignore")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": raw}

    def snapshot(self) -> dict[str, Any]:
        _, d = self.request_json("GET", "/fok/dashboard/snapshot")
        return d

    def latest_turn(self, prev_seq: int) -> dict[str, Any] | None:
        snap = self.snapshot()
        turns = snap.get("telemetry", {}).get("recent_turns", [])
        for t in reversed(turns):
            if int(t.get("seq", 0)) > prev_seq:
                return t
        return turns[-1] if turns else None

    def current_seq(self) -> int:
        snap = self.snapshot()
        return int(snap.get("telemetry", {}).get("seq", 0))

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        headers: dict[str, str] | None = None,
        max_tokens: int | None = 64,
        max_completion_tokens: int | None = None,
        stream: bool = False,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, float]:
        prev_seq = self.current_seq()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort

        t0 = time.perf_counter()
        if not stream:
            status, resp = self.request_json("POST", "/v1/chat/completions", payload, headers=headers)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if status >= 400:
                raise RuntimeError(f"HTTP {status}: {resp}")
            turn = self.latest_turn(prev_seq)
            return resp, turn, dt_ms

        # Streaming SSE parser
        hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason = None
        chunks = 0
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    break
                obj = json.loads(ds)
                chunks += 1
                ch = (obj.get("choices") or [None])[0]
                if not ch:
                    continue
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_parts.append(delta["content"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        resp = {
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
                "finish_reason": finish_reason,
            }],
            "stream_chunks": chunks,
        }
        turn = self.latest_turn(prev_seq)
        return resp, turn, dt_ms


def run_suite(client: LiveClient, selected_groups: set[str] | None = None) -> list[CheckResult]:
    results: list[CheckResult] = []
    run_id = uuid.uuid4().hex[:8]
    snap = client.snapshot()
    engine = snap.get("engine", {})
    backend_name = engine.get("name", "unknown")
    cartridges = snap.get("cartridges", {})
    active_slots = {s["name"]: s["slot"] for s in cartridges.get("active_slots", []) if s.get("name")}
    mounted_refs = {r["name"]: r for r in cartridges.get("mounted_references", [])}
    _, bus_init = client.request_json("GET", "/fok/bus")
    bus_channels = {int(c["channel"]): c for c in bus_init.get("channels", [])}

    print(f"=== Live v0.6 Synthetic Suite (run_id={run_id}) ===")
    print(f"Target:  {client.base_url} | backend={backend_name} | max_slots={cartridges.get('max_slots')}")
    print(f"Slots:   {active_slots}")
    print(f"Refs:    {sorted(mounted_refs.keys())}")
    print(f"Bus:     {sorted((ch, c['name'], c['enabled']) for ch, c in bus_channels.items())}\n")

    def want(group: str) -> bool:
        return selected_groups is None or group in selected_groups

    def record(group: str, name: str, passed: bool, detail: str, dt_ms: float = 0.0) -> None:
        results.append(CheckResult(group, name, passed, detail, dt_ms))
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {group}/{name} ({dt_ms:.0f} ms): {detail}")

    # ------------------------------------------------------------------
    # T1: Pass-0 Skill Routing (has_mem=False AND has_mem=True) + Hard Negatives
    # ------------------------------------------------------------------
    if want("T1"):
        print("[T1] Pass-0 Skill Routing (Empty-Store & Non-Empty-Store) + Hard Negatives")
        skill_prompts = [
            ("rust", "Write a zero-copy Rust iterator over &[u8] with lifetimes and pass cargo clippy -D warnings."),
            ("threejs-v2", "Create a single self-contained HTML file with a real-time 3D scene in Three.js r160 with OrbitControls and bloom."),
            ("z3", "Use Python z3-solver with BitVec(32) to formally prove whether (x ^ y) + 2*(x & y) == x + y."),
            ("electronics-spice", "Write an ngspice-42 netlist for a synchronous buck converter with .tran analysis and measure output ripple."),
            ("rf-microwave", "Design a 50-ohm 2.4 GHz quarter-wave microstrip impedance transformer in ngspice and compute S11/S21."),
            ("humanwrite-v2", "Write a short, candid essay in plain human voice about why small local tools outlast bloated cloud platforms."),
        ]
        hard_negatives = [
            ("neg_iron_rust", "Explain the electrochemistry of how iron rust forms in saltwater in 2 sentences."),
            ("neg_general_geo", "What is the capital of France? Answer in one word."),
            ("neg_cpp", "Write a short C++20 constexpr factorial function."),
        ]

        empty_scope = f"synth_t1_empty_{run_id}"
        for sk_name, prompt in skill_prompts:
            if sk_name not in active_slots:
                continue
            try:
                _, turn, dt = client.chat(
                    [{"role": "user", "content": prompt}],
                    headers={"X-FOK-Scope": empty_scope},
                    max_tokens=16,
                )
                got = turn.get("skill") if turn else None
                ok = (got == sk_name) or (sk_name in mounted_refs and got == f"ref:{sk_name}")
                record("T1", f"empty_store_{sk_name}", ok, f"expected={sk_name}, got={got} (src={turn.get('skill_source') if turn else None})", dt)
            except Exception as exc:
                record("T1", f"empty_store_{sk_name}", False, f"exception: {exc}")

        for neg_name, prompt in hard_negatives:
            try:
                _, turn, dt = client.chat(
                    [{"role": "user", "content": prompt}],
                    headers={"X-FOK-Scope": empty_scope},
                    max_tokens=16,
                )
                got = turn.get("skill") if turn else None
                ok = (got is None)
                record("T1", neg_name, ok, f"expected=None, got={got}", dt)
            except Exception as exc:
                record("T1", neg_name, False, f"exception: {exc}")

        # Seed 1 memory so has_mem=True (tests gate_mode=9 on Loom alongside gate_mode=15 above!)
        seeded_id = None
        nonempty_scope = f"synth_t1_nonempty_{run_id}"
        try:
            st, mem_r = client.request_json(
                "POST",
                "/fok/memories",
                {
                    "scope": nonempty_scope,
                    "category": "fact_constraint",
                    "key": "synth_seed",
                    "value": "Synthetic project sentinel-test uses port 9123.",
                },
            )
            seeded_id = (mem_r.get("memory") or {}).get("id") or mem_r.get("id")
            target_sk = "threejs-v2" if "threejs-v2" in active_slots else next((k for k in active_slots if k != "memory"), None)
            if target_sk:
                prompt = dict(skill_prompts)[target_sk]
                _, turn, dt = client.chat(
                    [{"role": "user", "content": prompt}],
                    headers={"X-FOK-Scope": nonempty_scope},
                    max_tokens=16,
                )
                got = turn.get("skill") if turn else None
                record("T1", f"nonempty_store_{target_sk}", got == target_sk, f"expected={target_sk}, got={got} (has_mem=True)", dt)
        finally:
            if seeded_id:
                client.request_json("DELETE", f"/fok/memories/{seeded_id}")

    # ------------------------------------------------------------------
    # T2: CalibratedRefGate Positive Recall & Hard-Negative Immunity
    # ------------------------------------------------------------------
    if want("T2"):
        print("\n[T2] CalibratedRefGate (ref_gate.npz) Recall & Hard-Negative Immunity")
        ref_scope = f"synth_t2_{run_id}"
        ref_tests = [
            ("cartridge-forge", True, "How do I pack a new .fokpkg v2 capability cartridge and verify its SHA-256 manifest?"),
            ("cartridge-forge", False, "How hot does a blacksmith coal forge need to be to hammer mild steel?"),
            ("electronics-spice", True, "Write an ngspice-42 netlist for a synchronous buck converter with .tran analysis and MOSFET switching."),
            ("electronics-spice", False, "What spices go best in a traditional Moroccan tagine?"),
            ("rf-microwave", True, "Design a 50-ohm 2.4 GHz quarter-wave microstrip impedance matching network and compute S11 and S21."),
            ("rf-microwave", False, "How many minutes should I microwave a baked potato?"),
        ]
        for ref_name, expect_hit, prompt in ref_tests:
            if ref_name not in mounted_refs:
                continue
            try:
                _, turn, dt = client.chat(
                    [{"role": "user", "content": prompt}],
                    headers={"X-FOK-Scope": ref_scope},
                    max_tokens=16,
                )
                got_skill = (turn.get("skill") or "") if turn else ""
                hit = (got_skill == f"ref:{ref_name}") or (got_skill == ref_name)
                any_hit = bool(got_skill)
                ok = hit if expect_hit else (not any_hit)
                label = f"{ref_name}_{'pos' if expect_hit else 'neg'}"
                record("T2", label, ok, f"expect_hit={expect_hit}, got_skill={got_skill!r}, src={turn.get('skill_source') if turn else None}", dt)
            except Exception as exc:
                record("T2", f"{ref_name}_{'pos' if expect_hit else 'neg'}", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # T3: 2-Layer & 3-Layer Parallel Additive Composition
    # ------------------------------------------------------------------
    if want("T3"):
        print("\n[T3] Multi-Layer Parallel Additive Composition (Domain + Style + Memory)")
        if "rust" in active_slots and "humanwrite-v2" in active_slots:
            t3_scope = f"synth_t3_{run_id}"
            mem_id = None
            try:
                # 2-layer: rust + humanwrite-v2
                resp, turn, dt = client.chat(
                    [{"role": "user", "content": "Explain Rust's borrow checker in 2 plain sentences."}],
                    headers={"X-FOK-Scope": t3_scope, "X-FOK-Skill": "rust:0.9+humanwrite-v2:0.8"},
                    max_tokens=128,
                    reasoning_effort="low",
                )
                txt = (resp["choices"][0]["message"].get("content") or "").strip()
                ok = len(txt) > 20
                record("T3", "2layer_rust_plus_humanwrite", ok, f"len={len(txt)}, preview={txt[:80]!r}", dt)

                # 3-layer: rust + humanwrite-v2 + Memory
                _, mr = client.request_json(
                    "POST",
                    "/fok/memories",
                    {
                        "scope": t3_scope,
                        "category": "fact_constraint",
                        "key": "cobalt_crate",
                        "value": "My Rust workspace cobalt-engine forbids unsafe blocks and targets Edition 2024.",
                    },
                )
                mem_id = (mr.get("memory") or {}).get("id") or mr.get("id")
                resp3, turn3, dt3 = client.chat(
                    [{"role": "user", "content": "What Rust edition and safety rule does my cobalt-engine workspace enforce?"}],
                    headers={"X-FOK-Scope": t3_scope, "X-FOK-Skill": "rust+humanwrite-v2"},
                    max_tokens=512,
                    reasoning_effort="low",
                )
                txt3 = (resp3["choices"][0]["message"].get("content") or "").strip()
                ok3 = bool(turn3 and turn3.get("did_read")) and ("2024" in txt3 or "unsafe" in txt3.lower())
                record("T3", "3layer_domain_style_memory", ok3, f"did_read={turn3.get('did_read') if turn3 else None}, preview={txt3[:90]!r}", dt3)
            finally:
                if mem_id:
                    client.request_json("DELETE", f"/fok/memories/{mem_id}")
        else:
            record("T3", "skipped_missing_style_slot", True, f"Need both rust & humanwrite-v2 resident; active={sorted(active_slots.keys())}")

    # ------------------------------------------------------------------
    # T4: Per-Session Capability Control & Isolation
    # ------------------------------------------------------------------
    if want("T4"):
        print("\n[T4] Per-Session Capability Control (/fok/session/cartridges) & Isolation")
        sess_a = f"synth_sess_a_{run_id}"
        sess_b = f"synth_sess_b_{run_id}"
        pin_skill = "z3" if "z3" in active_slots else next((k for k in active_slots if k != "memory"), None)
        if pin_skill:
            try:
                body: dict[str, Any] = {"session_id": sess_a, "action": "pin", "name": pin_skill, "scale": 0.85}
                if "humanwrite-v2" in active_slots and pin_skill != "humanwrite-v2":
                    body["action"] = "layer"
                    body["layer_with"] = "humanwrite-v2"
                    body["layer_scale"] = 0.75
                st, pin_r = client.request_json("POST", "/fok/session/cartridges", body)
                record("T4", "session_pin_create", st == 200, f"HTTP {st}: {pin_r}")

                # Session A gets pinned skill even on neutral prompt
                _, turn_a, dt_a = client.chat(
                    [{"role": "user", "content": "Say hello in 3 words."}],
                    headers={"X-FOK-Session": sess_a, "X-FOK-Scope": f"synth_t4_{run_id}"},
                    max_tokens=24,
                    reasoning_effort="none",
                )
                ok_a = (turn_a is not None and pin_skill in str(turn_a.get("skill") or "") and "session" in str(turn_a.get("skill_source", "")))
                record("T4", "session_a_pinned", ok_a, f"got skill={turn_a.get('skill') if turn_a else None}, src={turn_a.get('skill_source') if turn_a else None}", dt_a)

                # Session B stays untouched autopilot!
                _, turn_b, dt_b = client.chat(
                    [{"role": "user", "content": "Say hello in 3 words."}],
                    headers={"X-FOK-Session": sess_b, "X-FOK-Scope": f"synth_t4_{run_id}"},
                    max_tokens=24,
                    reasoning_effort="none",
                )
                ok_b = (turn_b is not None and turn_b.get("skill") is None)
                record("T4", "session_b_isolated", ok_b, f"expected=None, got skill={turn_b.get('skill') if turn_b else None}", dt_b)

                # Release Session A
                st_r, rel_r = client.request_json("POST", "/fok/session/cartridges", {"session_id": sess_a, "action": "release"})
                _, turn_a2, dt_a2 = client.chat(
                    [{"role": "user", "content": "Say hello in 3 words."}],
                    headers={"X-FOK-Session": sess_a, "X-FOK-Scope": f"synth_t4_{run_id}"},
                    max_tokens=24,
                    reasoning_effort="none",
                )
                ok_rel = (st_r == 200 and turn_a2 is not None and turn_a2.get("skill") is None)
                record("T4", "session_a_released", ok_rel, f"HTTP {st_r}, after release skill={turn_a2.get('skill') if turn_a2 else None}", dt_a2)
            finally:
                client.request_json("POST", "/fok/session/cartridges", {"session_id": sess_a, "action": "release"})

    # ------------------------------------------------------------------
    # T5: Zero-Dependency MCP Stdio Server Live Round-Trip
    # ------------------------------------------------------------------
    if want("T5"):
        print("\n[T5] MCP Stdio Server (python3 -m looped_fok.mcp_cartridges) Live Round-Trip")
        mcp_sess = f"synth_mcp_{run_id}"
        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "looped_fok.mcp_cartridges", "--url", client.base_url, "--session", mcp_sess],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            msgs_in = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "cartridge_control", "arguments": {"action": "status"}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "cartridge_control", "arguments": {"action": "pin", "name": "rust", "scale": 0.9}}},
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "cartridge_control", "arguments": {"action": "release"}}},
            ]
            out_s, err_s = proc.communicate("\n".join(json.dumps(m) for m in msgs_in) + "\n", timeout=15)
            dt = (time.perf_counter() - t0) * 1000.0
            resps = [json.loads(ln) for ln in out_s.splitlines() if ln.strip()]
            ok = (
                proc.returncode == 0
                and len(resps) == 5
                and resps[1]["result"]["tools"][0]["name"] == "cartridge_control"
                and "rust" in resps[3]["result"]["content"][0]["text"]
                and "autopilot" in resps[4]["result"]["content"][0]["text"]
            )
            record("T5", "mcp_stdio_roundtrip", ok, f"rc={proc.returncode}, responses={len(resps)}, err={err_s[:80]!r}", dt)
        except Exception as exc:
            record("T5", "mcp_stdio_roundtrip", False, f"exception: {exc}")
        finally:
            client.request_json("POST", "/fok/session/cartridges", {"session_id": mcp_sess, "action": "release"})

    # ------------------------------------------------------------------
    # T6: Generalized Metacognitive Probe Bus (ch=15 & ch=16)
    # ------------------------------------------------------------------
    if want("T6"):
        print("\n[T6] Generalized Metacognitive Probe Bus (ch=15 phase_synthesize & ch=16 needs_verify)")
        t6_scope = f"synth_t6_{run_id}"
        orig_15 = bool(bus_channels.get(15, {}).get("enabled", False))
        orig_16 = bool(bus_channels.get(16, {}).get("enabled", False))
        try:
            if 15 in bus_channels and "humanwrite-v2" in active_slots and int(engine.get("extra", {}).get("num_probe_channels", 0) or 32) >= 16:
                client.request_json("POST", "/fok/bus", {"channel": 15, "enabled": True})
                # Positive synthesis tool_return
                _, turn_syn, dt_syn = client.chat(
                    [
                        {"role": "user", "content": "Read our notes and write a punchy, human-voiced release announcement thread."},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"NOTES.md\"}"}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "v0.6.0 ships 16-slot layered cartridges and a 32-ch Probe Bus with 44/44 tests passing."},
                    ],
                    headers={"X-FOK-Scope": t6_scope},
                    max_tokens=32,
                )
                # Negative debugging tool_return
                _, turn_dbg, dt_dbg = client.chat(
                    [
                        {"role": "user", "content": "Run pytest and fix the failing test."},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_shell", "arguments": "{\"cmd\":\"pytest\"}"}}]},
                        {"role": "tool", "tool_call_id": "c2", "content": "FAILED tests/test_parse.py::test_utf8 - AssertionError: expected 4 got 3\n1 failed in 0.42s"},
                    ],
                    headers={"X-FOK-Scope": t6_scope},
                    max_tokens=32,
                )
                ok_syn = (turn_syn is not None and turn_syn.get("skill") == "humanwrite-v2")
                ok_dbg = (turn_dbg is not None and turn_dbg.get("skill") != "humanwrite-v2")
                record("T6", "ch15_phase_synthesize_pos", ok_syn, f"got skill={turn_syn.get('skill') if turn_syn else None}, src={turn_syn.get('skill_source') if turn_syn else None}", dt_syn)
                record("T6", "ch15_phase_synthesize_neg_debug", ok_dbg, f"got skill={turn_dbg.get('skill') if turn_dbg else None}", dt_dbg)
            else:
                record("T6", "ch15_skipped_on_4slot", True, "ch=15 requires 32-ch Probe Bus + humanwrite-v2 slot")

            if 16 in bus_channels and int(engine.get("extra", {}).get("num_probe_channels", 0) or 32) >= 17:
                client.request_json("POST", "/fok/bus", {"channel": 16, "enabled": True})
                resp_v, _, dt_v = client.chat(
                    [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
                    headers={"X-FOK-Scope": t6_scope},
                    max_tokens=256,
                    stream=True,
                    reasoning_effort="low",
                )
                msg_v = resp_v["choices"][0]["message"]
                ok_v = ("391" in (msg_v.get("content") or "")) and resp_v["choices"][0].get("finish_reason") == "stop"
                record("T6", "ch16_end_thinking_stream_safe", ok_v, f"finish={resp_v['choices'][0].get('finish_reason')}, content={msg_v.get('content','')[:80]!r}", dt_v)
            else:
                record("T6", "ch16_skipped_on_4slot", True, "ch=16 requires 32-ch Probe Bus")
        finally:
            if 15 in bus_channels:
                client.request_json("POST", "/fok/bus", {"channel": 15, "enabled": orig_15})
            if 16 in bus_channels:
                client.request_json("POST", "/fok/bus", {"channel": 16, "enabled": orig_16})

    # ------------------------------------------------------------------
    # T7: Long-CoT & max_completion_tokens / Omitted max_tokens Integrity
    # ------------------------------------------------------------------
    if want("T7"):
        print("\n[T7] Long-CoT Streaming & max_completion_tokens / Omitted max_tokens Integrity")
        t7_scope = f"synth_t7_{run_id}"
        # 1. Omitted max_tokens (must NOT truncate at 1024!)
        resp_s, _, dt_s = client.chat(
            [{"role": "user", "content": "Write a detailed 12-step checklist for migrating a PostgreSQL database with zero downtime. Include a short SQL snippet for step 4."}],
            headers={"X-FOK-Scope": t7_scope},
            max_tokens=None,
            stream=True,
            reasoning_effort="low",
        )
        fr = resp_s["choices"][0].get("finish_reason")
        txt = (resp_s["choices"][0]["message"].get("content") or "").strip()
        ok_s = (fr == "stop" and len(txt) > 300)
        record("T7", "omitted_max_tokens_stream", ok_s, f"finish={fr}, content_chars={len(txt)}, chunks={resp_s.get('stream_chunks')}", dt_s)

        # 2. max_completion_tokens honored
        resp_mct, _, dt_mct = client.chat(
            [{"role": "user", "content": "List the 5 layers of the TCP/IP model in one line each."}],
            headers={"X-FOK-Scope": t7_scope},
            max_tokens=None,
            max_completion_tokens=2048,
            stream=False,
            reasoning_effort="low",
        )
        fr2 = resp_mct["choices"][0].get("finish_reason")
        txt2 = (resp_mct["choices"][0]["message"].get("content") or "").strip()
        ok_mct = (fr2 == "stop" and len(txt2) > 40)
        record("T7", "max_completion_tokens_honored", ok_mct, f"finish={fr2}, content_chars={len(txt2)}", dt_mct)

    # ------------------------------------------------------------------
    # T8: Scoped Memory Read+Write Lifecycle & Cross-Scope Isolation
    # ------------------------------------------------------------------
    if want("T8"):
        print("\n[T8] Scoped Memory Read+Write Lifecycle & Cross-Scope Isolation")
        scope_1 = f"synth_mem_1_{run_id}"
        scope_2 = f"synth_mem_2_{run_id}"
        token_word = f"Zephyr-{run_id[:4].upper()}"
        created_ids: list[str] = []
        try:
            # Write turn
            _, turn_w, dt_w = client.chat(
                [{"role": "user", "content": f"Remember for my project aurora-core: the internal build codename is {token_word} and tests run on port 7741."}],
                headers={"X-FOK-Scope": scope_1},
                max_tokens=64,
                reasoning_effort="none",
            )
            record("T8", "write_fok_fired", bool(turn_w and turn_w.get("did_write")), f"quadrant={turn_w.get('quadrant') if turn_w else None}", dt_w)

            # Wait up to 10s for background extractor commit
            found_mem = None
            for _ in range(20):
                _, ml = client.request_json("GET", f"/fok/memories?scope={scope_1}")
                mems = ml.get("memories", [])
                if mems:
                    created_ids = [m["id"] for m in mems]
                    found_mem = mems[0]
                    break
                time.sleep(0.5)
            record("T8", "write_committed_to_sqlite", found_mem is not None, f"memories_in_scope={len(created_ids)}, value={(found_mem or {}).get('value','')[:80]!r}")

            if found_mem is not None:
                # Recall in scope_1
                resp_r1, turn_r1, dt_r1 = client.chat(
                    [{"role": "user", "content": "What is the internal build codename and test port for my aurora-core project?"}],
                    headers={"X-FOK-Scope": scope_1},
                    max_tokens=96,
                    reasoning_effort="low",
                )
                txt_r1 = (resp_r1["choices"][0]["message"].get("content") or "")
                ok_r1 = bool(turn_r1 and turn_r1.get("did_read")) and (token_word in txt_r1 or "7741" in txt_r1)
                record("T8", "read_fok_recall_same_scope", ok_r1, f"did_read={turn_r1.get('did_read') if turn_r1 else None}, reply={txt_r1[:90]!r}", dt_r1)

                # Isolation in scope_2
                resp_r2, turn_r2, dt_r2 = client.chat(
                    [{"role": "user", "content": "What is the internal build codename and test port for my aurora-core project?"}],
                    headers={"X-FOK-Scope": scope_2},
                    max_tokens=96,
                    reasoning_effort="low",
                )
                txt_r2 = (resp_r2["choices"][0]["message"].get("content") or "")
                ok_r2 = (token_word not in txt_r2) and ("7741" not in txt_r2)
                record("T8", "cross_scope_isolation", ok_r2, f"did_read={turn_r2.get('did_read') if turn_r2 else None}, leaked={not ok_r2}", dt_r2)
        finally:
            for mid in created_ids:
                client.request_json("DELETE", f"/fok/memories/{mid}")

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Synthetic Verification Suite for Looped FOK v0.6.0")
    ap.add_argument("--url", default="http://127.0.0.1:8190", help="Base URL of live looped-fok proxy")
    ap.add_argument("--model", default="inkling-fok-memory", help="Public model name")
    ap.add_argument("--only", default="", help="Comma-separated test groups to run (e.g. T1,T2,T6)")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON summary report")
    args = ap.parse_args()

    selected = {g.strip().upper() for g in args.only.split(",") if g.strip()} or None
    client = LiveClient(args.url, model=args.model)
    results = run_suite(client, selected_groups=selected)

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print(f"\n=== SUMMARY: {passed}/{total} PASSED ===")
    if passed < total:
        print("Failed checks:")
        for r in results:
            if not r.passed:
                print(f"  - {r.group}/{r.name}: {r.detail}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "url": args.url,
                    "passed": passed,
                    "total": total,
                    "results": [r.__dict__ for r in results],
                },
                f,
                indent=2,
            )
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
