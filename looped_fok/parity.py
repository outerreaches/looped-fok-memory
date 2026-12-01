"""
Cross-Backend Qualification & Parity Harness (`looped_fok.parity`).

Runs a deterministic, scope-isolated behavioral suite against any OpenAI-compatible
`looped_fok.proxy` endpoint (Loom on AMD ROCm, MLX on Apple Silicon, or llama.cpp on
macOS Metal / Windows CUDA) so cross-platform backends can be qualified apples-to-apples.

Always uses a fresh temporary `X-FOK-Scope: parity-<id>` and deletes it on exit so it
is safe to run against a live proxy without touching user memories.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ParityCheck:
    name: str
    passed: bool
    latency_ms: float
    detail: str
    extra: dict[str, Any] = field(default_factory=dict)


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "ignore")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "ignore")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw}
        return exc.code, body


def _chat(
    proxy_url: str,
    model: str,
    user_msg: str,
    *,
    scope: str,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    max_tokens: int = 512,
    reasoning_effort: str = "low",
    timeout: float = 180.0,
) -> tuple[int, str, str, float]:
    hdrs: dict[str, str] = {"X-FOK-Scope": scope}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        hdrs.update(extra_headers)
    t0 = time.perf_counter()
    code, obj = _http_json(
        f"{proxy_url.rstrip('/')}/v1/chat/completions",
        method="POST",
        payload={
            "model": model,
            "messages": [{"role": "user", "content": user_msg}],
            "stream": False,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        },
        headers=hdrs,
        timeout=timeout,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if code != 200:
        return code, json.dumps(obj), "", dt_ms
    msg = (obj.get("choices") or [{}])[0].get("message") or {}
    return 200, str(msg.get("content") or ""), str(msg.get("reasoning_content") or ""), dt_ms


def run_parity_suite(
    proxy_url: str,
    *,
    model: str = "inkling-fok-memory",
    api_key: str | None = None,
    check_skills: bool = False,
    max_tokens: int = 1024,
    reasoning_effort: str = "low",
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Execute the end-to-end Looped FOK parity suite in an isolated temporary scope."""
    base = proxy_url.rstrip("/")
    run_id = uuid.uuid4().hex[:8]
    scope = f"parity-{run_id}"
    other_scope = f"parity-other-{run_id}"
    auth_hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    checks: list[ParityCheck] = []
    engine_name = "unknown"

    def _stats() -> dict[str, Any]:
        code, st = _http_json(f"{base}/fok/stats", headers=auth_hdrs, timeout=15.0)
        return st if code == 200 else {}

    try:
        # 1. Deep health check
        t0 = time.perf_counter()
        code, h = _http_json(f"{base}/health?deep=1", headers=auth_hdrs, timeout=15.0)
        dt = (time.perf_counter() - t0) * 1000.0
        engine_name = str(h.get("engine_backend") or "unknown")
        ok = code == 200 and h.get("status") == "ok" and bool((h.get("upstream") or {}).get("ok"))
        checks.append(ParityCheck(
            name="health_deep",
            passed=ok,
            latency_ms=round(dt, 1),
            detail=f"http={code} status={h.get('status')} engine={engine_name} upstream_ok={(h.get('upstream') or {}).get('ok')}",
            extra={"health": h},
        ))
        if not ok:
            return {
                "run_id": run_id,
                "proxy_url": base,
                "engine": engine_name,
                "passed": False,
                "passed_count": 0,
                "total_count": len(checks),
                "checks": [asdict(c) for c in checks],
            }

        # 2. Quadrant (0,0): silent general knowledge (no sentinel/tag leak, no spurious write)
        code, content, reasoning, dt = _chat(
            base, model, "Explain the difference between TCP FIN and TCP RST in one concise sentence.",
            scope=scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
        )
        _, mems_after_00 = _http_json(f"{base}/fok/memories?scope={scope}", headers=auth_hdrs, timeout=15.0)
        n_mems_00 = len(mems_after_00.get("memories") or [])
        leaked = ("<|unused_" in content) or ("<|content_thinking|>" in content) or ("<|content_thinking|>" in reasoning)
        ok_00 = (code == 200) and bool(content.strip()) and (not leaked) and (n_mems_00 == 0)
        checks.append(ParityCheck(
            name="quadrant_00_silent",
            passed=ok_00,
            latency_ms=round(dt, 1),
            detail=f"http={code} chars={len(content)} leaked_tag={leaked} spurious_mems={n_mems_00}",
        ))

        # 3. Quadrant (0,1): durable write + persistence verification
        code, content, _, dt = _chat(
            base, model,
            "Remember for my project orbital-kestrel: it uses Rust 1.84 with DuckDB 1.2 on port 9417, and never uses Docker.",
            scope=scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
        )
        _, mems_after_01 = _http_json(f"{base}/fok/memories?scope={scope}", headers=auth_hdrs, timeout=30.0)
        stored_mems = mems_after_01.get("memories") or []
        stored_blob = json.dumps(stored_mems).lower()
        ok_01 = (code == 200) and len(stored_mems) >= 1 and ("9417" in stored_blob) and ("duckdb" in stored_blob or "kestrel" in stored_blob)
        checks.append(ParityCheck(
            name="quadrant_01_write",
            passed=ok_01,
            latency_ms=round(dt, 1),
            detail=f"http={code} stored={len(stored_mems)} has_9417={'9417' in stored_blob}",
            extra={"stored_count": len(stored_mems)},
        ))

        # 4. Quadrant (1,0): fresh-session exact recall
        code, content, _, dt = _chat(
            base, model,
            "What language, database, and port does my project orbital-kestrel use?",
            scope=scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
        )
        low = content.lower()
        hits = [tok for tok in ("rust", "duckdb", "9417") if tok in low]
        ok_10 = (code == 200) and len(hits) == 3
        checks.append(ParityCheck(
            name="quadrant_10_recall",
            passed=ok_10,
            latency_ms=round(dt, 1),
            detail=f"http={code} matched={hits}/3",
        ))

        # 5. Cross-scope isolation (disjoint scope must see 0 memories and not recall 9417)
        code, content_iso, _, dt = _chat(
            base, model,
            "What port does my project orbital-kestrel use?",
            scope=other_scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
        )
        _, other_mems = _http_json(f"{base}/fok/memories?scope={other_scope}", headers=auth_hdrs, timeout=15.0)
        ok_iso = (code == 200) and ("9417" not in content_iso) and (len(other_mems.get("memories") or []) == 0)
        checks.append(ParityCheck(
            name="scope_isolation",
            passed=ok_iso,
            latency_ms=round(dt, 1),
            detail=f"http={code} leaked_9417={'9417' in content_iso} other_scope_mems={len(other_mems.get('memories') or [])}",
        ))

        # 6. Quadrant (1,1): versioned update + fresh-session recall of mutated value
        code, _, _, dt_u = _chat(
            base, model,
            "Update my project orbital-kestrel: move its port from 9417 to 9522.",
            scope=scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
        )
        code_r2, content_r2, _, dt_r2 = _chat(
            base, model,
            "What port does my project orbital-kestrel use now?",
            scope=scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
        )
        _, mems_after_11 = _http_json(f"{base}/fok/memories?scope={scope}", headers=auth_hdrs, timeout=30.0)
        blob_11 = json.dumps(mems_after_11.get("memories") or []).lower()
        ok_11 = (code == 200) and (code_r2 == 200) and ("9522" in content_r2) and ("9522" in blob_11)
        checks.append(ParityCheck(
            name="quadrant_11_update",
            passed=ok_11,
            latency_ms=round(dt_u + dt_r2, 1),
            detail=f"http={code}/{code_r2} recall_has_9522={'9522' in content_r2} store_has_9522={'9522' in blob_11}",
        ))

        # 7. Optional Stage H Skill Routing + Hard-Negative Silence check
        if check_skills:
            st_before = _stats().get("telemetry", {}).get("skill_dispatches", {})
            rust_before = int(st_before.get("rust", 0))
            code_rs, content_rs, _, dt_rs = _chat(
                base, model,
                "Write a minimal Rust function `pub fn clamp_u8(x: i32) -> u8` with no external crates.",
                scope=other_scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
            )
            st_mid = _stats().get("telemetry", {}).get("skill_dispatches", {})
            rust_mid = int(st_mid.get("rust", 0))

            code_neg, content_neg, _, dt_neg = _chat(
                base, model,
                "Explain chemically why iron rusts when exposed to water and oxygen in one sentence.",
                scope=other_scope, api_key=api_key, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout=timeout,
            )
            st_after = _stats().get("telemetry", {}).get("skill_dispatches", {})
            rust_after = int(st_after.get("rust", 0))

            ok_sk = (
                code_rs == 200
                and code_neg == 200
                and ("fn clamp_u8" in content_rs)
                and (rust_mid == rust_before + 1)
                and (rust_after == rust_mid)
            )
            checks.append(ParityCheck(
                name="stage_h_skill_gate_and_hard_neg",
                passed=ok_sk,
                latency_ms=round(dt_rs + dt_neg, 1),
                detail=f"rust_count {rust_before}->{rust_mid}->{rust_after} has_fn={'fn clamp_u8' in content_rs}",
            ))
    finally:
        # Always clean up isolated parity scopes
        for sc in (scope, other_scope):
            try:
                _http_json(f"{base}/fok/memories?scope={sc}", method="DELETE", headers=auth_hdrs, timeout=15.0)
            except Exception:
                pass

    passed_count = sum(1 for c in checks if c.passed)
    return {
        "run_id": run_id,
        "proxy_url": base,
        "engine": engine_name,
        "passed": passed_count == len(checks) and len(checks) > 0,
        "passed_count": passed_count,
        "total_count": len(checks),
        "checks": [asdict(c) for c in checks],
    }
