#!/usr/bin/env python3
"""
Optional Stdio MCP Server for Explicit Model-Driven Cartridge Control
(`looped_fok.mcp_cartridges`).

Zero third-party dependencies (pure Python stdlib JSON-RPC 2.0 over stdio).
Register optionally in any MCP-capable harness (`dsh-web`, Claude Code, OpenCode,
Codex) to give the model conscious multi-phase control over its 16-slot capability
cartridge bank while keeping subconscious Pass-0 autopilot as the default:

  python3 -m looped_fok.mcp_cartridges --url http://127.0.0.1:8190 [--session default]

Exposed MCP tool:
  - `cartridge_control`:
      action = "list" | "status" | "pin" | "layer" | "release" | "mount_ref" | "unmount_ref" | "bus_status"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "looped-fok-cartridges", "version": "0.6.0"}

TOOL_SCHEMA: dict[str, Any] = {
    "name": "cartridge_control",
    "description": (
        "Optional explicit control over Looped-FOK capability cartridges (16-slot GPU bank "
        "+ read-only reference cartridges + Metacognitive Probe Bus). Autopilot routing is "
        "active by default; use this tool when you want to inspect available cartridges, "
        "pin or layer two cartridges (e.g., domain + style) for a multi-step phase, mount "
        "a reference cartridge, or release back to autopilot."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "status", "pin", "layer", "release", "mount_ref", "unmount_ref", "bus_status"],
                "description": "Operation to perform.",
            },
            "session_id": {
                "type": "string",
                "description": "Session identifier for per-session pin/layer/release (defaults to server session).",
            },
            "name": {
                "type": "string",
                "description": "Primary cartridge name (for pin, layer, mount_ref, unmount_ref).",
            },
            "layer_with": {
                "type": "string",
                "description": "Optional second cartridge name to run in parallel additive layering (e.g., 'humanwrite-v2').",
            },
            "scale": {
                "type": "number",
                "description": "Optional scale override for primary cartridge (0.1..1.5).",
            },
            "layer_scale": {
                "type": "number",
                "description": "Optional scale override for second layered cartridge (0.1..1.5).",
            },
            "ttl_seconds": {
                "type": "number",
                "description": "Optional TTL in seconds for session pin (default 3600).",
            },
        },
        "required": ["action"],
    },
}


class CartridgeMCPClient:
    """Thin HTTP client talking to a live `looped-fok` proxy."""

    def __init__(self, base_url: str, *, api_key: str = "", default_session: str = "default") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.default_session = default_session.strip() or "default"

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                raw = resp.read().decode("utf-8", "ignore")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", "ignore")
            raise RuntimeError(f"Proxy HTTP {exc.code}: {err_body[:300]}") from exc

    def call_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        sid = str(args.get("session_id") or self.default_session).strip() or self.default_session

        if action == "list":
            snap = self._req("GET", "/fok/cartridges")
            # Compact, token-friendly view for LLM context
            slots = [
                {
                    "slot": s.get("slot"),
                    "name": s.get("name"),
                    "scale": s.get("scale"),
                    "description": s.get("description", ""),
                }
                for s in (snap.get("active_slots") or [])
            ]
            refs = [
                {"name": r.get("name"), "cards": r.get("cards"), "has_ref_gate": r.get("has_ref_gate")}
                for r in (snap.get("mounted_references") or [])
            ]
            shelf = [
                {
                    "name": c.get("name"),
                    "kind": c.get("kind"),
                    "gpu_slot": c.get("gpu_slot"),
                    "ref_mounted": c.get("ref_mounted"),
                    "description": c.get("description", ""),
                }
                for c in (snap.get("shelf") or [])
            ]
            return {"active_slots": slots, "mounted_references": refs, "shelf": shelf, "max_slots": snap.get("max_slots")}

        if action == "status":
            q = urllib.parse.urlencode({"session": sid})
            return self._req("GET", f"/fok/session/cartridges?{q}")

        if action == "bus_status":
            return self._req("GET", "/fok/bus")

        if action in ("pin", "layer"):
            name = str(args.get("name") or "").strip()
            if not name:
                raise ValueError("`name` is required for pin/layer")
            payload: dict[str, Any] = {
                "action": action,
                "session_id": sid,
                "name": name,
            }
            if args.get("layer_with"):
                payload["layer_with"] = str(args["layer_with"]).strip()
            if args.get("scale") is not None:
                payload["scale"] = float(args["scale"])
            if args.get("layer_scale") is not None:
                payload["layer_scale"] = float(args["layer_scale"])
            if args.get("ttl_seconds") is not None:
                payload["ttl_seconds"] = float(args["ttl_seconds"])
            return self._req("POST", "/fok/session/cartridges", payload)

        if action == "release":
            return self._req("POST", "/fok/session/cartridges", {"action": "release", "session_id": sid})

        if action == "mount_ref":
            name = str(args.get("name") or "").strip()
            if not name:
                raise ValueError("`name` is required for mount_ref")
            return self._req("POST", "/fok/cartridges/mount", {"name": name})

        if action == "unmount_ref":
            name = str(args.get("name") or "").strip()
            if not name:
                raise ValueError("`name` is required for unmount_ref")
            return self._req("POST", "/fok/cartridges/unmount", {"name": name})

        raise ValueError(f"Unsupported action: {action!r}")


def handle_jsonrpc_request(req: dict[str, Any], client: CartridgeMCPClient) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no id and expect no reply
    if req_id is None and method in ("notifications/initialized", "notifications/cancelled"):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [TOOL_SCHEMA]}
        elif method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            if tname != "cartridge_control":
                raise ValueError(f"Unknown tool: {tname!r}")
            out = client.call_tool(targs)
            result = {
                "content": [{"type": "text", "text": json.dumps(out, indent=2, ensure_ascii=False)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": str(exc)},
        }


def serve_stdio(client: CartridgeMCPClient) -> None:
    """Run JSON-RPC 2.0 MCP server loop over stdin/stdout (newline-delimited JSON)."""
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        try:
            msg = json.loads(s)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        else:
            resp = handle_jsonrpc_request(msg, client)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Looped-FOK optional stdio MCP server for cartridge_control.")
    ap.add_argument("--url", default=os.environ.get("LOOPED_FOK_URL", "http://127.0.0.1:8190"))
    ap.add_argument("--api-key", default=os.environ.get("LOOPED_FOK_API_KEY", ""))
    ap.add_argument("--session", default=os.environ.get("LOOPED_FOK_SESSION", "default"))
    args = ap.parse_args(argv)
    client = CartridgeMCPClient(args.url, api_key=args.api_key, default_session=args.session)
    serve_stdio(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
