#!/usr/bin/env python3
"""
Unified Command-Line Interface for `looped-fok-memory` (`looped-fok`).

Subcommands:
  looped-fok serve      - Launch the OpenAI-compatible Looped FOK proxy
  looped-fok mem        - Inspect, search, add, update, delete, history, export, import memories
  looped-fok bank       - Inspect or SHA-256 verify a bank manifest or GGUF sidecar
  looped-fok cartridges - Pack, verify, list, mount, or live hot-swap .fokpkg v2 cartridges
  looped-fok doctor     - Check live proxy + backend + cartridge readiness, stats, and checksums
  looped-fok parity     - Run the cross-backend qualification & parity test suite
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .cartridges import VALID_KINDS, build_fokpkg_v2, verify_fokpkg_v2
from .manifest import BankManifest, sha256_file
from .parity import run_parity_suite
from .proxy import build_proxy_parser, run_proxy_from_args
from .sqlite_store import SQLiteMemoryStore
from .store import CATEGORY_LIST, GeneralMemoryStore, MemoryItem, ScopePolicyFilter

DEFAULT_STORE = str(Path.home() / ".local/share/looped-fok/memories.db")


def _open_local_store(store_path: str | Path) -> SQLiteMemoryStore | GeneralMemoryStore:
    p = Path(store_path).expanduser()
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return SQLiteMemoryStore(p, policy=ScopePolicyFilter())
    return GeneralMemoryStore(policy=ScopePolicyFilter(), persist_path=p)


def _api_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    scope: str | None = None,
    tenant: str | None = None,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    hdrs: dict[str, str] = {"Accept": "application/json"}
    if scope:
        hdrs["X-FOK-Scope"] = scope
    if tenant:
        hdrs["X-FOK-Tenant"] = tenant
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", data=data, headers=hdrs, method=method)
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


def _cmd_mem(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("LOOPED_FOK_API_KEY")
    act = args.mem_cmd

    # Remote proxy mode when --url is provided (for list/add/update/delete/history)
    if args.url and act in ("list", "add", "update", "delete", "history"):
        if act == "list":
            q = f"?scope={args.scope}" if args.scope else "?all=1"
            code, obj = _api_request(args.url, f"/fok/memories{q}", scope=args.scope, tenant=args.tenant, api_key=api_key)
        elif act == "add":
            code, obj = _api_request(
                args.url, "/fok/memories", method="POST",
                payload={"category": args.category, "key": args.key, "value": args.value, "tags": args.tags or []},
                scope=args.scope, tenant=args.tenant, api_key=api_key,
            )
        elif act == "update":
            body: dict[str, Any] = {"value": args.value}
            if args.category:
                body["category"] = args.category
            if args.key:
                body["key"] = args.key
            if args.tags is not None:
                body["tags"] = args.tags
            code, obj = _api_request(
                args.url, f"/fok/memories/{args.item_id}", method="PATCH",
                payload=body, scope=args.scope, tenant=args.tenant, api_key=api_key,
            )
        elif act == "delete":
            code, obj = _api_request(
                args.url, f"/fok/memories/{args.item_id}", method="DELETE",
                scope=args.scope, tenant=args.tenant, api_key=api_key,
            )
        else:  # history
            code, obj = _api_request(args.url, f"/fok/memories/{args.item_id}/history", api_key=api_key)
        print(json.dumps(obj, indent=2, ensure_ascii=False))
        return 0 if code < 400 else 1

    store = _open_local_store(args.store)
    try:
        ctx = None
        if args.scope or args.tenant:
            ctx = {}
            if args.scope:
                ctx["allowed_scopes"] = [args.scope, "global"]
            if args.tenant:
                ctx["tenant_id"] = args.tenant

        if act == "list":
            items = store.active_items(ctx) if ctx is not None else store.all_active_unfiltered()
            out = [
                {
                    "id": it.item_id,
                    "version": it.version,
                    "category": it.category,
                    "key": it.key,
                    "value": it.value,
                    "tags": it.tags,
                    "scope": it.metadata.get("scope", "default"),
                    "tenant_id": it.metadata.get("tenant_id", "default"),
                }
                for it in items
            ]
            print(json.dumps({"count": len(out), "memories": out}, indent=2, ensure_ascii=False))
            return 0

        if act == "search":
            items = store.search(args.query, context=ctx, top_k=args.top_k)
            out = [
                {"id": it.item_id, "category": it.category, "key": it.key, "value": it.value, "scope": it.metadata.get("scope", "default")}
                for it in items
            ]
            print(json.dumps({"query": args.query, "count": len(out), "memories": out}, indent=2, ensure_ascii=False))
            return 0

        if act == "add":
            mx = store.max_numeric_id() if hasattr(store, "max_numeric_id") else len(store.all_active_unfiltered())
            nid = args.item_id or f"m_{mx + 1:02d}"
            meta = {"tenant_id": args.tenant or "default", "scope": args.scope or "default"}
            item = MemoryItem(nid, args.category, args.key, args.value, list(args.tags or []), meta)
            store.add(item)
            print(json.dumps({"added": nid, "key": args.key, "scope": meta["scope"]}, indent=2))
            return 0

        if act == "update":
            existing = store.get(args.item_id)
            if existing is None:
                print(json.dumps({"error": f"unknown memory {args.item_id}"}), file=sys.stderr)
                return 1
            mx = store.max_numeric_id() if hasattr(store, "max_numeric_id") else len(store.all_active_unfiltered())
            nid = f"m_{mx + 1:02d}"
            new_it = MemoryItem(
                nid,
                args.category or existing.category,
                args.key or existing.key,
                args.value,
                list(args.tags) if args.tags is not None else list(existing.tags),
                dict(existing.metadata),
            )
            store.update(args.item_id, new_it)
            print(json.dumps({"updated": args.item_id, "new_id": nid, "version": existing.version + 1}, indent=2))
            return 0

        if act == "delete":
            store.delete(args.item_id)
            print(json.dumps({"deleted": args.item_id}, indent=2))
            return 0

        if act == "history":
            hist = store.history(args.item_id)
            print(json.dumps({
                "target": args.item_id,
                "history": [
                    {"id": it.item_id, "version": it.version, "status": it.status, "supersedes": it.supersedes, "key": it.key, "value": it.value}
                    for it in hist
                ],
            }, indent=2, ensure_ascii=False))
            return 0

        if act == "export":
            n = store.export_jsonl(args.out, context=ctx, include_inactive=args.include_inactive)
            print(json.dumps({"exported": n, "path": str(Path(args.out).resolve())}, indent=2))
            return 0

        if act == "import":
            n = store.import_jsonl(args.src)
            print(json.dumps({"imported": n, "store": str(Path(args.store).expanduser())}, indent=2))
            return 0
    finally:
        if hasattr(store, "checkpoint"):
            store.checkpoint()
        if hasattr(store, "close"):
            store.close()
    return 1


def _cmd_bank(args: argparse.Namespace) -> int:
    p = Path(args.path).expanduser()
    if args.bank_cmd == "verify":
        manifest = BankManifest.from_file(p)
        res = manifest.verify_artifacts(base_dir=p.parent)
        print(json.dumps({"manifest": manifest.name, "verified": res}, indent=2))
        return 0

    # inspect
    if p.suffix.lower() == ".gguf":
        info: dict[str, Any] = {
            "path": str(p.resolve()),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        try:
            import gguf
            r = gguf.GGUFReader(str(p))
            info["tensors"] = [
                {"name": t.name, "shape": [int(x) for x in t.shape], "type": str(t.tensor_type)}
                for t in r.tensors
            ]
        except ImportError:
            info["note"] = "Install optional `gguf` extra (`pip install 'looped-fok-memory[train]'`) to list tensor shapes."
        print(json.dumps(info, indent=2))
        return 0

    manifest = BankManifest.from_file(p)
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("LOOPED_FOK_API_KEY")
    checks: list[dict[str, Any]] = []
    all_ok = True

    if args.bank_manifest:
        try:
            mp = Path(args.bank_manifest).expanduser()
            m = BankManifest.from_file(mp)
            v = m.verify_artifacts(base_dir=mp.parent)
            checks.append({"check": "manifest_artifacts", "ok": True, "detail": f"{len(v)} artifact(s) verified"})
        except Exception as exc:
            all_ok = False
            checks.append({"check": "manifest_artifacts", "ok": False, "detail": str(exc)})

    for name, path in (
        ("proxy_health_deep", "/health?deep=1"),
        ("models", "/v1/models"),
        ("stats", "/fok/stats"),
        ("cartridges", "/fok/cartridges"),
    ):
        try:
            code, obj = _api_request(args.url, path, api_key=api_key, timeout=10.0)
            if name == "cartridges":
                shelf = obj.get("shelf") or []
                invalid = [c.get("name") for c in shelf if not c.get("verified", True)]
                swap_err = obj.get("last_swap_error")
                ok = code == 200 and not invalid and swap_err is None
                summary: Any = {
                    "enable_skills": obj.get("enable_skills"),
                    "pinned_skill": obj.get("pinned_skill"),
                    "active_slots": [
                        {"slot": s.get("slot"), "name": s.get("name"), "scale": s.get("scale")}
                        for s in (obj.get("active_slots") or [])
                    ],
                    "mounted_references": [r.get("name") for r in (obj.get("mounted_references") or [])],
                    "shelf_count": len(shelf),
                    "invalid_bundles": invalid,
                    "last_swap_error": swap_err,
                    "bank_audit_reconciled": len((obj.get("bank_audit") or {}).get("reconciled") or []),
                }
            else:
                ok = code == 200 and (name != "proxy_health_deep" or obj.get("status") == "ok")
                summary = obj if name != "stats" else obj.get("telemetry")
            if not ok:
                all_ok = False
            checks.append({"check": name, "ok": ok, "http": code, "summary": summary})
        except Exception as exc:
            all_ok = False
            checks.append({"check": name, "ok": False, "detail": str(exc)})

    print(json.dumps({"ok": all_ok, "url": args.url, "checks": checks}, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


def _cmd_parity(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("LOOPED_FOK_API_KEY")
    report = run_parity_suite(
        args.url,
        model=args.model,
        api_key=api_key,
        check_skills=args.enable_skills,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        timeout=args.timeout,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Looped FOK Parity Suite [{report['engine']}] ({report['passed_count']}/{report['total_count']} PASS)")
    for c in report["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['name']:30s} {c['latency_ms']:7.1f} ms  {c['detail']}")
    return 0 if report["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="looped-fok", description="Looped FOK Memory & Capability Cartridge CLI")
    sub = root.add_subparsers(dest="cmd", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Run the OpenAI-compatible Looped FOK proxy")
    build_proxy_parser(p_serve)

    # mem
    p_mem = sub.add_parser("mem", help="Manage persistent FOK memories (local store or live proxy)")
    p_mem.add_argument("--store", default=DEFAULT_STORE, help="Local SQLite (.db) or JSON store path")
    p_mem.add_argument("--url", default=None, help="Optional live proxy URL (e.g. http://127.0.0.1:8190)")
    p_mem.add_argument("--scope", default=None, help="Scope filter / target scope")
    p_mem.add_argument("--tenant", default=None, help="Tenant filter / target tenant")
    p_mem.add_argument("--api-key", default=None, help="Bearer token for live proxy")
    msub = p_mem.add_subparsers(dest="mem_cmd", required=True)

    msub.add_parser("list", help="List active memories")
    p_ms = msub.add_parser("search", help="Search active memories (FTS5 BM25 on SQLite)")
    p_ms.add_argument("query")
    p_ms.add_argument("--top-k", type=int, default=12)

    p_ma = msub.add_parser("add", help="Add a durable memory")
    p_ma.add_argument("--category", choices=CATEGORY_LIST, default="project_state")
    p_ma.add_argument("--key", required=True)
    p_ma.add_argument("--value", required=True)
    p_ma.add_argument("--tags", nargs="*", default=[])
    p_ma.add_argument("--id", dest="item_id", default=None)

    p_mu = msub.add_parser("update", help="Versioned update of an active memory")
    p_mu.add_argument("item_id")
    p_mu.add_argument("--value", required=True)
    p_mu.add_argument("--category", choices=CATEGORY_LIST, default=None)
    p_mu.add_argument("--key", default=None)
    p_mu.add_argument("--tags", nargs="*", default=None)

    p_md = msub.add_parser("delete", help="Delete (tombstone) a memory")
    p_md.add_argument("item_id")

    p_mh = msub.add_parser("history", help="Show version lineage for an item_id or key")
    p_mh.add_argument("item_id")

    p_me = msub.add_parser("export", help="Export memories to portable JSONL")
    p_me.add_argument("out")
    p_me.add_argument("--include-inactive", action="store_true")

    p_mi = msub.add_parser("import", help="Import memories from portable JSONL")
    p_mi.add_argument("src")

    # bank
    p_bank = sub.add_parser("bank", help="Inspect or verify a bank manifest or GGUF sidecar")
    bsub = p_bank.add_subparsers(dest="bank_cmd", required=True)
    p_bi = bsub.add_parser("inspect", help="Inspect manifest JSON/TOML or GGUF sidecar")
    p_bi.add_argument("path")
    p_bv = bsub.add_parser("verify", help="Verify all sidecar SHA-256 checksums declared in a manifest")
    p_bv.add_argument("path")

    # cartridges
    p_cart = sub.add_parser("cartridges", help="Build, verify, list, mount, or live hot-swap .fokpkg v2 cartridges")
    p_cart.add_argument("--url", default="http://127.0.0.1:8190", help="Live proxy URL")
    p_cart.add_argument("--api-key", default=None)
    csub = p_cart.add_subparsers(dest="cart_cmd", required=True)
    csub.add_parser("list", help="List live GPU slots and .fokpkg shelf from running proxy")
    csub.add_parser("rescan", help="Rescan proxy cartridge shelf directory")

    p_cp = csub.add_parser("pack", help="Pack a verified .fokpkg v2 bundle")
    p_cp.add_argument("--out", required=True, help="Output .fokpkg path")
    p_cp.add_argument("--name", required=True)
    p_cp.add_argument("--scope", required=True)
    p_cp.add_argument("--kind", choices=VALID_KINDS, required=True)
    p_cp.add_argument("--description", default="")
    p_cp.add_argument("--version", default="1.0.0")
    p_cp.add_argument("--scale", type=float, default=0.8)
    p_cp.add_argument("--memories-db", default=None)
    p_cp.add_argument("--adapter-gguf", default=None)
    p_cp.add_argument("--router-probe", default=None)

    p_cv = csub.add_parser("verify", help="Verify SHA-256 checksums of a .fokpkg v2 bundle")
    p_cv.add_argument("path")

    p_cm = csub.add_parser("mount", help="Hot-mount a reference cartridge or live hot-swap an adapter into GPU slot 1..3")
    p_cm.add_argument("name")
    p_cm.add_argument("--slot", type=int, default=None, help="Target GPU slot (1..3 on Loom, 1..31 on MLX)")
    p_cm.add_argument("--scale", type=float, default=None, help="Override Post-Coda scale (0.0..1.15)")

    p_cu = csub.add_parser("unmount", help="Unmount a reference cartridge")
    p_cu.add_argument("name")

    p_cc = csub.add_parser("config", help="Update live skills armed state, pinned skill, or slot scale")
    p_cc.add_argument("--enable-skills", choices=["true", "false"], default=None)
    p_cc.add_argument("--pin", default=None, help="auto | off | <slot_name>")
    p_cc.add_argument("--slot", type=int, default=None)
    p_cc.add_argument("--scale", type=float, default=None)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check proxy, upstream backend health, stats, and optional manifest checksums")
    p_doc.add_argument("--url", default="http://127.0.0.1:8190")
    p_doc.add_argument("--api-key", default=None)
    p_doc.add_argument("--bank-manifest", default=None)

    # parity
    p_par = sub.add_parser("parity", help="Run cross-backend qualification & parity checks in an isolated scope")
    p_par.add_argument("--url", default="http://127.0.0.1:8190")
    p_par.add_argument("--model", default="inkling-fok-memory")
    p_par.add_argument("--api-key", default=None)
    p_par.add_argument("--enable-skills", action="store_true", help="Also verify Stage H Rust skill routing + iron-corrosion hard negative")
    p_par.add_argument("--max-tokens", type=int, default=1024)
    p_par.add_argument("--reasoning-effort", default="low")
    p_par.add_argument("--timeout", type=float, default=180.0)
    p_par.add_argument("--json-out", default=None)

    return root


def _cmd_cartridges(args: argparse.Namespace) -> int:
    act = args.cart_cmd
    api_key = args.api_key or os.environ.get("LOOPED_FOK_API_KEY")
    if act == "pack":
        man = build_fokpkg_v2(
            args.out,
            name=args.name,
            scope=args.scope,
            kind=args.kind,
            description=args.description,
            version=args.version,
            recommended_scale=args.scale,
            memories_db=args.memories_db,
            adapter_gguf=args.adapter_gguf,
            router_probe_npz=args.router_probe,
        )
        print(json.dumps({"packed": str(args.out), "manifest": man}, indent=2))
        return 0
    if act == "verify":
        ok, msg, man = verify_fokpkg_v2(args.path)
        print(json.dumps({"ok": ok, "message": msg, "manifest": man}, indent=2))
        return 0 if ok else 1
    if act == "list":
        code, obj = _api_request(args.url, "/fok/cartridges", api_key=api_key)
    elif act == "rescan":
        code, obj = _api_request(args.url, "/fok/cartridges/rescan", method="POST", api_key=api_key)
    elif act == "mount":
        body: dict[str, Any] = {"name": args.name}
        if args.slot is not None:
            body["slot"] = args.slot
        if args.scale is not None:
            body["scale"] = args.scale
        code, obj = _api_request(
            args.url, "/fok/cartridges/mount", method="POST", payload=body, api_key=api_key, timeout=60.0
        )
    elif act == "unmount":
        code, obj = _api_request(args.url, "/fok/cartridges/unmount", method="POST", payload={"name": args.name}, api_key=api_key)
    elif act == "config":
        body = {}
        if args.enable_skills is not None:
            body["enable_skills"] = args.enable_skills == "true"
        if args.pin is not None:
            body["pinned_skill"] = args.pin
        if args.slot is not None and args.scale is not None:
            body["slot_scales"] = {str(args.slot): args.scale}
        code, obj = _api_request(args.url, "/fok/cartridges/config", method="PATCH", payload=body, api_key=api_key)
    else:
        return 2
    print(json.dumps(obj, indent=2, ensure_ascii=False))
    return 0 if code < 400 else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        run_proxy_from_args(args)
        return 0
    if args.cmd == "mem":
        return _cmd_mem(args)
    if args.cmd == "bank":
        return _cmd_bank(args)
    if args.cmd == "cartridges":
        return _cmd_cartridges(args)
    if args.cmd == "doctor":
        return _cmd_doctor(args)
    if args.cmd == "parity":
        return _cmd_parity(args)
    parser.error(f"Unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
