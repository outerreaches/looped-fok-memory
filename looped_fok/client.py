"""
Unified Single-Model On-GPU Read+Write+Skill Looped FOK Client (`UnifiedFOKClient`).

Communicates with any `FOKBackend` (defaulting to `LoomBackend` on `127.0.0.1:8189`) using the
11-token native quadrant alphabet (`200011..200021`) plus optional Stage H skill gating (`200025..200027`):
  - No signal token  -> (Read=0, Write=0): 100% silent bit-exact reply, 0 ms extra overhead.
  - `200011..200015` -> (Read=1, Write=0): category-routed deref + Slot 0 adapter, 0 extractor calls.
  - `200016`         -> (Read=0, Write=1): Slot 0 adapter reply + post-turn `add` extractor.
  - `200017..200021` -> (Read=1, Write=1): category-routed deref + Slot 0 adapter + `update`/`delete` extractor.
  - `200025..200027` -> (Read=0, Write=0, Skill=k): capability cartridge Slot k dispatch (when `enable_skills=True`).

When `store.has_active_memories(context)` is False, automatically uses Write-Only mode
(`gate_mode = 7`, or `15` with skills enabled) for 0% Read-FOK steering perturbation.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .backends import (
    FOKBackend,
    LoomBackend,
    PF_MM,
    UNIFIED_TOKENS,
    pack_adapter_ctrl,
    pack_ctrl,
)
from .manifest import BankManifest
from .store import CATEGORY_LIST, GeneralMemoryStore, MemoryItem

NEUTRAL_SYS = "You are a helpful assistant."

EXTRACTOR_SYS = (
    "You are a precise memory-store updater for an AI assistant. "
    "Given the user's latest message, optional immediately preceding assistant summary, and the list of currently active memories, "
    "output ONLY a valid JSON array of memory operations (`add`, `update`, or `delete`) for durable project facts, architecture/stack details, "
    "safety constraints, schedules, or user preferences either stated by the user OR referenced from the immediately preceding assistant summary "
    "when the user asks to remember, learn, save, update, or delete them.\n"
    "Rules:\n"
    "- Output ONLY a JSON array — no prose, no explanation.\n"
    "- Each object MUST have keys: `op` (\"add\"|\"update\"|\"delete\"), `target_id` (existing id for update/delete, else null), "
    "`category` (one of \"project_state\", \"fact_constraint\", \"user_preference\", \"schedule_event\"), "
    "`key` (short snake_case), `value` (concise exact factual summary preserving exact versions, IPs, ports, flags, tool names), "
    "`tags` (array of 3-6 lowercase keywords).\n"
    "- For `update`: set `target_id` to the exact existing memory `id` being modified and preserve unchanged details.\n"
    "- For `delete`: set `target_id` to the exact existing memory `id` to remove.\n"
    "- If the user updated multiple existing memories in one message, emit one `update` object per memory.\n"
    "- If nothing durable should be stored, output `[]`."
)


class UnifiedFOKClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8189",
        model: str = "inkling-stage-e",
        alpha: float = 0.35,
        reader: str = "mlp",
        reasoning_effort: str = "low",
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        enable_skills: bool = False,
        *,
        backend: FOKBackend | None = None,
        manifest: BankManifest | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.enable_skills = enable_skills
        self.manifest = manifest or BankManifest.default()
        self.backend = backend or LoomBackend(
            base_url=self.base_url,
            model=self.model,
            alpha=alpha,
            reader=reader,
            scope=self.manifest.scope,
        )
        is_lin = 1 if reader == "lin" else 0
        # scope=6 (both_passes + is_prefill_last): 1-token span_last steering -> KV prefix-cache invariant!
        self.ctrl_rw = pack_ctrl(alpha, vec_id=1, gate_mode=1, scope=self.manifest.scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_write_only = pack_ctrl(0.0, vec_id=1, gate_mode=7, scope=self.manifest.scope, reader_slot=0, is_lin=is_lin)
        self.ctrl_adapter = pack_adapter_ctrl(self.manifest.memory_slot().scale, slot=self.manifest.memory_slot().slot)
        self._next_id = 1

    @staticmethod
    def _collect_sse(lines) -> tuple[str, str]:
        reasoning, content = "", ""
        for raw in lines:
            s = raw.decode("utf-8", "ignore").strip()
            if not s.startswith("data:"):
                continue
            ds = s[5:].strip()
            if ds == "[DONE]":
                break
            obj = json.loads(ds)
            ch = obj.get("choices") or []
            if not ch:
                continue
            d = ch[0].get("delta") or {}
            if d.get("reasoning_content"):
                reasoning += d["reasoning_content"]
            if d.get("content"):
                content += d["content"]
        return reasoning, content

    def _extract_and_apply(
        self,
        store: GeneralMemoryStore,
        user_text: str,
        context: dict[str, Any] | None,
        default_metadata: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        active_dump = store.query_for_write(user_text, context) if hasattr(store, "query_for_write") else store.dump_all_active(context)
        prompt = (
            f"Currently active memories:\n{json.dumps(active_dump, indent=2)}\n\n"
            f"User message:\n{user_text}\n\n"
            "Output ONLY the JSON array of memory operations:"
        )
        obj = self.backend.run_completion(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": EXTRACTOR_SYS},
                    {"role": "user", "content": prompt},
                ],
                "reasoning_effort": "none",
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 1280,
            }
        )
        raw = ((obj.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        m = re.search(r"\[.*\]", raw.strip(), flags=re.DOTALL)
        ops: list[dict[str, Any]] = []
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list):
                    ops = [x for x in parsed if isinstance(x, dict)]
            except Exception:
                ops = []

        applied: list[dict[str, Any]] = []
        active_ids = {it.item_id for it in store.active_items(context)}
        meta = dict(default_metadata or {})
        with store.batch():
            for op in ops:
                kind = str(op.get("op", "")).lower().strip()
                cat = str(op.get("category", "project_state")).strip()
                if cat not in CATEGORY_LIST:
                    cat = "project_state"
                key = str(op.get("key", "note")).strip() or "note"
                val = str(op.get("value", "")).strip()
                tags = [str(t).lower() for t in (op.get("tags") or []) if isinstance(t, str)]
                tid = op.get("target_id")

                if kind == "add" and val:
                    nid = f"m_{self._next_id:02d}"
                    self._next_id += 1
                    store.add(MemoryItem(item_id=nid, category=cat, key=key, value=val, tags=tags, metadata=meta))
                    active_ids.add(nid)
                    applied.append({"op": "add", "id": nid, "category": cat, "key": key, "value": val})
                elif kind == "update" and tid in active_ids and val:
                    nid = f"m_{self._next_id:02d}"
                    self._next_id += 1
                    store.update(tid, MemoryItem(item_id=nid, category=cat, key=key, value=val, tags=tags, metadata=meta))
                    active_ids.discard(tid)
                    active_ids.add(nid)
                    applied.append({"op": "update", "old_id": tid, "new_id": nid, "category": cat, "key": key, "value": val})
                elif kind == "delete" and tid in active_ids:
                    store.delete(tid)
                    active_ids.discard(tid)
                    applied.append({"op": "delete", "target_id": tid})
        return applied

    def chat_turn(
        self,
        store: GeneralMemoryStore,
        user_text: str,
        history: list[tuple[str, str]] | None = None,
        sys_prompt: str = NEUTRAL_SYS,
        context: dict[str, Any] | None = None,
        write_metadata: dict[str, Any] | None = None,
        auto_write: bool = True,
    ) -> dict[str, Any]:
        """Run one conversational turn with unified on-GPU Read+Write+Skill FOK gating."""
        t0 = time.perf_counter()
        turns = list(history or []) + [("user", user_text)]
        msgs = [{"role": "system", "content": sys_prompt}] + [{"role": r, "content": t} for r, t in turns]
        base_payload = {
            "model": self.model,
            "messages": msgs,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        has_mem = store.has_active_memories(context)
        probe = self.backend.probe_turn(
            base_payload,
            has_memories=has_mem,
            enable_skill_gate=self.enable_skills,
            manifest=self.manifest,
        )
        sig = probe.signal
        surfaced_ids: list[str] = []
        active_skill: str | None = sig.skill.name if sig.skill else None

        if not sig.did_read and not sig.did_write:
            if sig.skill is not None and not sig.skill_applied_in_pass:
                probe.close()
                with self.backend.open_adapter_replay(base_payload, slot=sig.skill.slot, scale=sig.skill.scale) as resp_sk:
                    _, content = self._collect_sse(resp_sk)
                signal_ms = sig.latency_ms
            else:
                try:
                    def _all():
                        yield from probe.prebuffered_sse
                        yield from probe.stream
                    _, content = self._collect_sse(_all())
                finally:
                    probe.close()
                signal_ms = 0.0
        else:
            probe.close()
            signal_ms = sig.latency_ms
            mem_slot = self.manifest.memory_slot()
            if sig.did_read:
                qres = store.query_by_category(sig.routed_category or "project_state", user_text, context)
                surfaced_ids = [m["id"] for m in qres["memories"]]
                fok_prefill = (
                    f"<|message_model|><|content_thinking|>\n"
                    f"[Relevant user memories inserted: {json.dumps(qres)}]\n"
                    "Use these memories where relevant, think briefly, and answer the user directly.\n"
                )
            else:
                fok_prefill = (
                    "<|message_model|><|content_thinking|>\n"
                    "[Persistent memory note: durable facts from this turn are being saved automatically.]\n"
                    "Acknowledge concisely without claiming you lack persistent memory.\n"
                )
            with self.backend.open_adapter_replay(
                base_payload,
                slot=mem_slot.slot,
                scale=mem_slot.scale,
                fok_prefill=fok_prefill,
            ) as resp2:
                _, content = self._collect_sse(resp2)
            content = re.sub(r"\s*<memory_op>.*?</memory_op>\s*", "", content, flags=re.DOTALL).strip()

        applied_ops: list[dict[str, Any]] = []
        if sig.did_write and auto_write:
            applied_ops = self._extract_and_apply(store, user_text, context, write_metadata)

        return {
            "content": content,
            "did_read": sig.did_read,
            "did_write": sig.did_write,
            "routed_category": sig.routed_category,
            "skill": active_skill,
            "sig_tok": sig.raw_token,
            "signal_ms": round(signal_ms, 1),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "surfaced_ids": surfaced_ids,
            "applied_ops": applied_ops,
        }
