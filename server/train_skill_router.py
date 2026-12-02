#!/usr/bin/env python3
"""
Train an Agent-Agnostic Pass-0 Linear Skill Router (`[l_out-11; l_out-17]`, 4608-d)
against a running Loom 0.3.0 Pass-0 tap server (`inkling-fok-tap`).

Implements the Agent-Agnostic 4-Regime Pass-0 Router Standard:
  - E0_BARE:      Direct raw user prompts (with & without `<|content_thinking|>`).
  - E1_SHORT:     Generic short assistant system prompt + user prompt.
  - E2_TOOLS:     Generic coding-agent system prompt + JSON tool schemas +
                  workspace instructions (folded into `<|message_system|>` ahead
                  of the human prompt — zero harness-specific strings).
  - E3_MULTITURN: Multi-turn follow-ups (both bare and tool-agent enveloped).

And Cross-Slot Negative-Margin Calibration:
  - Applies a strictly monotonic positive affine calibration `(gamma, delta)` to
    each skill probe using out-of-fold (OOF) logits so every independently
    trained `.fokpkg` cartridge shares the same scale:
      * hardest OOF negative logit <= `--neg-margin` (default -1.5)
      * median OOF positive logit  ~= `--pos-median` (default +4.0)
    This prevents hot-bias spillover when arbitrary cartridges are hot-swapped
    into the 3-slot GPU bank.

Input dataset JSON schema:
{
  "skills": ["rust", "threejs", "z3"],
  "positives": {
    "rust": ["Write a Rust function...", ...],
    "threejs": ["Build a Three.js scene...", ...],
    "z3": ["Use Python z3.Solver()...", ...]
  },
  "negatives": ["Explain how rust forms on iron...", ...],
  "multiturn": [
    {"class": 1, "u1": "...", "a1": "...", "u2": "Now add unit tests."},
    {"class": 0, "u1": "...", "a1": "...", "u2": "Unrelated: capital of France?"}
  ]
}

Outputs:
  - `--out` (default `joint_skill_router.npz`): `W (3, 4608) float32`, `b (3,) float32`,
    `names`, plus `w`/`b_scalar` when `len(skills) == 1`.
  - Optional `--export-probes-dir <dir>`: per-skill `<skill>_router_probe.npz`
    containing `w (4608,) float32` and `b (1,) float32` ready for `.fokpkg` v2 bundles.
"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

GENERIC_SHORT_SYSTEM = "You are a helpful AI assistant."

# Strictly agent-agnostic generic coding-agent system envelope (no client/harness names).
GENERIC_TOOL_AGENT_SYSTEM = (
    "You are an autonomous software engineering assistant operating inside a local workspace.\n"
    "Inspect files before editing, keep changes minimal and verified, and explain decisions concisely.\n\n"
    "Available tools:\n"
    "1. read_file(path: string, start_line?: integer, end_line?: integer) -> Read file contents.\n"
    "2. write_file(path: string, content: string) -> Create or overwrite a file.\n"
    "3. edit_file(path: string, target: string, replacement: string) -> Apply a targeted edit.\n"
    "4. run_command(command: string, cwd?: string) -> Execute a shell command and return stdout/stderr.\n"
    "5. search_files(pattern: string, path?: string) -> Search workspace files with ripgrep.\n"
    "6. list_directory(path: string) -> List directory entries.\n\n"
    "Workspace guidelines:\n"
    "- Follow existing code style and run unit tests before concluding.\n"
    "- Never hardcode secrets or overwrite unrelated files.\n"
    "- Working directory: /workspace/project (Linux x86_64, git repo clean)."
)

GENERIC_TOOL_AGENT_CONCISE_SYSTEM = (
    "You are a technical assistant with workspace tool access "
    "(read_file, edit_file, run_command, search_files).\n"
    "Repository instructions: keep patches atomic, run tests, and cite exact file paths.\n"
    "Runtime context: workspace=/workspace/app, shell=/bin/bash, approval_policy=on-request."
)

VALID_REGIMES = ("E0", "E1", "E2")


def render_variants(user_text: str, regimes: Iterable[str] = VALID_REGIMES) -> list[str]:
    """Render agent-agnostic prompt envelopes across requested regimes (E0, E1, E2)."""
    selected = [r.strip().upper() for r in regimes if r.strip()]
    out: list[str] = []
    if "E0" in selected:
        bare = f"<|message_user|><|content_text|>{user_text}<|end_message|><|message_model|>"
        out.append(bare + "<|content_thinking|>")
        out.append(bare)
    if "E1" in selected:
        out.append(
            f"<|message_system|><|content_text|>{GENERIC_SHORT_SYSTEM}<|end_message|>"
            f"<|message_user|><|content_text|>{user_text}<|end_message|>"
            "<|message_model|><|content_thinking|>"
        )
    if "E2" in selected:
        out.append(
            f"<|message_system|><|content_text|>{GENERIC_TOOL_AGENT_SYSTEM}<|end_message|>"
            f"<|message_user|><|content_text|>{user_text}<|end_message|>"
            "<|message_model|><|content_thinking|>"
        )
        out.append(
            f"<|message_system|><|content_text|>{GENERIC_TOOL_AGENT_CONCISE_SYSTEM}<|end_message|>"
            f"<|message_user|><|content_text|>{user_text}<|end_message|>"
            "<|message_model|><|content_thinking|>"
        )
    if not out:
        raise ValueError(f"No valid regimes selected from {selected!r}; expected subset of {VALID_REGIMES}")
    return out


def render_multiturn_variants(
    u1: str,
    a1: str,
    u2: str,
    include_tools_envelope: bool = True,
) -> list[str]:
    """Render E3 multi-turn follow-ups under both bare and generic tool-agent envelopes."""
    base = (
        f"<|message_user|><|content_text|>{u1}<|end_message|>"
        f"<|message_model|><|content_text|>{a1}<|end_message|>"
        f"<|message_user|><|content_text|>{u2}<|end_message|>"
        "<|message_model|>"
    )
    variants = [base + "<|content_thinking|>", base]
    if include_tools_envelope:
        variants.append(
            f"<|message_system|><|content_text|>{GENERIC_TOOL_AGENT_CONCISE_SYSTEM}<|end_message|>"
            + base
            + "<|content_thinking|>"
        )
    return variants


def check_prompt_diversity(prompts: list[str], *, max_prefix_share: float = 0.55) -> tuple[bool, str]:
    """Detect repetitive leading-prefix bias (e.g., all positives starting with 'Spark:')."""
    cleaned = [p.strip() for p in prompts if p and p.strip()]
    if len(cleaned) < 4:
        return True, f"ok ({len(cleaned)} prompts)"
    first_tokens = [p.split()[0].lower() for p in cleaned if p.split()]
    top_tok, top_count = Counter(first_tokens).most_common(1)[0]
    share = top_count / len(first_tokens)
    if share > max_prefix_share:
        return (
            False,
            f"{top_count}/{len(first_tokens)} ({share * 100:.0f}%) positives start with {top_tok!r}; "
            "diversify across >= 4 natural phrasings (imperative, conversational, rewrite, project-contextual).",
        )
    return True, f"ok (max leading token {top_tok!r} = {share * 100:.0f}%)"


def calibrate_probe_margin(
    w_raw: np.ndarray,
    b_raw: float,
    oof_logits: np.ndarray,
    y_bin: np.ndarray,
    *,
    target_neg_margin: float = -1.5,
    target_pos_median: float = 4.0,
    neg_quantile: float = 1.0,
    min_scale: float = 0.2,
    max_scale: float = 5.0,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Apply a positive affine calibration so cross-slot hot-swapped probes share one logit scale.

    Preserves ROC AUC exactly (gamma > 0) while aligning:
      - OOF negative reference quantile (default 1.0 = max hard negative) -> target_neg_margin (<= -1.0)
      - OOF positive median -> target_pos_median (default +4.0)
    """
    oof = np.asarray(oof_logits, dtype=np.float64)
    yb = np.asarray(y_bin, dtype=np.int32)
    pos = oof[yb == 1]
    neg = oof[yb == 0]
    if pos.size == 0 or neg.size == 0:
        return np.asarray(w_raw, dtype=np.float32), float(b_raw), {"gamma": 1.0, "delta": 0.0}

    neg_ref = float(np.quantile(neg, np.clip(neg_quantile, 0.5, 1.0)))
    pos_med = float(np.median(pos))
    span = pos_med - neg_ref

    if span > 1e-4 and target_pos_median > target_neg_margin:
        gamma = float(np.clip((target_pos_median - target_neg_margin) / span, min_scale, max_scale))
        delta = float(target_neg_margin - gamma * neg_ref)
    else:
        # Non-separable fallback: only shift bias downward if negatives exceed target_neg_margin.
        gamma = 1.0
        delta = float(min(0.0, target_neg_margin - neg_ref))

    w_cal = (np.asarray(w_raw, dtype=np.float32) * gamma).astype(np.float32)
    b_cal = float(gamma * float(b_raw) + delta)
    cal_oof = gamma * oof + delta
    meta = {
        "gamma": round(gamma, 6),
        "delta": round(delta, 6),
        "raw_neg_ref": round(neg_ref, 4),
        "raw_pos_med": round(pos_med, 4),
        "cal_neg_max": round(float(np.max(cal_oof[yb == 0])), 4),
        "cal_pos_med": round(float(np.median(cal_oof[yb == 1])), 4),
        "cal_fp": int(((cal_oof > 0.0) & (yb == 0)).sum()),
        "cal_tp": int(((cal_oof > 0.0) & (yb == 1)).sum()),
    }
    return w_cal, b_cal, meta


def tap_p0(tap_url: str, tap_model: str, token_ids: list[int]) -> np.ndarray:
    body = json.dumps({"model": tap_model, "position": 0, "token_ids": token_ids, "options": {}}).encode()
    req = urllib.request.Request(
        f"{tap_url.rstrip('/')}/v1/sequences",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    chunks, ev = [], None
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        for line in resp:
            s = line.decode("utf-8", "ignore").strip()
            if s.startswith("event:"):
                ev = s[6:].strip()
            elif s.startswith("data:"):
                if ev == "chunk":
                    chunks.append(base64.b64decode(json.loads(s[5:].strip())["data"]))
                elif ev == "done":
                    break
    arr = np.frombuffer(b"".join(chunks), dtype=np.float32)
    assert arr.size == 4608, f"Expected 4608 floats ([l_out-11; l_out-17]), got {arr.size}"
    return arr.copy()


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description="Train an agent-agnostic Pass-0 linear skill router.")
    ap.add_argument("--dataset", type=Path, required=True, help="JSON dataset with positives/negatives/multiturn")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Inkling 2 Mini tokenizer.json")
    ap.add_argument("--tap-url", default="http://127.0.0.1:8196", help="Loom Pass-0 tap server URL")
    ap.add_argument("--tap-model", default="inkling-fok-tap", help="Tap model name in Loom")
    ap.add_argument("--out", type=Path, default=Path("joint_skill_router.npz"), help="Output .npz path")
    ap.add_argument(
        "--export-probes-dir",
        type=Path,
        default=None,
        help="Optional directory to also write per-skill `<skill>_router_probe.npz` (.fokpkg v2 format)",
    )
    ap.add_argument(
        "--regimes",
        default="E0,E1,E2",
        help="Comma-separated agent-agnostic prompt envelope regimes to tap (subset of E0,E1,E2)",
    )
    ap.add_argument("--C", type=float, default=0.25, help="LogisticRegression L2 regularization C")
    ap.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Disable cross-slot negative-margin affine calibration (not recommended for hot-swap bundles)",
    )
    ap.add_argument(
        "--neg-margin",
        type=float,
        default=-1.5,
        help="Target calibrated OOF logit for the hardest negative (default: -1.5)",
    )
    ap.add_argument(
        "--pos-median",
        type=float,
        default=4.0,
        help="Target calibrated OOF median positive logit (default: +4.0)",
    )
    ap.add_argument(
        "--neg-quantile",
        type=float,
        default=1.0,
        help="Quantile of OOF negatives pinned to --neg-margin (default: 1.0 = max hard negative)",
    )
    args = ap.parse_args()

    regimes = [r.strip().upper() for r in args.regimes.split(",") if r.strip()]
    tok = Tokenizer.from_file(str(args.tokenizer))
    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    skills: list[str] = list(ds["skills"])
    assert 1 <= len(skills) <= 3, "Stage H supports 1 to 3 skill slots (Slots 1..3)"

    for name in skills:
        ok_div, msg_div = check_prompt_diversity(ds["positives"].get(name, []))
        if not ok_div:
            print(f"[WARN] [{name}] prompt diversity check: {msg_div}")

    X_list, y_list = [], []
    t0 = time.perf_counter()
    for p in ds.get("negatives", []):
        for txt in render_variants(p, regimes=regimes):
            X_list.append(tap_p0(args.tap_url, args.tap_model, tok.encode(txt, add_special_tokens=False).ids))
            y_list.append(0)
    for idx, name in enumerate(skills):
        for p in ds["positives"].get(name, []):
            for txt in render_variants(p, regimes=regimes):
                X_list.append(tap_p0(args.tap_url, args.tap_model, tok.encode(txt, add_special_tokens=False).ids))
                y_list.append(idx + 1)
    for mt in ds.get("multiturn", []):
        for txt in render_multiturn_variants(mt["u1"], mt["a1"], mt["u2"], include_tools_envelope=("E2" in regimes)):
            X_list.append(tap_p0(args.tap_url, args.tap_model, tok.encode(txt, add_special_tokens=False).ids))
            y_list.append(int(mt["class"]))

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int32)
    print(f"Tapped {len(X)} examples across regimes={regimes} in {time.perf_counter() - t0:.1f}s")

    W = np.zeros((3, 4608), dtype=np.float32)
    b = np.full((3,), -10.0, dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cal_report: dict[str, dict[str, float]] = {}

    if args.export_probes_dir is not None:
        args.export_probes_dir.mkdir(parents=True, exist_ok=True)

    for idx, name in enumerate(skills):
        yb = (y == (idx + 1)).astype(np.int32)
        if yb.sum() < 5:
            print(f"  [{name}] skipped (<5 positives)")
            continue
        oof = np.zeros(len(yb), dtype=np.float64)
        for tr, va in skf.split(X, yb):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=args.C, max_iter=1000, class_weight="balanced")
            clf.fit(sc.transform(X[tr]), yb[tr])
            oof[va] = clf.decision_function(sc.transform(X[va]))
        auc = roc_auc_score(yb, oof)
        tp = int(((oof > 0) & (yb == 1)).sum())
        fp = int(((oof > 0) & (yb == 0)).sum())

        sc_full = StandardScaler().fit(X)
        clf_full = LogisticRegression(C=args.C, max_iter=1000, class_weight="balanced")
        clf_full.fit(sc_full.transform(X), yb)
        w_raw = (clf_full.coef_[0] / np.maximum(sc_full.scale_, 1e-8)).astype(np.float32)
        b_raw = float(clf_full.intercept_[0] - np.dot(w_raw, sc_full.mean_))

        if not args.no_calibrate:
            w_out, b_out, meta = calibrate_probe_margin(
                w_raw,
                b_raw,
                oof,
                yb,
                target_neg_margin=args.neg_margin,
                target_pos_median=args.pos_median,
                neg_quantile=args.neg_quantile,
            )
            cal_report[name] = meta
            print(
                f"  [{name:12s}] 5-fold AUC={auc:.5f} | raw TP={tp}/{int(yb.sum())} FP={fp}/{int((yb == 0).sum())} "
                f"| cal(gamma={meta['gamma']:.3f}, b={b_out:.3f}) TP={meta['cal_tp']}/{int(yb.sum())} "
                f"FP={meta['cal_fp']}/{int((yb == 0).sum())} max_neg={meta['cal_neg_max']:+.2f} med_pos={meta['cal_pos_med']:+.2f}"
            )
        else:
            w_out, b_out = w_raw, b_raw
            print(f"  [{name:12s}] 5-fold AUC={auc:.5f} | TP={tp}/{int(yb.sum())} FP={fp}/{int((yb == 0).sum())} (uncalibrated)")

        W[idx] = w_out
        b[idx] = b_out

        if args.export_probes_dir is not None:
            probe_path = args.export_probes_dir / f"{name}_router_probe.npz"
            np.savez(probe_path, w=w_out, b=np.array([b_out], dtype=np.float32), name=np.array(name))
            print(f"    -> exported {probe_path}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, object] = {
        "W": W,
        "b": b,
        "names": np.array(skills),
        "regimes": np.array(regimes),
        "calibration_json": np.array(json.dumps(cal_report)),
    }
    if len(skills) == 1:
        save_kwargs["w"] = W[0]
    np.savez(args.out, **save_kwargs)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
