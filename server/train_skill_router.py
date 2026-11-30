#!/usr/bin/env python3
"""
Train a Joint 3-Skill + Hard-Negative Pass-0 Linear Router ([l_out-11; l_out-17])
against a running Loom 0.3.0 Pass-0 tap server (`inkling-fok-tap`).

Input dataset JSON schema:
{
  "skills": ["rust", "threejs", "z3"],
  "positives": {
    "rust": ["Write a Rust function...", ...],
    "threejs": ["Build a Three.js voxel...", ...],
    "z3": ["Use Python z3.Solver()...", ...]
  },
  "negatives": ["Explain how rust forms on iron...", ...],
  "multiturn": [
    {"class": 1, "u1": "...", "a1": "...", "u2": "Now add unit tests."},
    {"class": 0, "u1": "...", "a1": "...", "u2": "Unrelated: capital of France?"}
  ]
}

Outputs `joint_skill_router.npz` containing `W (3, 4608) float32` and `b (3,) float32`
in raw (unstandardized) activation space for direct packing via `server/build_multislot_bank.py`.
"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer


def render_variants(user_text: str) -> list[str]:
    bare = f"<|message_user|><|content_text|>{user_text}<|end_message|><|message_model|>"
    bare_th = bare + "<|content_thinking|>"
    sys_th = (
        "<|message_system|><|content_text|>You are a helpful coding assistant.<|end_message|>"
        f"<|message_user|><|content_text|>{user_text}<|end_message|><|message_model|><|content_thinking|>"
    )
    return [bare_th, sys_th, bare]


def render_multiturn_variants(u1: str, a1: str, u2: str) -> list[str]:
    base = (
        f"<|message_user|><|content_text|>{u1}<|end_message|>"
        f"<|message_model|><|content_text|>{a1}<|end_message|>"
        f"<|message_user|><|content_text|>{u2}<|end_message|>"
        "<|message_model|>"
    )
    return [base + "<|content_thinking|>", base]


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
    ap = argparse.ArgumentParser(description="Train a joint 3-skill Pass-0 linear router.")
    ap.add_argument("--dataset", type=Path, required=True, help="JSON dataset with positives/negatives/multiturn")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Inkling 2 Mini tokenizer.json")
    ap.add_argument("--tap-url", default="http://127.0.0.1:8196", help="Loom Pass-0 tap server URL")
    ap.add_argument("--tap-model", default="inkling-fok-tap", help="Tap model name in Loom")
    ap.add_argument("--out", type=Path, default=Path("joint_skill_router.npz"), help="Output .npz path")
    ap.add_argument("--C", type=float, default=0.25, help="LogisticRegression L2 regularization C")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    skills: list[str] = list(ds["skills"])
    assert len(skills) <= 3, "Stage H supports up to 3 skill slots (Slots 1..3)"

    X_list, y_list = [], []
    t0 = time.perf_counter()
    for p in ds.get("negatives", []):
        for txt in render_variants(p):
            X_list.append(tap_p0(args.tap_url, args.tap_model, tok.encode(txt, add_special_tokens=False).ids))
            y_list.append(0)
    for idx, name in enumerate(skills):
        for p in ds["positives"].get(name, []):
            for txt in render_variants(p):
                X_list.append(tap_p0(args.tap_url, args.tap_model, tok.encode(txt, add_special_tokens=False).ids))
                y_list.append(idx + 1)
    for mt in ds.get("multiturn", []):
        for txt in render_multiturn_variants(mt["u1"], mt["a1"], mt["u2"]):
            X_list.append(tap_p0(args.tap_url, args.tap_model, tok.encode(txt, add_special_tokens=False).ids))
            y_list.append(int(mt["class"]))

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int32)
    print(f"Tapped {len(X)} examples in {time.perf_counter() - t0:.1f}s")

    W = np.zeros((3, 4608), dtype=np.float32)
    b = np.full((3,), -10.0, dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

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
        print(f"  [{name:8s}] 5-fold CV AUC={auc:.5f} | TP={tp}/{int(yb.sum())} FP={fp}/{int((yb == 0).sum())}")

        sc_full = StandardScaler().fit(X)
        clf_full = LogisticRegression(C=args.C, max_iter=1000, class_weight="balanced")
        clf_full.fit(sc_full.transform(X), yb)
        w_raw = (clf_full.coef_[0] / np.maximum(sc_full.scale_, 1e-8)).astype(np.float32)
        b_raw = float(clf_full.intercept_[0] - np.dot(w_raw, sc_full.mean_))
        W[idx] = w_raw
        b[idx] = b_raw

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, W=W, b=b, names=np.array(skills))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
