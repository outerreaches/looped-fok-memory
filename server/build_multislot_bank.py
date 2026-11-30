#!/usr/bin/env python3
"""
Build a 4-Slot On-GPU Multi-Skill Adapter Bank with Native Pass-0 Skill Gating (Stage H)
for Loom 0.3.0 Inkling 2 Mini.

Packs up to 4 Post-Coda SwiGLU adapters (h <= 1024, zero-padded to h=1024) plus
3 Pass-0 linear skill router probes (`fok.skill_probe_w [3, 4608]`, `fok.skill_probe_b [3]`)
into a single 113.3 MB GGUF bank, patches `llm.loom` for 4-slot dispatch + Stage H
Pass-0 skill sentinel emission (`200025..200027`), and patches `tokenizer.json`
(`special: false` on `200025..200027`).

Control words (`fok_ctrl`):
  - magic == 0x0 (`fok_ctrl == 0`): 100% silent bit-identical base model
  - magic == 0x6 (Pass-0 FOK):
      gate_mode bit 3 (0x8, bit 23 of ctrl) enables on-GPU Pass-0 skill probing on prefill.
      When Read-FOK=0, Write-FOK=0, and max_k(dot([h11; h17], w_k) + b_k) > 0:
        emits 200025 (Slot 1), 200026 (Slot 2), or 200027 (Slot 3) at token 0.
  - magic == 0x7 (Post-Coda SwiGLU Adapter):
      (0x7 << 28) | ((slot & 0x3) << 16) | round(scale * 256)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np


def load_and_pad_adapter(path: Path | None, target_h: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path is None:
        return (
            np.zeros((target_h, 2304), dtype=np.float32),
            np.zeros((target_h, 2304), dtype=np.float32),
            np.zeros((2304, target_h), dtype=np.float32),
        )
    r = gguf.GGUFReader(str(path))
    t = {ten.name: ten.data.astype(np.float32).copy() for ten in r.tensors}
    wg, wu, wd = t["fok.ad_wg"], t["fok.ad_wu"], t["fok.ad_wd"]
    h = wg.shape[0]
    assert wg.shape == (h, 2304) and wu.shape == (h, 2304) and wd.shape == (2304, h), (wg.shape, wu.shape, wd.shape)
    if h == target_h:
        return wg, wu, wd
    assert h < target_h, f"Adapter hidden dim {h} exceeds target_h={target_h}"
    wg_p = np.zeros((target_h, 2304), dtype=np.float32)
    wu_p = np.zeros((target_h, 2304), dtype=np.float32)
    wd_p = np.zeros((2304, target_h), dtype=np.float32)
    wg_p[:h, :] = wg
    wu_p[:h, :] = wu
    wd_p[:, :h] = wd
    return wg_p, wu_p, wd_p


def load_skill_probes(probes_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    if probes_path is None:
        # Neutral negative bias so probes never fire if not supplied
        return np.zeros((3, 4608), dtype=np.float32), np.full((3,), -10.0, dtype=np.float32)
    d = np.load(probes_path)
    W = np.asarray(d["W"], dtype=np.float32).reshape(3, 4608)
    b = np.asarray(d["b"], dtype=np.float32).reshape(3)
    for i in range(3):
        print(f"  skill_probe[{i}]: ||w||={np.linalg.norm(W[i]):.4f} b={float(b[i]):.4f}")
    return W, b


def patch_llm_loom(src_loom: Path, dst_loom: Path) -> None:
    text = src_loom.read_text(encoding="utf-8")

    # 1. Patch @g_fok_coda_adapter for 4-slot bank
    k_start = text.index('kernel.def export("g_fok_coda_adapter")')
    k_end = text.index("\n  kernel.return\n}", k_start) + len("\n  kernel.return\n}")
    k_body = text[k_start:k_end]

    old_c = "  %c15_i32 = scalar.constant 15 : i32"
    new_c = (
        "  %c3_i32 = scalar.constant 3 : i32\n"
        "  %c15_i32 = scalar.constant 15 : i32\n"
        "  %c16_i32 = scalar.constant 16 : i32"
    )
    assert old_c in k_body
    k_body = k_body.replace(old_c, new_c, 1)

    old_views = (
        "          %wgv = buffer.view %ad_wg[%zero] : buffer -> view<1024x576x4xf32>\n"
        "          %wuv = buffer.view %ad_wu[%zero] : buffer -> view<1024x576x4xf32>\n"
        "          %wdv = buffer.view %ad_wd[%zero] : buffer -> view<2304x256x4xf32>"
    )
    new_views = (
        "          %slot_sh = scalar.shrui %ctrl, %c16_i32 : i32\n"
        "          %slot32 = scalar.andi %slot_sh, %c3_i32 : i32\n"
        "          %slot_b = scalar.assume %slot32 [range(%slot32, 0, 3)] : i32\n"
        "          %slot = index.cast %slot_b : i32 to index\n"
        "          %wgv = buffer.view %ad_wg[%zero] : buffer -> view<4x1024x576x4xf32>\n"
        "          %wuv = buffer.view %ad_wu[%zero] : buffer -> view<4x1024x576x4xf32>\n"
        "          %wdv = buffer.view %ad_wd[%zero] : buffer -> view<4x2304x256x4xf32>"
    )
    assert old_views in k_body
    k_body = k_body.replace(old_views, new_views, 1)

    k_body = k_body.replace(
        "vector.load %wgv[%kb, %ch, %c0] : view<1024x576x4xf32> -> vector<4xf32>",
        "vector.load %wgv[%slot, %kb, %ch, %c0] : view<4x1024x576x4xf32> -> vector<4xf32>",
        1,
    )
    k_body = k_body.replace(
        "vector.load %wuv[%kb, %ch, %c0] : view<1024x576x4xf32> -> vector<4xf32>",
        "vector.load %wuv[%slot, %kb, %ch, %c0] : view<4x1024x576x4xf32> -> vector<4xf32>",
        1,
    )
    k_body = k_body.replace(
        "vector.load %wdv[%cb, %jb, %c0] : view<2304x256x4xf32> -> vector<4xf32>",
        "vector.load %wdv[%slot, %cb, %jb, %c0] : view<4x2304x256x4xf32> -> vector<4xf32>",
        1,
    )
    text = text[:k_start] + k_body + text[k_end:]
    assert text.count("view<2359296xf32>") == 12
    text = text.replace("view<2359296xf32>", "view<9437184xf32>")

    # 2. Patch @g_fok_bank_probe for Stage H on-GPU Pass-0 skill gating
    p_start = text.index('kernel.def export("g_fok_bank_probe")')
    p_end = text.index('\nkernel.def export("g_fok_bank_apply")', p_start)
    p_body = text[p_start:p_end]

    old_sig = (
        "} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, "
        "%blk_bank: buffer, %bank_last: buffer, %probe_w: buffer, %probe_b: buffer, %fok_gate: buffer) {"
    )
    new_sig = (
        "} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, "
        "%blk_bank: buffer, %bank_last: buffer, %probe_w: buffer, %probe_b: buffer, "
        "%skill_pw: buffer, %skill_pb: buffer, %fok_gate: buffer) {"
    )
    assert old_sig in p_body
    p_body = p_body.replace(old_sig, new_sig, 1)

    old_gm = (
        "      %gm_sh = scalar.shrui %ctrl, %c20_i32 : i32\n"
        "      %gate_mode = scalar.andi %gm_sh, %c15_i32 : i32"
    )
    new_gm = (
        "      %gm_sh = scalar.shrui %ctrl, %c20_i32 : i32\n"
        "      %gm_raw = scalar.andi %gm_sh, %c15_i32 : i32\n"
        "      %c7_i32_gm = scalar.constant 7 : i32\n"
        "      %c8_i32_gm = scalar.constant 8 : i32\n"
        "      %gate_mode = scalar.andi %gm_raw, %c7_i32_gm : i32\n"
        "      %sk_en_bit = scalar.andi %gm_raw, %c8_i32_gm : i32\n"
        "      %skill_en = scalar.cmpi ne, %sk_en_bit, %c0_i32 : i32"
    )
    assert old_gm in p_body
    p_body = p_body.replace(old_gm, new_gm, 1)

    old_tail = (
        "        %vid_with_flag0 = scalar.ori %chosen_vid, %fired_bit_i32 : i32\n"
        "        %vid_with_flag = scalar.ori %vid_with_flag0, %aff_shifted : i32\n"
        "        %out_v0 = scf.select %fired, %vid_with_flag, %chosen_vid : i32\n"
        "        %out_v = scalar.ori %out_v0, %write_bit_d2 : i32\n"
        "        scf.yield %eff_bits, %out_v : i32, i32"
    )
    new_tail = (
        "        // [STAGE H] Unified on-GPU Pass-0 Skill Gating (3 linear probes) during prefill when bit 23 set -> bits 12..13!\n"
        "        %do_skill_p = scalar.andi %do_write_p, %skill_en : i1\n"
        "        %skill_bits_h = scf.if %do_skill_p -> (i32) {\n"
        "          %bv_s = buffer.view %blk_bank[%zero] : buffer -> view<8x[%tokens]x576x4xf32>\n"
        "          %lv_s = buffer.view %bank_last[%zero] : buffer -> view<[%tokens]x576x4xf32>\n"
        "          %spw = buffer.view %skill_pw[%zero] : buffer -> view<3x1152x4xf32>\n"
        "          %spb = buffer.view %skill_pb[%zero] : buffer -> view<3xf32>\n"
        "          %c3_sk = index.constant 3 : index\n"
        "          %c12_i32_sk = scalar.constant 12 : i32\n"
        "          %best_sc, %best_sl = scf.for %sk = [%c0 to %c3_sk step %c1](%bs = %zero_f : f32, %bl = %c0_i32 : i32) -> (f32, i32) {\n"
        "            %skb = index.assume %sk [range(%sk, 0, 2)] : index\n"
        "            %dp_s = scf.for %i = [%tid to %cH4 step %c256](%acc = %zero_f : f32) -> (f32) {\n"
        "              %ch = index.assume %i [range(%i, 0, 575)] : index\n"
        "              %ch2 = index.add %ch, %cH4 : index\n"
        "              %ch2_b = index.assume %ch2 [range(%ch2, 576, 1151)] : index\n"
        "              %h11 = vector.load %bv_s[%c5, %ltok, %ch, %c0] : view<8x[%tokens]x576x4xf32> -> vector<4xf32>\n"
        "              %h17 = vector.load %lv_s[%ltok, %ch, %c0] : view<[%tokens]x576x4xf32> -> vector<4xf32>\n"
        "              %w11 = vector.load %spw[%skb, %ch, %c0] : view<3x1152x4xf32> -> vector<4xf32>\n"
        "              %w17 = vector.load %spw[%skb, %ch2_b, %c0] : view<3x1152x4xf32> -> vector<4xf32>\n"
        "              %a1 = vector.dotf<reassoc|contract> %h11, %w11, %acc : vector<4xf32>, vector<4xf32>, f32\n"
        "              %a2 = vector.dotf<reassoc|contract> %h17, %w17, %a1 : vector<4xf32>, vector<4xf32>, f32\n"
        "              scf.yield %a2 : f32\n"
        "            }\n"
        "            %ds_s = kernel.workgroup.reduce<addf> %dp_s : f32\n"
        "            %bs_val = view.load %spb[%skb] : view<3xf32> -> f32\n"
        "            %zs = scalar.addf %ds_s, %bs_val : f32\n"
        "            %is_better = scalar.cmpf ogt, %zs, %bs : f32\n"
        "            %sk32 = index.cast %skb : index to i32\n"
        "            %slot_cand = scalar.addi %sk32, %c1_i32 : i32\n"
        "            %nbs = scf.select %is_better, %zs, %bs : f32\n"
        "            %nbl = scf.select %is_better, %slot_cand, %bl : i32\n"
        "            scf.yield %nbs, %nbl : f32, i32\n"
        "          }\n"
        "          %sk_sh = scalar.shli %best_sl, %c12_i32_sk : i32\n"
        "          scf.yield %sk_sh : i32\n"
        "        } else {\n"
        "          scf.yield %c0_i32 : i32\n"
        "        }\n"
        "        %vid_with_flag0 = scalar.ori %chosen_vid, %fired_bit_i32 : i32\n"
        "        %vid_with_flag = scalar.ori %vid_with_flag0, %aff_shifted : i32\n"
        "        %out_v0 = scf.select %fired, %vid_with_flag, %chosen_vid : i32\n"
        "        %out_v1 = scalar.ori %out_v0, %write_bit_d2 : i32\n"
        "        %out_v = scalar.ori %out_v1, %skill_bits_h : i32\n"
        "        scf.yield %eff_bits, %out_v : i32, i32"
    )
    assert old_tail in p_body
    p_body = p_body.replace(old_tail, new_tail, 1)
    text = text[:p_start] + p_body + text[p_end:]

    # 3. Patch @g_fok_coda_reader to emit 200025..200027 when (R=0, W=0, skill>0)
    r_start = text.index('kernel.def export("g_fok_coda_reader")')
    r_end = text.index('\nkernel.def export("g_fok_coda_adapter")', r_start)
    r_body = text[r_start:r_end]

    old_emit = (
        "        %c2048_i32_c = scalar.constant 2048 : i32\n"
        "        %wb_c = scalar.andi %vid_raw, %c2048_i32_c : i32\n"
        "        %did_write = scalar.cmpi ne, %wb_c, %c0_i32 : i32\n"
        "        %any_sig = scalar.ori %did_read, %did_write : i1\n"
        "        %is_lane0 = index.cmp eq, %tid, %c0 : index\n"
        "        %do_emit = scalar.andi %is_lane0, %any_sig : i1\n"
        "        scf.if %do_emit {\n"
        "          %c8_i32_e = scalar.constant 8 : i32\n"
        "          %c7_i32_e = scalar.constant 7 : i32\n"
        "          %c4_i32_e = scalar.constant 4 : i32\n"
        "          %wonly_tok_i32 = scalar.constant 200016 : i32\n"
        "          %rw_base_i32 = scalar.constant 200017 : i32\n"
        "          %aff_sh = scalar.shrui %vid_raw, %c8_i32_e : i32\n"
        "          %aff_r = scalar.andi %aff_sh, %c7_i32_e : i32\n"
        "          %aff_ok = scalar.cmpi ule, %aff_r, %c4_i32_e : i32\n"
        "          %aff_id = scf.select %aff_ok, %aff_r, %c0_i32 : i32\n"
        "          %tok_ro = scalar.addi %deref_tok_i32, %aff_id : i32\n"
        "          %tok_rw = scalar.addi %rw_base_i32, %aff_id : i32\n"
        "          %tok_r_any = scf.select %did_write, %tok_rw, %tok_ro : i32\n"
        "          %tok_out = scf.select %did_read, %tok_r_any, %wonly_tok_i32 : i32\n"
        "          %outv = buffer.view %outputs[%zero] : buffer -> view<[%spans]xi32>\n"
        "          view.store %tok_out, %outv[%span] : i32, view<[%spans]xi32>\n"
        "        }"
    )
    new_emit = (
        "        %c2048_i32_c = scalar.constant 2048 : i32\n"
        "        %c12_i32_c = scalar.constant 12 : i32\n"
        "        %wb_c = scalar.andi %vid_raw, %c2048_i32_c : i32\n"
        "        %did_write = scalar.cmpi ne, %wb_c, %c0_i32 : i32\n"
        "        %sk_sh_c = scalar.shrui %vid_raw, %c12_i32_c : i32\n"
        "        %skill_slot_c = scalar.andi %sk_sh_c, %c3_i32 : i32\n"
        "        %did_skill = scalar.cmpi ne, %skill_slot_c, %c0_i32 : i32\n"
        "        %did_mem = scalar.ori %did_read, %did_write : i1\n"
        "        %any_sig = scalar.ori %did_mem, %did_skill : i1\n"
        "        %is_lane0 = index.cmp eq, %tid, %c0 : index\n"
        "        %do_emit = scalar.andi %is_lane0, %any_sig : i1\n"
        "        scf.if %do_emit {\n"
        "          %c8_i32_e = scalar.constant 8 : i32\n"
        "          %c7_i32_e = scalar.constant 7 : i32\n"
        "          %c4_i32_e = scalar.constant 4 : i32\n"
        "          %wonly_tok_i32 = scalar.constant 200016 : i32\n"
        "          %rw_base_i32 = scalar.constant 200017 : i32\n"
        "          %sk_base_i32 = scalar.constant 200024 : i32\n"
        "          %aff_sh = scalar.shrui %vid_raw, %c8_i32_e : i32\n"
        "          %aff_r = scalar.andi %aff_sh, %c7_i32_e : i32\n"
        "          %aff_ok = scalar.cmpi ule, %aff_r, %c4_i32_e : i32\n"
        "          %aff_id = scf.select %aff_ok, %aff_r, %c0_i32 : i32\n"
        "          %tok_ro = scalar.addi %deref_tok_i32, %aff_id : i32\n"
        "          %tok_rw = scalar.addi %rw_base_i32, %aff_id : i32\n"
        "          %tok_r_any = scf.select %did_write, %tok_rw, %tok_ro : i32\n"
        "          %tok_mem = scf.select %did_read, %tok_r_any, %wonly_tok_i32 : i32\n"
        "          %tok_sk = scalar.addi %sk_base_i32, %skill_slot_c : i32\n"
        "          %tok_out = scf.select %did_mem, %tok_mem, %tok_sk : i32\n"
        "          %outv = buffer.view %outputs[%zero] : buffer -> view<[%spans]xi32>\n"
        "          view.store %tok_out, %outv[%span] : i32, view<[%spans]xi32>\n"
        "        }"
    )
    assert old_emit in r_body
    r_body = r_body.replace(old_emit, new_emit, 1)
    text = text[:r_start] + r_body + text[r_end:]

    # 4. Patch both @g_fok_bank_probe call sites
    old_call = (
        '  %fok_pw_18 = command.parameter %weights, "fok.probe_w" : view<36864xf32>\n'
        '  %fok_pb_18 = command.parameter %weights, "fok.probe_b" : view<8xf32>\n'
        '  %fok_vv_18 = command.parameter %weights, "fok.vecs" : view<73728xf32>\n'
        '  kernel.launch @g_fok_bank_probe[%spans](%t, %spans, %metadata, %blk_bank, %bank_last, %fok_pw_18, %fok_pb_18, %fok_gate) : [index](index, index, buffer, buffer, buffer, view<36864xf32>, view<8xf32>, buffer)'
    )
    new_call = (
        '  %fok_pw_18 = command.parameter %weights, "fok.probe_w" : view<36864xf32>\n'
        '  %fok_pb_18 = command.parameter %weights, "fok.probe_b" : view<8xf32>\n'
        '  %fok_spw_18 = command.parameter %weights, "fok.skill_probe_w" : view<13824xf32>\n'
        '  %fok_spb_18 = command.parameter %weights, "fok.skill_probe_b" : view<3xf32>\n'
        '  %fok_vv_18 = command.parameter %weights, "fok.vecs" : view<73728xf32>\n'
        '  kernel.launch @g_fok_bank_probe[%spans](%t, %spans, %metadata, %blk_bank, %bank_last, %fok_pw_18, %fok_pb_18, %fok_spw_18, %fok_spb_18, %fok_gate) : [index](index, index, buffer, buffer, buffer, view<36864xf32>, view<8xf32>, view<13824xf32>, view<3xf32>, buffer)'
    )
    assert text.count(old_call) == 2
    text = text.replace(old_call, new_call)

    dst_loom.parent.mkdir(parents=True, exist_ok=True)
    dst_loom.write_text(text, encoding="utf-8")
    print(f"Patched Stage H MLIR -> {dst_loom} ({len(text):,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack a 4-slot Stage H FOK Multi-Skill Bank for Loom 0.3.0.")
    ap.add_argument("--slot0", type=Path, required=True, help="Slot 0 GGUF (Memory Coda adapter)")
    ap.add_argument("--slot1", type=Path, default=None, help="Slot 1 GGUF (e.g. fok_skill_rust_v2_h1024.gguf)")
    ap.add_argument("--slot2", type=Path, default=None, help="Slot 2 GGUF (optional)")
    ap.add_argument("--slot3", type=Path, default=None, help="Slot 3 GGUF (optional)")
    ap.add_argument("--probes", type=Path, default=None, help="joint_skill_router.npz with W(3,4608), b(3)")
    ap.add_argument("--out-gguf", type=Path, required=True, help="Output 4-slot bank GGUF path")
    ap.add_argument("--src-loom", type=Path, default=None, help="Optional single-slot h=1024 llm.loom to patch")
    ap.add_argument("--dst-loom", type=Path, default=None, help="Destination patched Stage H llm.loom")
    ap.add_argument("--src-tokenizer", type=Path, default=None, help="Optional tokenizer.json to patch 200025..200027")
    ap.add_argument("--dst-tokenizer", type=Path, default=None, help="Destination patched tokenizer.json")
    args = ap.parse_args()

    wgs, wus, wds = [], [], []
    for idx, p in enumerate((args.slot0, args.slot1, args.slot2, args.slot3)):
        wg, wu, wd = load_and_pad_adapter(p, target_h=1024)
        print(f"  Slot {idx} ({p.name if p else 'empty'}): ||wg||={np.linalg.norm(wg):.3f} ||wd||={np.linalg.norm(wd):.3f}")
        wgs.append(wg)
        wus.append(wu)
        wds.append(wd)

    W_sk, b_sk = load_skill_probes(args.probes)

    args.out_gguf.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(args.out_gguf), "fok")
    w.add_tensor("fok.ad_wg", np.stack(wgs, axis=0))
    w.add_tensor("fok.ad_wu", np.stack(wus, axis=0))
    w.add_tensor("fok.ad_wd", np.stack(wds, axis=0))
    w.add_tensor("fok.skill_probe_w", W_sk)
    w.add_tensor("fok.skill_probe_b", b_sk)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    sha = hashlib.sha256(args.out_gguf.read_bytes()).hexdigest()
    print(f"Wrote {args.out_gguf} ({args.out_gguf.stat().st_size:,} bytes) SHA-256={sha}")

    if args.src_loom and args.dst_loom:
        patch_llm_loom(args.src_loom, args.dst_loom)

    if args.src_tokenizer and args.dst_tokenizer:
        tok_data = json.loads(args.src_tokenizer.read_text(encoding="utf-8"))
        for t in tok_data.get("added_tokens", []):
            if t.get("id") in (200025, 200026, 200027):
                t["special"] = False
        if args.dst_tokenizer.is_symlink():
            args.dst_tokenizer.unlink()
        args.dst_tokenizer.parent.mkdir(parents=True, exist_ok=True)
        args.dst_tokenizer.write_text(json.dumps(tok_data), encoding="utf-8")
        print(f"Patched {args.dst_tokenizer} (200025..200027 special=False)")


if __name__ == "__main__":
    main()
