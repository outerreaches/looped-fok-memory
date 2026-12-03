"""
Optional NERV-Wall-Styled Live Observatory UI (`looped_fok.dashboard`).

Zero-dependency, airgap-safe HTML+CSS+Canvas2D single-page console served at
`GET /dashboard` ONLY when `looped-fok serve --dashboard` is explicitly enabled.

Visual grammar adapted from the NERV Wall inference flow views:
  - Terminal black `#050403`, warm raised panels `#120C06`, graphite lines `#4A3218`
  - Command orange `#FF7A00`, highlight amber `#FFB000`, phosphor green `#39FF6A` (APPROVE/READ),
    pattern blue `#00C8FF` (Skill Cartridges), purple `#7A3CFF` (Coda MLP64), alert red `#FF1A1A`
  - Chamfered panels, bilingual EN + JP instrumentation tabs, 3D-projected Inkling 2 Mini
    serpentine 48-visit looped flow bound strictly to real live FOK telemetry (calm when idle)
  - Read-only by default with an explicit OPS UNLOCK toggle for memory Add / Edit / Delete
"""

from __future__ import annotations

DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>01 LOOPED FOK // 推論記憶 OBSERVATORY</title>
<style>
:root {
  --ink: #050403;
  --ink2: #120C06;
  --ink3: #1B1209;
  --graphite: #4A3218;
  --ash: #9C6A2E;
  --bone: #FFE9C8;
  --metal: #C8B8A0;
  --orange: #FF7A00;
  --amber: #FFB000;
  --red: #FF1A1A;
  --blood: #6A0000;
  --green: #39FF6A;
  --cyan: #00C8FF;
  --purple: #7A3CFF;
  --lime: #B6FF00;
  --mono: 'IBM Plex Mono', 'JetBrains Mono', 'SF Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --jp: 'Noto Sans JP', 'Hiragino Kaku Gothic ProN', 'Yu Gothic', system-ui, sans-serif;
}
* { box-sizing: border-box; scrollbar-width: thin; scrollbar-color: var(--ash) var(--ink); }
*::-webkit-scrollbar { width: 6px; height: 6px; }
*::-webkit-scrollbar-track { background: var(--ink); }
*::-webkit-scrollbar-thumb { background: var(--graphite); border: 1px solid var(--ash); }
*::-webkit-scrollbar-thumb:hover { background: var(--orange); }
html, body {
  margin: 0; padding: 0;
  background: var(--ink);
  color: var(--bone);
  font-family: var(--mono);
  font-size: 12px;
  line-height: 1.45;
  overflow-x: hidden;
  min-height: 100vh;
}
/* Subtle CRT scanline & warm vignette pass (NERV Wall signature, pointer-events: none) */
body::after {
  content: "";
  position: fixed; inset: 0; pointer-events: none; z-index: 999;
  background:
    repeating-linear-gradient(
      to bottom,
      rgba(255, 122, 0, 0.025) 0px,
      rgba(255, 122, 0, 0.025) 1px,
      transparent 1px,
      transparent 3px
    ),
    radial-gradient(ellipse at center, transparent 58%, rgba(0, 0, 0, 0.55) 100%);
}
/* Top command bar */
.topbar {
  display: flex; align-items: stretch; justify-content: space-between;
  border-bottom: 1.5px solid var(--orange);
  background: linear-gradient(180deg, #160D05 0%, var(--ink) 100%);
  position: sticky; top: 0; z-index: 40;
  gap: 12px; padding-right: 16px;
}
.title-tab {
  display: inline-flex; align-items: center; gap: 12px;
  background: var(--orange); color: var(--ink);
  font-weight: 700; letter-spacing: 2.5px; font-size: 14px;
  padding: 9px 30px 9px 18px;
  clip-path: polygon(0 0, calc(100% - 18px) 0, 100% 100%, 0 100%);
  white-space: nowrap;
}
.title-tab .jp { font-family: var(--jp); letter-spacing: 0.5px; font-weight: 700; }
.top-meta {
  display: flex; align-items: center; gap: 10px; flex: 1;
  color: var(--amber); font-size: 11px; letter-spacing: 1px;
  overflow: hidden; white-space: nowrap; text-overflow: ellipsis;
}
.top-controls {
  display: flex; align-items: center; gap: 8px; padding: 6px 0;
}
.chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 10px; font-size: 11px; font-weight: 700; letter-spacing: 1.5px;
  clip-path: polygon(0 0, calc(100% - 7px) 0, 100% 7px, 100% 100%, 7px 100%, 0 calc(100% - 7px));
  white-space: nowrap;
}
.chip-ok { background: var(--green); color: var(--ink); }
.chip-warn { background: var(--amber); color: var(--ink); }
.chip-err { background: var(--red); color: var(--bone); }
.chip-cyan { background: var(--cyan); color: var(--ink); }
.chip-orange { background: var(--orange); color: var(--ink); }
.chip-purple { background: var(--purple); color: var(--bone); }
.chip-hollow {
  background: transparent; color: var(--orange);
  border: 1px solid var(--graphite);
  clip-path: none;
}
.btn {
  background: var(--ink2); color: var(--orange);
  border: 1px solid var(--ash); padding: 4px 10px;
  font-family: var(--mono); font-size: 11px; font-weight: 700; letter-spacing: 1px;
  cursor: pointer; text-transform: uppercase;
  transition: background 0.12s, color 0.12s, border-color 0.12s;
}
.btn:hover { background: var(--orange); color: var(--ink); border-color: var(--orange); }
.btn-active { background: var(--orange); color: var(--ink); border-color: var(--orange); }
.btn-danger { color: var(--red); border-color: var(--blood); }
.btn-danger:hover { background: var(--red); color: var(--bone); border-color: var(--red); }
.btn-green { color: var(--green); border-color: rgba(57,255,106,0.45); }
.btn-green:hover { background: var(--green); color: var(--ink); }

/* 3-column command wall grid */
.wall {
  display: grid;
  grid-template-columns: 310px minmax(480px, 1fr) 410px;
  gap: 12px;
  padding: 12px 14px 46px 14px;
  align-items: start;
}
@media (max-width: 1320px) {
  .wall { grid-template-columns: 290px 1fr; }
  .col-right { grid-column: 1 / -1; }
}
@media (max-width: 860px) {
  .wall { grid-template-columns: 1fr; }
}
.col { display: flex; flex-direction: column; gap: 12px; min-width: 0; }

/* Chamfered NERV panel */
.panel {
  background: var(--ink2);
  border: 1px solid var(--graphite);
  position: relative;
  box-shadow: inset 0 0 0 1px rgba(255, 122, 0, 0.08);
}
.panel::before {
  content: ""; position: absolute; top: -1px; right: -1px;
  width: 12px; height: 12px;
  background: linear-gradient(225deg, var(--ink) 50%, var(--orange) 50%, var(--orange) 60%, transparent 60%);
  pointer-events: none;
}
.panel-hdr {
  display: flex; align-items: center; justify-content: space-between;
  border-bottom: 1px solid var(--graphite);
  background: rgba(255, 122, 0, 0.06);
  padding-right: 12px;
}
.panel-tab {
  display: inline-flex; align-items: center; gap: 8px;
  background: var(--orange); color: var(--ink);
  font-weight: 700; font-size: 11px; letter-spacing: 2px;
  padding: 4px 18px 4px 10px;
  clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 100%, 0 100%);
  text-transform: uppercase;
}
.panel-tab .jp { font-family: var(--jp); letter-spacing: 0; font-weight: 700; }
.panel-hdr-right {
  display: flex; align-items: center; gap: 6px;
  font-size: 10px; color: var(--ash); letter-spacing: 1px;
}
.panel-body { padding: 10px 12px; }

/* Key-value rows (views/node.ts modelPanel style) */
.kv-grid { display: grid; grid-template-columns: 96px 1fr; row-gap: 5px; column-gap: 8px; }
.kv-k { color: var(--ash); font-size: 10.5px; letter-spacing: 1px; text-transform: uppercase; }
.kv-v { color: var(--bone); font-size: 11.5px; word-break: break-all; }
.caps-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 9px; padding-top: 8px; border-top: 1px dashed var(--graphite); }
.cap-pill {
  font-size: 10px; padding: 2px 6px; border: 1px solid var(--graphite);
  color: var(--amber); letter-spacing: 0.8px;
}
.cap-pill.on { border-color: rgba(57,255,106,0.5); color: var(--green); background: rgba(57,255,106,0.06); }
.cap-pill.cyan { border-color: rgba(0,200,255,0.5); color: var(--cyan); background: rgba(0,200,255,0.06); }

/* Cartridge Rack */
.bank-meta {
  display: flex; justify-content: space-between; font-size: 10px;
  color: var(--ash); letter-spacing: 1px; margin-bottom: 8px;
  padding-bottom: 6px; border-bottom: 1px dashed var(--graphite);
}
.slot-list { display: flex; flex-direction: column; gap: 8px; }
.slot-card {
  border: 1px solid var(--graphite);
  background: linear-gradient(90deg, rgba(255,122,0,0.05) 0%, var(--ink) 100%);
  padding: 8px 10px;
  position: relative;
  border-left: 4px solid var(--ash);
  transition: border-color 0.2s, box-shadow 0.2s;
}
.slot-card.slot-mem { border-left-color: var(--green); }
.slot-card.slot-skill { border-left-color: var(--cyan); }
.slot-card.slot-off { opacity: 0.52; border-left-color: var(--graphite); }
.slot-card.slot-hot {
  box-shadow: 0 0 14px rgba(0, 200, 255, 0.28), inset 0 0 8px rgba(0, 200, 255, 0.14);
}
.slot-card.slot-mem.slot-hot {
  box-shadow: 0 0 14px rgba(57, 255, 106, 0.28), inset 0 0 8px rgba(57, 255, 106, 0.14);
}
.slot-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.slot-name { font-weight: 700; font-size: 12px; letter-spacing: 1.5px; color: var(--bone); text-transform: uppercase; }
.slot-num { font-size: 10px; color: var(--ink); background: var(--cyan); padding: 1px 6px; font-weight: 700; }
.slot-mem .slot-num { background: var(--green); }
.slot-off .slot-num { background: var(--graphite); color: var(--metal); }
.slot-stats {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin-top: 4px; font-size: 10.5px; color: var(--amber);
}
.slot-desc { margin-top: 3px; font-size: 10.5px; color: var(--metal); }
.slot-count { font-weight: 700; font-size: 13px; color: var(--bone); font-variant-numeric: tabular-nums; }
.slot-ctrl { display: flex; align-items: center; gap: 6px; margin-top: 5px; font-size: 10px; color: var(--ash); }
.slot-slider { flex: 1; accent-color: var(--cyan); cursor: pointer; height: 4px; }
.slot-mem .slot-slider { accent-color: var(--green); }
.cart-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
  margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px dashed var(--graphite);
}
.cart-btn {
  background: var(--ink); border: 1px solid var(--graphite); color: var(--bone);
  font-family: inherit; font-size: 10px; letter-spacing: 1px; padding: 3px 7px;
  cursor: pointer; text-transform: uppercase;
}
.cart-btn:hover { border-color: var(--amber); color: var(--amber); }
.cart-btn.on { border-color: var(--cyan); color: var(--cyan); background: rgba(0,200,255,0.08); }
.cart-btn.ref-on { border-color: var(--green); color: var(--green); background: rgba(57,255,106,0.08); }
.cart-btn.warn { border-color: rgba(255, 68, 68, 0.55); color: var(--red); }
.cart-btn.warn:hover { border-color: var(--red); background: rgba(255, 68, 68, 0.14); color: var(--bone); }
.cart-btn:disabled { opacity: 0.4; cursor: not-allowed; }
.slot-top-right { display: flex; align-items: center; gap: 5px; }
.slot-eject {
  background: transparent; border: 1px solid var(--graphite); color: var(--ash);
  font-family: inherit; font-size: 9.5px; line-height: 1; padding: 2px 5px;
  cursor: pointer; transition: border-color 0.12s, color 0.12s, background 0.12s;
}
.slot-eject:hover { border-color: var(--red); color: var(--red); background: rgba(255, 68, 68, 0.12); }
.slot-eject:disabled { opacity: 0.35; cursor: not-allowed; }
.slot-card.slot-draggable { cursor: grab; }
.slot-card.dragging { opacity: 0.45; cursor: grabbing; border-color: var(--red) !important; }
.shelf-list.eject-active {
  outline: 1px dashed rgba(255, 68, 68, 0.65);
  outline-offset: 2px;
  background: rgba(255, 68, 68, 0.04);
}
.shelf-list.eject-hover {
  outline: 2px solid var(--red) !important;
  background: rgba(255, 68, 68, 0.12) !important;
  box-shadow: inset 0 0 14px rgba(255, 68, 68, 0.2);
}
.cart-sel {
  background: var(--ink); border: 1px solid var(--graphite); color: var(--amber);
  font-family: inherit; font-size: 10px; padding: 2px 5px; text-transform: uppercase;
}
.cart-msg { font-size: 10px; color: var(--cyan); min-height: 13px; margin-bottom: 5px; letter-spacing: 0.6px; }
.slots-subhdr {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 9.5px; color: var(--cyan); letter-spacing: 1.2px;
  margin: 2px 0 6px 0; padding: 3px 6px;
  background: rgba(0, 200, 255, 0.06);
  border-left: 2px solid var(--cyan);
}
.slot-card.drop-target { transition: border-color 0.15s, box-shadow 0.15s, background 0.15s; }
.slot-list.drag-active .slot-card.drop-target {
  border: 1px dashed rgba(255, 176, 0, 0.65);
  border-left: 4px solid var(--amber);
}
.slot-card.drop-target.drop-hover {
  border: 1px solid var(--amber) !important;
  border-left: 4px solid var(--amber) !important;
  background: linear-gradient(90deg, rgba(255, 176, 0, 0.22) 0%, rgba(0, 200, 255, 0.08) 100%) !important;
  box-shadow: 0 0 14px rgba(255, 176, 0, 0.35), inset 0 0 8px rgba(255, 176, 0, 0.18) !important;
}
.empty-bays {
  margin-top: 2px; padding: 6px 7px;
  border: 1px dashed var(--graphite);
  background: rgba(10, 12, 16, 0.6);
  transition: border-color 0.15s, background 0.15s;
}
.slot-list.drag-active .empty-bays {
  border-color: rgba(255, 176, 0, 0.55);
  background: rgba(255, 176, 0, 0.05);
}
.empty-bays-hdr {
  font-size: 9px; color: var(--ash); letter-spacing: 1.1px;
  margin-bottom: 5px; display: flex; justify-content: space-between;
}
.slot-list.drag-active .empty-bays-hdr { color: var(--amber); }
.empty-bays-grid { display: flex; flex-wrap: wrap; gap: 4px; }
.empty-bay-chip {
  font-size: 9.5px; letter-spacing: 0.8px; padding: 3px 7px;
  border: 1px dashed var(--graphite); color: var(--ash);
  background: var(--ink); user-select: none;
  transition: border-color 0.12s, color 0.12s, background 0.12s, transform 0.12s;
}
.empty-bay-chip.style-bay { border-color: rgba(190, 120, 255, 0.45); color: var(--purple); }
.slot-list.drag-active .empty-bay-chip {
  border-color: rgba(0, 200, 255, 0.65); color: var(--cyan);
}
.slot-list.drag-active .empty-bay-chip.style-bay {
  border-color: rgba(190, 120, 255, 0.8); color: var(--purple);
}
.empty-bay-chip.drop-hover {
  border: 1px solid var(--amber) !important;
  color: var(--ink) !important;
  background: var(--amber) !important;
  font-weight: 700;
  transform: scale(1.06);
}
.shelf-hdr {
  margin-top: 16px; padding: 6px 8px;
  border-top: 2px solid var(--amber);
  border-bottom: 1px solid rgba(255, 176, 0, 0.28);
  background: linear-gradient(90deg, rgba(255, 176, 0, 0.14) 0%, rgba(15, 18, 22, 0.85) 100%);
  display: flex; align-items: center; justify-content: space-between;
  font-size: 10px; font-weight: 700; color: var(--amber); letter-spacing: 1.3px;
}
.shelf-list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; max-height: 250px; overflow-y: auto; }
.shelf-item {
  border: 1px solid var(--graphite); background: rgba(15,18,22,0.75);
  padding: 6px 8px; font-size: 10.5px;
  transition: border-color 0.15s, opacity 0.15s, background 0.15s;
}
.shelf-item.draggable { cursor: grab; border-left: 3px solid rgba(0, 200, 255, 0.45); }
.shelf-item.draggable:hover { border-color: var(--cyan); background: rgba(0, 200, 255, 0.05); }
.shelf-item.dragging { opacity: 0.45; cursor: grabbing; border-color: var(--amber); }
.drag-grip {
  display: inline-block; color: var(--ash); margin-right: 5px;
  font-size: 11px; letter-spacing: -1px; vertical-align: middle;
}
.shelf-item.draggable:hover .drag-grip { color: var(--cyan); }
.shelf-slot-sel { min-width: 78px; }
.shelf-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.shelf-name { font-weight: 700; color: var(--bone); letter-spacing: 0.8px; text-transform: uppercase; }
.shelf-kind { font-size: 9.5px; padding: 1px 5px; border: 1px solid var(--graphite); color: var(--ash); text-transform: uppercase; }
.shelf-kind.k-hybrid { border-color: var(--cyan); color: var(--cyan); }
.shelf-kind.k-skill, .shelf-kind.k-style { border-color: var(--amber); color: var(--amber); }
.shelf-kind.k-reference_only { border-color: var(--green); color: var(--green); }
.shelf-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 5px; }

/* Center Flow Canvas */
.flow-wrap {
  position: relative;
  background: radial-gradient(ellipse at 50% 45%, #160C04 0%, var(--ink) 75%);
  height: 375px;
  width: 100%;
  overflow: hidden;
}
#flowCanvas { width: 100%; height: 100%; display: block; }
.flow-legend {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 8px; padding: 6px 12px;
  border-top: 1px solid var(--graphite);
  background: rgba(5, 4, 3, 0.85);
  font-size: 10px; color: var(--metal); letter-spacing: 0.9px;
}
.leg-items { display: flex; flex-wrap: wrap; gap: 12px; }
.leg-dot { display: inline-block; width: 8px; height: 8px; margin-right: 4px; vertical-align: -1px; }

/* Quadrant Harmonics KPI strip */
.quad-grid {
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
}
@media (max-width: 640px) { .quad-grid { grid-template-columns: repeat(2, 1fr); } }
.q-box {
  background: var(--ink); border: 1px solid var(--graphite);
  padding: 8px 10px;
}
.q-lbl { font-size: 10px; letter-spacing: 1.2px; color: var(--ash); display: flex; justify-content: space-between; }
.q-val { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; margin: 2px 0 4px 0; }
.q-bar-bg { height: 6px; background: #1E1308; overflow: hidden; }
.q-bar-fill { height: 100%; transition: width 0.3s ease; }
.kpi-sub {
  display: flex; flex-wrap: wrap; gap: 16px; margin-top: 9px; padding-top: 8px;
  border-top: 1px dashed var(--graphite); font-size: 11px; color: var(--metal);
}
.kpi-sub b { color: var(--amber); font-variant-numeric: tabular-nums; }

/* Recent Turn Trace Table */
.trace-wrap { max-height: 230px; overflow-y: auto; }
table.trace { width: 100%; border-collapse: collapse; font-size: 11px; }
table.trace th {
  text-align: left; color: var(--ash); font-size: 10px; letter-spacing: 1px;
  padding: 4px 6px; border-bottom: 1px solid var(--graphite);
  position: sticky; top: 0; background: var(--ink2);
}
table.trace td {
  padding: 5px 6px; border-bottom: 1px solid rgba(74, 50, 24, 0.45);
  vertical-align: middle; font-variant-numeric: tabular-nums;
}
table.trace tr:hover td { background: rgba(255, 122, 0, 0.06); }
.badge {
  display: inline-block; padding: 1px 5px; font-size: 10px; font-weight: 700;
  letter-spacing: 0.7px; border: 1px solid transparent;
}
.b-00 { color: var(--metal); border-color: var(--graphite); }
.b-10 { color: var(--ink); background: var(--green); }
.b-01 { color: var(--ink); background: var(--amber); }
.b-11 { color: var(--bone); background: var(--purple); }
.b-sk { color: var(--ink); background: var(--cyan); }
.b-ps { color: var(--ash); border-color: var(--graphite); }
.q-preview { color: var(--metal); max-width: 240px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Right Column: Memory Bank */
.mem-controls {
  display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 8px;
}
.mem-controls input, .mem-controls select, .ops-form input, .ops-form select, .ops-form textarea {
  background: var(--ink); color: var(--bone);
  border: 1px solid var(--graphite); padding: 5px 8px;
  font-family: var(--mono); font-size: 11px; width: 100%;
}
.mem-controls input:focus, .mem-controls select:focus, .ops-form input:focus, .ops-form textarea:focus {
  outline: none; border-color: var(--orange);
}
.mem-search { grid-column: 1 / -1; }
.cat-strip { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
.cat-pill {
  font-size: 10px; padding: 1px 6px; border: 1px solid var(--graphite);
  color: var(--metal); cursor: pointer;
}
.cat-pill.active { border-color: var(--orange); color: var(--orange); background: rgba(255,122,0,0.12); }

.mem-list {
  display: flex; flex-direction: column; gap: 7px;
  max-height: 540px; overflow-y: auto; padding-right: 2px;
}
.mem-card {
  background: var(--ink);
  border: 1px solid var(--graphite);
  border-left: 3px solid var(--orange);
  padding: 7px 9px;
}
.mem-card.cat-fact_constraint { border-left-color: var(--red); }
.mem-card.cat-project_state { border-left-color: var(--orange); }
.mem-card.cat-user_preference { border-left-color: var(--cyan); }
.mem-card.cat-schedule_event { border-left-color: var(--green); }
.mem-card.cat-revision_update { border-left-color: var(--purple); }
.mem-card-top {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  font-size: 10px; color: var(--ash);
}
.mem-id { color: var(--amber); font-weight: 700; }
.mem-key { color: var(--bone); font-weight: 700; font-size: 11.5px; margin-top: 2px; }
.mem-val { color: var(--metal); font-size: 11px; margin-top: 2px; white-space: pre-wrap; word-break: break-word; }
.mem-tags { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 5px; }
.tag { font-size: 9.5px; color: var(--ash); border: 1px solid rgba(74,50,24,0.7); padding: 0 5px; }
.mem-actions { display: flex; gap: 6px; margin-top: 6px; }
.hist-box {
  margin-top: 6px; padding: 6px 8px;
  background: #0D0804; border: 1px dashed var(--graphite);
  font-size: 10.5px; color: var(--metal);
}
.ops-form {
  display: flex; flex-direction: column; gap: 6px;
  padding: 8px; margin-bottom: 10px;
  background: #0F0904; border: 1px solid var(--orange);
}
.ops-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }

/* Hazard offline banner */
.comm-lost {
  display: none;
  position: fixed; inset: 0; z-index: 900;
  background: rgba(5, 4, 3, 0.84);
  align-items: center; justify-content: center;
}
.comm-lost.show { display: flex; }
.hazard-box {
  border: 2px solid var(--red); background: var(--ink2);
  padding: 24px 36px; text-align: center;
  box-shadow: 0 0 40px rgba(255, 26, 26, 0.35);
}
.hazard-stripe {
  height: 10px; margin-bottom: 14px;
  background: repeating-linear-gradient(-45deg, var(--red) 0 12px, var(--ink) 12px 24px);
}
.hazard-box h2 { margin: 0 0 6px 0; color: var(--red); letter-spacing: 4px; font-size: 20px; }
.hazard-box p { margin: 0 0 14px 0; color: var(--bone); }

/* Bottom ticker */
.ticker {
  position: fixed; left: 0; right: 0; bottom: 0; z-index: 50;
  display: flex; align-items: center; gap: 12px;
  background: var(--ink); border-top: 1.5px solid var(--orange);
  padding: 5px 14px; font-size: 11px; color: var(--amber);
  letter-spacing: 1px; white-space: nowrap; overflow: hidden;
}
.ticker-lbl {
  background: var(--orange); color: var(--ink);
  font-weight: 700; padding: 1px 8px; font-size: 10px; letter-spacing: 1.5px;
}
.ticker-text { overflow: hidden; text-overflow: ellipsis; }
.empty { color: var(--ash); font-style: italic; padding: 10px 4px; }
.write-item { padding: 4px 0; border-bottom: 1px dashed rgba(74,50,24,0.5); font-size: 10.5px; color: var(--metal); }
</style>
</head>
<body>

<header class="topbar">
  <div class="title-tab">
    <span>01 LOOPED FOK</span>
    <span class="jp">推論記憶</span>
  </div>
  <div class="top-meta" id="topMeta">INITIALIZING TELEMETRY LINK...</div>
  <div class="top-controls">
    <span class="chip chip-warn" id="statusChip">SYNCING</span>
    <button class="btn btn-active" id="btnPoll" title="Toggle 2s live polling">POLL 2S</button>
    <button class="btn" id="btnRefresh">REFRESH</button>
    <button class="btn" id="btnAuth" style="display:none">AUTH KEY</button>
    <span style="color:var(--ash);font-size:11px;min-width:64px;text-align:right;" id="clock">--:--:--</span>
  </div>
</header>

<main class="wall">
  <!-- LEFT RAIL: MODEL & CARTRIDGE BAY -->
  <section class="col col-left">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>MODEL &amp; ENGINE</span><span class="jp">模型</span></div>
        <div class="panel-hdr-right" id="engineBadge">--</div>
      </div>
      <div class="panel-body">
        <div class="kv-grid" id="modelKv"></div>
        <div class="caps-row" id="capsRow"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>CARTRIDGE BAY</span><span class="jp">槽位</span></div>
        <div class="panel-hdr-right" id="skillsStatus">--</div>
      </div>
      <div class="panel-body">
        <div class="bank-meta" id="bankMeta"></div>
        <div class="cart-bar">
          <button class="cart-btn" id="btnToggleSkills">SKILLS: --</button>
          <select class="cart-sel" id="selPinSkill" title="Pin a GPU skill slot or use Pass-0 Auto">
            <option value="auto">ROUTE: AUTO PASS-0</option>
          </select>
          <button class="cart-btn" id="btnRescanCart" title="Rescan .fokpkg cartridge folder">RESCAN</button>
          <button class="cart-btn warn" id="btnClearSlots" title="Eject all skill & style cartridges (preserves Slot 0 Memory)">CLEAR SLOTS</button>
        </div>
        <div class="cart-msg" id="cartMsg"></div>
        <div class="slots-subhdr">
          <span>LOADED GPU SLOTS</span>
          <span id="slotUsageBadge">--</span>
        </div>
        <div class="slot-list" id="slotList"></div>
        <div class="shelf-hdr">
          <span>CARTRIDGE LIBRARY · .FOKPKG V2</span>
          <span id="shelfCount">0 BUNDLES</span>
        </div>
        <div class="shelf-list" id="shelfList"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>WRITE COMMITS</span><span class="jp">書込履歴</span></div>
        <div class="panel-hdr-right" id="pendingWritesBadge">PENDING 0</div>
      </div>
      <div class="panel-body" id="writesBox" style="max-height:190px;overflow-y:auto;"></div>
    </div>
  </section>

  <!-- CENTER HERO: INFERENCE FLOW + QUADRANT HARMONICS + TURN TRACE -->
  <section class="col col-center">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>INFERENCE FLOW</span><span class="jp">推論経路</span></div>
        <div class="panel-hdr-right" id="flowActiveBadge">IDLE · STANDBY</div>
      </div>
      <div class="flow-wrap">
        <canvas id="flowCanvas"></canvas>
      </div>
      <div class="flow-legend">
        <div class="leg-items">
          <span><i class="leg-dot" style="background:var(--orange)"></i>PRELUDE (0-5) / CORE</span>
          <span><i class="leg-dot" style="background:var(--amber)"></i>PASS-0 TAP [h11;h17]</span>
          <span><i class="leg-dot" style="background:var(--purple)"></i>CODA (18-23) + MLP64</span>
          <span><i class="leg-dot" style="background:var(--green)"></i>SLOT 0 MEMORY</span>
          <span><i class="leg-dot" style="background:var(--cyan)"></i><span id="legendSlotsLbl">SLOTS 1-15 SKILLS</span></span>
        </div>
        <span id="flowSchemeLbl">SCHEMATIC · INKLING2_LOOP (24 PHYS → 48 VISITS)</span>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>QUADRANT HARMONICS</span><span class="jp">四象限統計</span></div>
        <div class="panel-hdr-right" id="totalReqBadge">REQ 0</div>
      </div>
      <div class="panel-body">
        <div class="quad-grid" id="quadGrid"></div>
        <div class="kpi-sub" id="kpiSub"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>RECENT TURNS</span><span class="jp">推論記録</span></div>
        <div class="panel-hdr-right">LAST 24 EVENTS</div>
      </div>
      <div class="panel-body" style="padding:0;">
        <div class="trace-wrap">
          <table class="trace">
            <thead>
              <tr>
                <th>TIME</th>
                <th>ROUTE</th>
                <th>SLOT / CAT</th>
                <th>PROBE</th>
                <th>SCOPE</th>
                <th>QUERY</th>
              </tr>
            </thead>
            <tbody id="traceBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- RIGHT RAIL: MEMORY BANK -->
  <section class="col col-right">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-tab"><span>MEMORY BANK</span><span class="jp">記憶庫</span></div>
        <div class="panel-hdr-right">
          <span id="memCountLbl">0 ACTIVE</span>
          <button class="btn" id="btnOps" title="Unlock memory CRUD and cartridge bay write controls">OPS LOCKED</button>
        </div>
      </div>
      <div class="panel-body">
        <div id="opsAddWrap" style="display:none;">
          <form class="ops-form" id="addMemForm">
            <div style="font-size:10px;color:var(--orange);font-weight:700;letter-spacing:1.2px;">+ INJECT DURABLE MEMORY (POST /fok/memories)</div>
            <div class="ops-row">
              <select id="addCat">
                <option value="project_state">project_state</option>
                <option value="fact_constraint">fact_constraint</option>
                <option value="user_preference">user_preference</option>
                <option value="schedule_event">schedule_event</option>
                <option value="revision_update">revision_update</option>
              </select>
              <input id="addScope" placeholder="scope (default)" value="default" />
            </div>
            <div class="ops-row">
              <input id="addKey" placeholder="key (snake_case)" required />
              <input id="addTags" placeholder="tags (comma separated)" />
            </div>
            <textarea id="addVal" rows="2" placeholder="Exact durable fact, version, port, or constraint..." required></textarea>
            <div style="display:flex;justify-content:flex-end;gap:6px;">
              <button type="submit" class="btn btn-green">COMMIT MEMORY</button>
            </div>
          </form>
        </div>

        <div class="mem-controls">
          <input class="mem-search" id="memSearch" placeholder="FILTER BY KEY, VALUE, TAG, OR ID..." />
          <select id="scopeFilter"><option value="">ALL SCOPES</option></select>
          <select id="catFilter">
            <option value="">ALL CATEGORIES</option>
            <option value="project_state">project_state</option>
            <option value="fact_constraint">fact_constraint</option>
            <option value="user_preference">user_preference</option>
            <option value="schedule_event">schedule_event</option>
            <option value="revision_update">revision_update</option>
          </select>
        </div>

        <div class="cat-strip" id="catStrip"></div>
        <div class="mem-list" id="memList"></div>
      </div>
    </div>
  </section>
</main>

<footer class="ticker">
  <span class="ticker-lbl">LIVE TELEMETRY</span>
  <div class="ticker-text" id="tickerText">WAITING FOR FIRST TELEMETRY FRAME...</div>
</footer>

<div class="comm-lost" id="commLost">
  <div class="hazard-box">
    <div class="hazard-stripe"></div>
    <h2 id="commTitle">通信途絶 // COMM LOST</h2>
    <p id="commMsg">Unable to reach /fok/dashboard/snapshot.</p>
    <button class="btn btn-danger" id="btnRetry">RETRY LINK</button>
  </div>
</div>

<script>
(() => {
  const REQUIRE_AUTH = __REQUIRE_AUTH__;
  const HEX = {
    ink: '#050403', ink2: '#120C06', graphite: '#4A3218', ash: '#9C6A2E',
    bone: '#FFE9C8', metal: '#C8B8A0', orange: '#FF7A00', amber: '#FFB000',
    red: '#FF1A1A', green: '#39FF6A', cyan: '#00C8FF', purple: '#7A3CFF', lime: '#B6FF00',
  };
  const state = {
    snap: null,
    pollOn: true,
    opsUnlocked: false,
    lastSeq: 0,
    lastOkAt: Date.now(),
    expandedHist: {},
    apiKey: sessionStorage.getItem('fok_api_key') || '',
    packets: [],       // real-signal animated packets along the 3D serpentine flow
    activePulse: null, // {ts, didRead, didWrite, skillSlot, skillName, surfaced, inPass, quadrant}
    draggingCartridge: null, // {name, scale} during drag-and-drop onto a GPU slot
    draggingSlot: null,      // {slot, name} during drag-out of a GPU slot to eject
  };

  if (REQUIRE_AUTH) document.getElementById('btnAuth').style.display = 'inline-block';

  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const pad2 = (n) => String(Math.max(0, Math.floor(n))).padStart(2, '0');
  const hms = (ts) => {
    if (!ts) return '--:--:--';
    const d = new Date(ts * 1000);
    return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  };
  const fmtUptime = (s) => {
    const sec = Math.max(0, Math.floor(s || 0));
    const d = Math.floor(sec / 86400), h = Math.floor((sec % 86400) / 3600), m = Math.floor((sec % 3600) / 60);
    return d > 0 ? `${d}D ${h}H ${m}M` : `${h}H ${m}M ${sec % 60}S`;
  };

  function authHeaders(extra = {}) {
    const h = Object.assign({ 'Accept': 'application/json' }, extra);
    if (state.apiKey) h['Authorization'] = `Bearer ${state.apiKey}`;
    return h;
  }

  function promptKey() {
    const k = window.prompt('Enter Bearer API Key for Looped FOK proxy:', state.apiKey);
    if (k !== null) {
      state.apiKey = k.trim();
      sessionStorage.setItem('fok_api_key', state.apiKey);
      fetchSnapshot();
    }
  }
  document.getElementById('btnAuth').addEventListener('click', promptKey);

  // =========================================================================
  // 3D-Projected Looped FOK Inference Flow Canvas (adapted from NERV kit/flow.ts)
  // =========================================================================
  const canvas = document.getElementById('flowCanvas');
  const ctx = canvas.getContext('2d');
  let flowGeom = null;

  function buildFlowGeometry(w, h, slots) {
    // 48-visit Inkling 2 Mini topology grouped into readable visual stages along 3D serpentine rows:
    // Row 0: PRELUDE (6) + PASS 0 (12)  [blocks 0..17, tap at 11 & 17]
    // Row 1: PASS 1 (12) + PASS 2 (12)  [blocks 18..41, taps at 35 & 41]
    // Row 2: CODA (6) + MLP64 GATE + CARTRIDGE BAY (slots) + LM_HEAD
    const nodes = [];
    // 24 compact representative blocks (2 visits per block -> clean, crisp at any screen width)
    // Prelude: 3 blocks (L0-1, L2-3, L4-5)
    for (let i = 0; i < 3; i++) nodes.push({ kind: 'PRE', stage: 'PRELUDE', label: `L${i*2}-${i*2+1}`, col: HEX.orange });
    // Pass 0: 6 blocks (L6-7 .. L16-17), highlight block idx 5 (h11) and 8 (h17)
    for (let i = 0; i < 6; i++) nodes.push({ kind: 'P0', stage: 'PASS 0', label: i === 2 ? 'h11' : (i === 5 ? 'h17' : `P0.${i}`), col: (i === 2 || i === 5) ? HEX.amber : HEX.orange, tap: (i === 2 || i === 5) });
    // Pass 1: 6 blocks (looped core pass 1)
    for (let i = 0; i < 6; i++) nodes.push({ kind: 'P1', stage: 'PASS 1', label: `P1.${i}`, col: HEX.orange });
    // Pass 2: 6 blocks (looped core pass 2, taps at h41, h47)
    for (let i = 0; i < 6; i++) nodes.push({ kind: 'P2', stage: 'PASS 2', label: i === 2 ? 'h41' : (i === 5 ? 'h47' : `P2.${i}`), col: (i === 2 || i === 5) ? HEX.amber : HEX.orange, tap: (i === 2 || i === 5) });
    // Coda: 3 blocks (L18-19, L20-21, L22-23)
    for (let i = 0; i < 3; i++) nodes.push({ kind: 'CODA', stage: 'CODA', label: `C${18+i*2}`, col: HEX.purple });
    // System-2 Coda Gate + Result Norm
    nodes.push({ kind: 'GATE', stage: 'SYS-2', label: 'MLP64', col: HEX.purple, special: true });
    // Post-Coda Cartridge Bay node
    nodes.push({ kind: 'BAY', stage: 'SWIGLU', label: 'SLOTS', col: HEX.cyan, special: true });
    // LM Head
    nodes.push({ kind: 'HEAD', stage: 'OUT', label: 'HEAD', col: HEX.bone, special: true });

    const cols = 9;
    const count = nodes.length; // 27 nodes -> 3 clean serpentine rows of 9!
    const rows = Math.ceil(count / cols);
    const pointFor = (i) => {
      const r = Math.floor(i / cols), c = i % cols;
      const x = ((r % 2 ? cols - 1 - c : c) - (cols - 1) / 2) * 3.15;
      const y = ((rows - 1) / 2 - r) * 4.55;
      const z = Math.sin(i * 0.6) * 1.15;
      return [x, y, z];
    };
    const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
    const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0]/l, a[1]/l, a[2]/l]; };
    const eye = [7.5, 6.2, 34.0], target = [0.2, -0.3, 0];
    const fwd = norm(sub(target, eye)), right = norm(cross(fwd, [0,1,0])), up = cross(right, fwd);
    const f = 1 / Math.tan((40 * Math.PI) / 360);
    const cam = (p) => {
      const d = sub(p, eye);
      const x = d[0]*right[0] + d[1]*right[1] + d[2]*right[2];
      const y = d[0]*up[0] + d[1]*up[1] + d[2]*up[2];
      const z = d[0]*fwd[0] + d[1]*fwd[1] + d[2]*fwd[2];
      return [(x*f)/z, (y*f)/z, z];
    };

    const world = nodes.map((_, i) => pointFor(i));
    const BOX = [1.85, 1.55, 0.52];
    const raw = world.map((c, idx) => {
      const bx = nodes[idx].special ? 2.2 : BOX[0];
      const by = nodes[idx].special ? 1.85 : BOX[1];
      const corners = [];
      for (const sx of [-1,1]) for (const sy of [-1,1]) for (const sz of [-1,1]) {
        corners.push([c[0] + sx*bx/2, c[1] + sy*by/2, c[2] + sz*BOX[2]/2]);
      }
      return { c: cam(c), corners: corners.map(cam) };
    });

    const rawLinks = world.slice(1).map((b, k) => {
      const a = world[k], d = sub(b, a);
      const p1 = [a[0]+d[0]*0.35, a[1]+d[1]*0.35, a[2]+d[2]*0.35 + 0.9];
      const p2 = [b[0]-d[0]*0.35, b[1]-d[1]*0.35, b[2]-d[2]*0.35 + 0.9];
      const pts = [];
      for (let s = 0; s <= 10; s++) {
        const t = s / 10, u = 1 - t;
        pts.push(cam([0,1,2].map(j => u*u*u*a[j] + 3*u*u*t*p1[j] + 3*u*t*t*p2[j] + t*t*t*b[j])));
      }
      return pts;
    });

    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const r of raw) for (const p of r.corners) {
      x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
      y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
    }
    const padX = 56, padY = 44;
    const sc = Math.min((w - 2*padX) / (x1 - x0), (h - 2*padY) / (y1 - y0));
    const ox = w/2 - ((x0 + x1)/2)*sc;
    const oy = h/2 + ((y0 + y1)/2)*sc - 4;
    const to2 = (p) => [ox + p[0]*sc, oy - p[1]*sc];

    const E = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
    const blocks = raw.map((r, i) => {
      const c2 = r.corners.map(to2);
      return {
        i, ...nodes[i], center: to2(r.c), depth: r.c[2],
        front: [c2[1], c2[5], c2[7], c2[3]],
        edges: E.map(([a,b]) => [c2[a], c2[b]]),
        labelPt: [to2(r.c)[0], Math.max(c2[0][1], c2[1][1], c2[4][1], c2[5][1]) + 11],
      };
    });
    const links = rawLinks.map(l => l.map(to2));
    const path = [blocks[0].center];
    for (const l of links) path.push(...l.slice(1));
    let acc = 0;
    const pathLen = path.map((p, i) => i ? (acc += Math.hypot(p[0]-path[i-1][0], p[1]-path[i-1][1])) : 0);
    return { w, h, blocks, links, path, pathLen, totalLen: acc, slots: slots || [] };
  }

  function pointAt(g, u) {
    const d = Math.max(0, Math.min(1, u)) * g.totalLen;
    let k = 1;
    while (k < g.pathLen.length - 1 && g.pathLen[k] < d) k++;
    const a = g.path[k - 1], b = g.path[k];
    const span = (g.pathLen[k] - g.pathLen[k - 1]) || 1;
    const t = (d - g.pathLen[k - 1]) / span;
    return [a[0] + (b[0] - a[0])*t, a[1] + (b[1] - a[1])*t];
  }

  function spawnRealTurnPackets(turn) {
    const now = performance.now();
    let col = HEX.orange;
    let count = 3;
    if (turn.skill) { col = HEX.cyan; count = 5; }
    else if (turn.did_read && turn.did_write) { col = HEX.purple; count = 6; }
    else if (turn.did_read) { col = HEX.green; count = 5; }
    else if (turn.did_write) { col = HEX.amber; count = 4; }
    for (let i = 0; i < count; i++) {
      state.packets.push({ t0: now + i * 160, dur: 1750, col, turn });
    }
    state.activePulse = {
      ts: now,
      didRead: !!turn.did_read,
      didWrite: !!turn.did_write,
      skillSlot: turn.skill_slot,
      skillName: turn.skill,
      inPass: !!turn.in_pass,
      quadrant: turn.quadrant,
      surfaced: (turn.surfaced_ids || []).length,
    };
  }

  function resizeFlow() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(320, Math.floor(rect.width * dpr));
    canvas.height = Math.max(240, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    flowGeom = buildFlowGeometry(rect.width, rect.height, state.snap?.manifest?.slots || []);
  }
  window.addEventListener('resize', resizeFlow);

  function drawFlow(now) {
    if (!flowGeom) resizeFlow();
    const g = flowGeom;
    ctx.clearRect(0, 0, g.w, g.h);

    // Subtle blueprint coordinate grid
    ctx.save();
    ctx.strokeStyle = 'rgba(74, 50, 24, 0.22)';
    ctx.lineWidth = 1;
    for (let x = 24; x < g.w; x += 48) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, g.h); ctx.stroke(); }
    for (let y = 24; y < g.h; y += 48) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(g.w, y); ctx.stroke(); }
    ctx.restore();

    const pulse = state.activePulse;
    const pulseAge = pulse ? (now - pulse.ts) : Infinity;
    const pulseGlow = pulse && pulseAge < 6500 ? Math.max(0, 1 - pulseAge / 6500) : 0;

    // Curved links between consecutive blocks
    ctx.save();
    ctx.lineJoin = 'round';
    g.links.forEach((l, i) => {
      const col = g.blocks[i + 1].col;
      ctx.beginPath();
      l.forEach(([x, y], j) => j ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.strokeStyle = col + '28';
      ctx.lineWidth = 4.5;
      ctx.stroke();
      ctx.strokeStyle = col + '88';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    });

    // Cross-pass FOK priming arc (Pass-0 h17 [idx 8] -> Pass-1 [idx 9] & Pass-2 [idx 15] -> Coda MLP64 [idx 24])
    const bH17 = g.blocks[8], bP2 = g.blocks[15], bGate = g.blocks[24], bBay = g.blocks[25];
    const readHot = pulse && pulse.didRead ? pulseGlow : 0;
    const skillHot = pulse && pulse.skillName ? pulseGlow : 0;

    // Priming arc (+0.35 * v_oracle)
    ctx.beginPath();
    ctx.moveTo(bH17.center[0], bH17.center[1]);
    ctx.quadraticCurveTo(bH17.center[0] + 45, (bH17.center[1] + bP2.center[1]) / 2, bP2.center[0], bP2.center[1]);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = readHot > 0.05 ? `rgba(57, 255, 106, ${0.35 + 0.65 * readHot})` : 'rgba(255, 176, 0, 0.25)';
    ctx.lineWidth = readHot > 0.05 ? 2.4 : 1.1;
    ctx.stroke();
    ctx.setLineDash([]);

    // Skill direct bypass arc (Pass-0 h17 -> Post-Coda Bay)
    ctx.beginPath();
    ctx.moveTo(bH17.center[0], bH17.center[1]);
    ctx.bezierCurveTo(g.w - 30, bH17.center[1] + 50, g.w - 30, bBay.center[1] - 40, bBay.center[0], bBay.center[1]);
    ctx.setLineDash([3, 5]);
    ctx.strokeStyle = skillHot > 0.05 ? `rgba(0, 200, 255, ${0.35 + 0.65 * skillHot})` : 'rgba(0, 200, 255, 0.16)';
    ctx.lineWidth = skillHot > 0.05 ? 2.5 : 1;
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw 3D wireframe blocks back-to-front
    const order = [...g.blocks].sort((a, b) => b.depth - a.depth);
    for (const b of order) {
      let fillAlpha = '16';
      let strokeCol = b.col;
      if (b.kind === 'GATE' && readHot > 0.05) { strokeCol = HEX.green; fillAlpha = '44'; }
      if (b.kind === 'BAY' && pulseGlow > 0.05) {
        if (pulse.skillName) { strokeCol = HEX.cyan; fillAlpha = '55'; }
        else if (pulse.didRead || pulse.didWrite) { strokeCol = HEX.green; fillAlpha = '55'; }
      }
      ctx.beginPath();
      b.front.forEach(([x, y], j) => j ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.closePath();
      ctx.fillStyle = strokeCol + fillAlpha;
      ctx.fill();

      ctx.strokeStyle = strokeCol + 'CC';
      ctx.lineWidth = b.special || b.tap ? 1.5 : 0.9;
      for (const [p1, p2] of b.edges) {
        ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
      }
      // Subtle label on key landmarks
      if (b.special || b.tap || b.i === 0 || b.i === 9 || b.i === 15 || b.i === 21) {
        ctx.font = '600 9.5px ' + getComputedStyle(document.body).fontFamily;
        ctx.textAlign = 'center';
        ctx.fillStyle = b.special || b.tap ? HEX.bone : HEX.ash;
        ctx.fillText(b.label, b.labelPt[0], b.labelPt[1]);
      }
    }

    // Active turn HUD callouts inside canvas (strictly bound to real last turn)
    ctx.font = '700 10.5px ' + getComputedStyle(document.body).fontFamily;
    ctx.textAlign = 'left';
    ctx.fillStyle = HEX.ash;
    ctx.fillText('PASS-0 PROBE  [h11; h17] → READ / WRITE / SKILL', 14, 20);
    if (pulse && pulseGlow > 0.02) {
      const msg = pulse.skillName
        ? `ACTIVE CARTRIDGE: SLOT ${pulse.skillSlot} ${pulse.skillName.toUpperCase()}${pulse.inPass ? ' · 0-REPLAY IN-PASS' : ' · KV REPLAY'}`
        : (pulse.didRead || pulse.didWrite)
          ? `QUADRANT ${pulse.quadrant} · SLOT 0 MEMORY${pulse.surfaced ? ` · +${pulse.surfaced} SURFACED` : ''}`
          : `QUADRANT (0,0) · 100% SILENT BIT-EXACT`;
      ctx.fillStyle = pulse.skillName ? HEX.cyan : (pulse.didRead ? HEX.green : (pulse.didWrite ? HEX.amber : HEX.bone));
      ctx.textAlign = 'right';
      ctx.fillText(msg, g.w - 14, 20);
    }

    // Real travelling packets
    state.packets = state.packets.filter((pk) => now - pk.t0 < pk.dur);
    for (const pk of state.packets) {
      const u = (now - pk.t0) / pk.dur;
      if (u < 0 || u > 1) continue;
      const [px, py] = pointAt(g, u);
      const grad = ctx.createRadialGradient(px, py, 1, px, py, 14);
      grad.addColorStop(0, pk.col);
      grad.addColorStop(0.4, pk.col + '88');
      grad.addColorStop(1, pk.col + '00');
      ctx.fillStyle = grad;
      ctx.beginPath(); ctx.arc(px, py, 14, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = HEX.bone;
      ctx.beginPath(); ctx.arc(px, py, 2.6, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
    requestAnimationFrame(drawFlow);
  }
  requestAnimationFrame(drawFlow);

  // =========================================================================
  // Render Snapshot -> Panels
  // =========================================================================
  function render(snap) {
    state.snap = snap;
    const eng = snap.engine || {};
    const up = snap.upstream || {};
    const tel = snap.telemetry || {};
    const man = snap.manifest || {};
    const memSum = snap.memory_summary || {};
    const turns = tel.recent_turns || [];

    // Trigger real-signal flow packets whenever a new turn seq arrives
    if ((tel.seq || 0) > state.lastSeq) {
      const fresh = turns.filter((t) => t.seq > state.lastSeq);
      state.lastSeq = tel.seq || state.lastSeq;
      if (fresh.length) spawnRealTurnPackets(fresh[fresh.length - 1]);
    }

    // Top bar
    const isOk = snap.status === 'ok';
    const sc = document.getElementById('statusChip');
    sc.className = 'chip ' + (isOk ? 'chip-ok' : 'chip-err');
    sc.textContent = isOk ? 'ONLINE 承認' : 'DEGRADED 警戒';

    document.getElementById('topMeta').textContent =
      `ENGINE ${(eng.name || '?').toUpperCase()}  //  MODEL ${snap.public_model}  //  ${memSum.total_active || 0} ACTIVE MEMORIES  //  ${(man.slots || []).length} CARTRIDGE SLOTS  //  UPTIME ${fmtUptime(tel.uptime_s)}`;

    // Left: Model & Engine
    document.getElementById('engineBadge').textContent = (eng.name || 'UNKNOWN').toUpperCase();
    const kvRows = [
      ['ENGINE', (eng.name || '—').toUpperCase()],
      ['PUBLIC ID', snap.public_model || '—'],
      ['UPSTREAM', snap.upstream_model || '—'],
      ['STORE', snap.store_backend || '—'],
      ['HEALTH', up.ok ? `READY${up.latency_ms != null ? ` (${up.latency_ms} MS)` : ''}` : `ERR: ${up.error || 'DOWN'}`],
      ['UPTIME', fmtUptime(tel.uptime_s)],
    ];
    if (up.active_memory_gb != null) kvRows.push(['METAL MEM', `${up.active_memory_gb} GB (${up.device || 'GPU'})`]);
    if (snap.store_path) kvRows.push(['DB PATH', snap.store_path]);
    document.getElementById('modelKv').innerHTML = kvRows.map(
      ([k, v]) => `<div class="kv-k">${esc(k)}</div><div class="kv-v">${esc(v)}</div>`
    ).join('');

    const caps = [
      [eng.supports_native_skill_activation ? '0-REPLAY IN-PASS SKILLS' : 'SENTINEL SKILL GATE', eng.supports_native_skill_activation ? 'cyan' : 'on'],
      ['HOT-SWAP GPU', eng.supports_hot_swap ? 'cyan' : ''],
      ['KV PREFIX CACHE', eng.supports_prefix_cache ? 'on' : ''],
      ['AUTO-LEARN', snap.auto_learn ? 'on' : ''],
      ['MULTIMODAL PASSTHROUGH', eng.supports_multimodal ? 'on' : ''],
      ['FAIL-CLOSED SCOPE', 'on'],
    ];
    document.getElementById('capsRow').innerHTML = caps.map(
      ([lbl, cls]) => `<span class="cap-pill ${cls}">${esc(lbl)}</span>`
    ).join('');

    // Left: Cartridge Bay + Hot-Swap Shelf
    const cart = snap.cartridges || {};
    const routeState = (snap.upstream && snap.upstream.registration) || '';
    document.getElementById('skillsStatus').textContent = cart.swap_in_progress
      ? 'SWAPPING GPU...'
      : (routeState && routeState !== 'ready'
        ? `LOOM: ${routeState.toUpperCase()}`
        : (snap.enable_skills ? 'STAGE H ARMED' : 'SKILLS STANDBY'));
    if (cart.last_swap_error) {
      const e = cart.last_swap_error;
      const cm = document.getElementById('cartMsg');
      cm.style.color = 'var(--red)';
      cm.textContent = `SWAP ERR (${(e.cartridge || '').toUpperCase()}→S${e.slot}): ${String(e.error || '').slice(0, 72)}`;
    } else if (cart.bank_audit && cart.bank_audit.reconciled && cart.bank_audit.reconciled.length) {
      const cm = document.getElementById('cartMsg');
      if (!cm.textContent) {
        cm.style.color = 'var(--amber)';
        cm.textContent = `SYNCED ${cart.bank_audit.reconciled.length} SLOT(S) FROM LIVE BANK`;
      }
    }
    document.getElementById('bankMeta').innerHTML =
      `<span>BANK: ${esc((man.name || 'DEFAULT').toUpperCase())}</span><span>α=${man.alpha ?? 0.35} · ${esc((man.reader || 'mlp').toUpperCase())} · S=${man.scope ?? 6}</span>`;

    const btnSk = document.getElementById('btnToggleSkills');
    btnSk.textContent = snap.enable_skills ? 'SKILLS: ARMED' : 'SKILLS: STANDBY';
    btnSk.className = 'cart-btn' + (snap.enable_skills ? ' on' : '');

    const slots = (man.slots || []).slice().sort((a, b) => a.slot - b.slot);
    const selPin = document.getElementById('selPinSkill');
    const curPin = cart.pinned_skill || 'auto';
    if (document.activeElement !== selPin) {
      const pinOpts = [
        '<option value="auto">ROUTE: AUTO PASS-0</option>',
        '<option value="off">ROUTE: SKILLS OFF</option>',
        ...slots.filter((s) => s.slot > 0).map((s) => `<option value="${esc(s.name)}">PIN: S${s.slot} ${esc(s.name.toUpperCase())}</option>`),
      ];
      selPin.innerHTML = pinOpts.join('');
      selPin.value = curPin;
    }

    const maxSlots = Math.max(4, Number(cart.max_slots || 4));
    const slotByNum = new Map(slots.map((s) => [Number(s.slot), s]));
    const shelf = cart.shelf || [];
    const shelfByName = new Map(shelf.map((c) => [c.name, c]));
    const canHotSwap = !!cart.supports_hot_swap && !cart.swap_in_progress;

    const legSlots = document.getElementById('legendSlotsLbl');
    if (legSlots) legSlots.textContent = `SLOTS 1-${maxSlots - 1} SKILLS${maxSlots >= 16 ? ' / STYLE' : ''}`;
    const slotUsageBadge = document.getElementById('slotUsageBadge');
    if (slotUsageBadge) {
      slotUsageBadge.textContent = `${slots.length} / ${maxSlots} ACTIVE` + (canHotSwap ? ' · DROP READY' : '');
    }
    const nonMemCount = slots.filter((s) => s.slot > 0 && s.name !== 'memory').length;
    const btnClear = document.getElementById('btnClearSlots');
    if (btnClear) btnClear.disabled = !canHotSwap || nonMemCount === 0;

    const lastTurn = turns.length ? turns[turns.length - 1] : null;
    const skCounts = tel.skill_dispatches || {};
    const mountedRefSet = new Set((cart.mounted_references || []).map((r) => r.name));
    const slotListEl = document.getElementById('slotList');
    if (!state.draggingCartridge && !state.draggingSlot && !slotListEl.querySelector('input:focus, input:active')) {
      const occupiedHtml = slots.map((sp) => {
        const isMem = sp.name === 'memory' || sp.slot === 0;
        const active = isMem ? true : !!snap.enable_skills;
        const count = isMem ? (tel.memory_slot_dispatches || 0) : (skCounts[sp.name] || 0);
        const isHot = lastTurn && (
          (isMem && (lastTurn.did_read || lastTurn.did_write)) ||
          (!isMem && lastTurn.skill === sp.name)
        );
        const isStyleSlot = maxSlots >= 16 && sp.slot >= 13;
        const canDragOut = !isMem && canHotSwap;
        const cls = ['slot-card', isMem ? 'slot-mem' : 'slot-skill', !isMem ? 'drop-target' : '', canDragOut ? 'slot-draggable' : '', !active ? 'slot-off' : '', isHot ? 'slot-hot' : ''].filter(Boolean).join(' ');
        const routeTag = isMem
          ? 'MEM ACTIVE (R|W)'
          : (eng.supports_native_skill_activation ? 'PASS-0 IN-PASS' : (sp.sentinel_token || 'HEADER ONLY'));
        const refTag = mountedRefSet.has(sp.name) ? '<span style="color:var(--green);font-size:9px;margin-left:5px;">+REF</span>' : '';
        const metaCart = shelfByName.get(sp.name);
        const gateTag = metaCart && metaCart.has_tok_gate ? '<span style="color:var(--amber);font-size:9px;margin-left:5px;">+GATE</span>' : '';
        const scVal = Number(sp.scale ?? 1).toFixed(2);
        const dropAttr = !isMem ? ` data-drop-slot="${sp.slot}" title="Drop a cartridge here to replace Slot ${sp.slot} · Drag down to library or click ✕ to eject"` : '';
        const dragOutAttr = canDragOut ? ` draggable="true" data-drag-slot="${sp.slot}" data-drag-slot-name="${esc(sp.name)}"` : '';
        const slotLbl = isStyleSlot ? `S${sp.slot} · STYLE` : `SLOT ${sp.slot}`;
        const ejectBtn = !isMem
          ? `<button class="slot-eject" ${canHotSwap ? '' : 'disabled'} data-act="eject-slot" data-slot="${sp.slot}" data-name="${esc(sp.name)}" title="Eject ${esc(sp.name)} from Slot ${sp.slot}">✕</button>`
          : '';
        return `
          <div class="${cls}"${dropAttr}${dragOutAttr}>
            <div class="slot-top">
              <span class="slot-name">${canDragOut ? '<span class="drag-grip" aria-hidden="true">⋮⋮</span>' : ''}${esc(sp.name)}${refTag}${gateTag}</span>
              <span class="slot-top-right"><span class="slot-num">${slotLbl}</span>${ejectBtn}</span>
            </div>
            <div class="slot-stats">
              <span>SCALE <b id="scLbl_${sp.slot}">${scVal}×</b> · ${esc(routeTag)}</span>
              <span class="slot-count">${count} HIT${count === 1 ? '' : 'S'}</span>
            </div>
            <div class="slot-ctrl">
              <span>0.0</span>
              <input type="range" class="slot-slider" min="0" max="1.15" step="0.05" value="${scVal}" data-slot="${sp.slot}" />
              <span>1.15</span>
            </div>
            ${sp.description ? `<div class="slot-desc">${esc(sp.description)}</div>` : ''}
          </div>
        `;
      }).join('');

      const emptySlots = [];
      for (let s = 1; s < maxSlots; s++) {
        if (!slotByNum.has(s)) emptySlots.push(s);
      }
      const emptyBaysHtml = emptySlots.length ? `
        <div class="empty-bays">
          <div class="empty-bays-hdr">
            <span>OPEN GPU BAYS (${emptySlots.length})</span>
            <span>${canHotSwap ? 'DRAG CARTRIDGE HERE' : 'STANDBY'}</span>
          </div>
          <div class="empty-bays-grid">
            ${emptySlots.map((s) => {
              const isStyle = maxSlots >= 16 && s >= 13;
              const lbl = isStyle ? `+ S${s} STYLE` : `+ S${s}`;
              return `<div class="empty-bay-chip${isStyle ? ' style-bay' : ''}" data-drop-slot="${s}" title="Drop a cartridge here to load into Slot ${s}${isStyle ? ' (Style Layer)' : ''}">${lbl}</div>`;
            }).join('')}
          </div>
        </div>
      ` : '';

      slotListEl.innerHTML = occupiedHtml + emptyBaysHtml;
    }

    document.getElementById('shelfCount').textContent = `${shelf.length} BUNDLE${shelf.length === 1 ? '' : 'S'}`;
    const shelfEl = document.getElementById('shelfList');
    if (!state.draggingCartridge && !state.draggingSlot && !shelfEl.querySelector('select:focus')) {
      const firstEmptyDomain = (() => {
        const limit = maxSlots >= 16 ? 12 : (maxSlots - 1);
        for (let s = 1; s <= limit; s++) if (!slotByNum.has(s)) return s;
        for (let s = 1; s < maxSlots; s++) if (!slotByNum.has(s)) return s;
        return 1;
      })();
      const firstEmptyStyle = (() => {
        if (maxSlots >= 16) {
          for (let s = 13; s < maxSlots; s++) if (!slotByNum.has(s)) return s;
        }
        return firstEmptyDomain;
      })();
      shelfEl.innerHTML = shelf.length ? shelf.map((c) => {
        const sz = c.size_bytes >= 1048576 ? `${(c.size_bytes / 1048576).toFixed(1)} MB` : `${(c.size_bytes / 1024).toFixed(1)} KB`;
        const loadedBadge = c.gpu_slot ? `<span style="color:var(--cyan);margin-left:5px;">[S${c.gpu_slot}]</span>` : '';
        const refBadge = c.ref_mounted ? `<span style="color:var(--green);margin-left:5px;">[REF:${c.ref_cards}]</span>` : '';
        const gateBadge = c.has_tok_gate ? `<span style="color:var(--amber);margin-left:5px;">[GATE]</span>` : '';
        const canDrag = !!c.has_adapter && canHotSwap;
        let btns = '';
        if (c.has_memories) {
          btns += c.ref_mounted
            ? `<button class="cart-btn ref-on" data-act="unmount-ref" data-name="${esc(c.name)}">UNMOUNT REF</button>`
            : `<button class="cart-btn" data-act="mount-ref" data-name="${esc(c.name)}">MOUNT REF</button>`;
        }
        if (c.has_adapter) {
          const defaultSlot = c.gpu_slot || (c.kind === 'style' ? firstEmptyStyle : firstEmptyDomain);
          let opts = '';
          for (let s = 1; s < maxSlots; s++) {
            const occ = slotByNum.get(s);
            const tag = occ ? `S${s} (${occ.name})` : (maxSlots >= 16 && s >= 13 ? `S${s} · STYLE` : `S${s} · OPEN`);
            opts += `<option value="${s}"${s === defaultSlot ? ' selected' : ''}>${esc(tag)}</option>`;
          }
          btns += `<select class="cart-sel shelf-slot-sel" data-slot-for="${esc(c.name)}" ${canHotSwap ? '' : 'disabled'} title="Pick target GPU slot (or drag this card onto a slot above)">${opts}</select>`;
          btns += `<button class="cart-btn ${c.gpu_slot ? 'on' : ''}" ${canHotSwap ? '' : 'disabled'} data-act="swap-slot-sel" data-name="${esc(c.name)}" data-scale="${c.recommended_scale}">LOAD</button>`;
        }
        return `
          <div class="shelf-item${canDrag ? ' draggable' : ''}" ${canDrag ? `draggable="true" data-drag-name="${esc(c.name)}" data-drag-scale="${c.recommended_scale}" title="Drag onto any GPU slot above to hot-swap"` : ''}>
            <div class="shelf-top">
              <span class="shelf-name">${canDrag ? '<span class="drag-grip" aria-hidden="true">⋮⋮</span>' : ''}${esc(c.name)}${loadedBadge}${refBadge}${gateBadge}</span>
              <span class="shelf-kind k-${esc(c.kind)}">${esc(c.kind.replace('_', ' '))} · ${sz}</span>
            </div>
            ${c.description ? `<div class="slot-desc">${esc(c.description)}</div>` : ''}
            <div class="shelf-actions">${btns || '<span style="color:var(--red)">UNVERIFIED</span>'}</div>
          </div>
        `;
      }).join('') : '<div class="empty">NO .FOKPKG BUNDLES IN CARTRIDGE DIR</div>';
    }

    // Left: Recent Writes
    document.getElementById('pendingWritesBadge').textContent = `PENDING ${snap.pending_writes || 0}`;
    const writes = (tel.recent_writes || []).slice().reverse();
    document.getElementById('writesBox').innerHTML = writes.length
      ? writes.map((w) => {
          const ops = w.error ? `<span style="color:var(--red)">ERR: ${esc(w.error)}</span>` : esc((w.applied || []).join(', ') || '[]');
          return `<div class="write-item"><span style="color:var(--amber)">${hms(w.ts)}</span> [${esc(w.source)}] <span style="color:var(--green)">${ops}</span> <span style="color:var(--ash)">(${w.elapsed_ms ?? 0}ms · ${esc(w.scope || 'default')})</span></div>`;
        }).join('')
      : '<div class="empty">NO WRITE-FOK COMMITS SINCE STARTUP</div>';

    // Center: Flow badge + Quadrant Harmonics
    const flowBadge = document.getElementById('flowActiveBadge');
    if (lastTurn) {
      flowBadge.textContent = lastTurn.skill
        ? `LAST: SKILL ${lastTurn.skill.toUpperCase()} (${lastTurn.probe_ms} MS)`
        : (lastTurn.quadrant ? `LAST: ${lastTurn.quadrant} (${lastTurn.probe_ms} MS)` : `LAST: PASSTHROUGH (${lastTurn.reason})`);
    } else {
      flowBadge.textContent = 'IDLE · STANDBY';
    }

    const q = tel.quadrants || {};
    const qTot = Math.max(1, (q['(0,0)']||0) + (q['(1,0)']||0) + (q['(0,1)']||0) + (q['(1,1)']||0));
    const qDefs = [
      ['(0,0)', 'SILENT BIT-EXACT', HEX.bone],
      ['(1,0)', 'READ DEREF', HEX.green],
      ['(0,1)', 'WRITE COMMIT', HEX.amber],
      ['(1,1)', 'DUAL READ+WRITE', HEX.purple],
    ];
    document.getElementById('totalReqBadge').textContent = `REQ ${tel.total_requests || 0}`;
    document.getElementById('quadGrid').innerHTML = qDefs.map(([code, lbl, col]) => {
      const val = q[code] || 0;
      const pct = Math.round((val / qTot) * 100);
      return `
        <div class="q-box">
          <div class="q-lbl"><span>${code}</span><span>${pct}%</span></div>
          <div class="q-val" style="color:${col}">${val}</div>
          <div style="font-size:9.5px;color:var(--metal);margin-bottom:4px;">${lbl}</div>
          <div class="q-bar-bg"><div class="q-bar-fill" style="width:${pct}%;background:${col}"></div></div>
        </div>
      `;
    }).join('');
    document.getElementById('kpiSub').innerHTML =
      `<span>AVG PROBE: <b>${tel.avg_probe_latency_ms ?? 0} MS</b></span>` +
      `<span>PASSTHROUGH (TOOL/AUX): <b>${tel.passthrough_requests || 0}</b></span>` +
      `<span>UPSTREAM ERR: <b style="color:${tel.upstream_errors ? 'var(--red)' : 'var(--green)'}">${tel.upstream_errors || 0}</b></span>` +
      `<span>CLIENT CANCEL: <b>${tel.client_disconnects || 0}</b></span>`;

    // Center: Recent Turn Trace
    const tbody = document.getElementById('traceBody');
    const revTurns = turns.slice().reverse();
    tbody.innerHTML = revTurns.length
      ? revTurns.map((t) => {
          let routeBadge = '<span class="badge b-ps">PASS</span>';
          if (t.kind === 'probe') {
            if (t.skill) routeBadge = `<span class="badge b-sk">SKILL:${esc(t.skill.toUpperCase())}</span>`;
            else if (t.quadrant === '(1,0)') routeBadge = '<span class="badge b-10">(1,0) READ</span>';
            else if (t.quadrant === '(0,1)') routeBadge = '<span class="badge b-01">(0,1) WRITE</span>';
            else if (t.quadrant === '(1,1)') routeBadge = '<span class="badge b-11">(1,1) DUAL</span>';
            else routeBadge = '<span class="badge b-00">(0,0) SILENT</span>';
          }
          const detail = t.skill
            ? `S${t.skill_slot}${t.in_pass ? ' 0-REP' : ''}`
            : (t.did_read ? `${esc(t.category || '')} +${(t.surfaced_ids||[]).length}` : (t.did_write ? 'SLOT 0' : (t.reason || '—')));
          return `
            <tr>
              <td style="color:var(--ash)">${hms(t.ts)}</td>
              <td>${routeBadge}</td>
              <td style="color:var(--bone)">${detail}</td>
              <td style="color:var(--amber)">${t.kind === 'probe' ? `${t.probe_ms}ms` : '—'}</td>
              <td style="color:var(--metal)">${esc(t.scope || 'default')}</td>
              <td class="q-preview" title="${esc(t.query_preview)}">${esc(t.query_preview || '—')}</td>
            </tr>
          `;
        }).join('')
      : '<tr><td colspan="6" class="empty">NO INFERENCE TURNS RECORDED YET — IDLE</td></tr>';

    // Right: Memory Bank filters + list
    document.getElementById('memCountLbl').textContent = `${memSum.total_active || 0} ACTIVE`;
    const scopeSel = document.getElementById('scopeFilter');
    const prevScope = scopeSel.value;
    const scopes = memSum.scopes || [];
    scopeSel.innerHTML = '<option value="">ALL SCOPES (' + scopes.length + ')</option>' +
      scopes.map((s) => `<option value="${esc(s)}"${s === prevScope ? ' selected' : ''}>${esc(s)}</option>`).join('');

    const catCounts = memSum.category_counts || {};
    const curCat = document.getElementById('catFilter').value;
    document.getElementById('catStrip').innerHTML = Object.entries(catCounts).map(([c, n]) =>
      `<span class="cat-pill ${curCat === c ? 'active' : ''}" data-cat="${esc(c)}">${esc(c)} <b>${n}</b></span>`
    ).join('');
    document.querySelectorAll('.cat-pill').forEach((el) => {
      el.onclick = () => {
        const sel = document.getElementById('catFilter');
        sel.value = sel.value === el.dataset.cat ? '' : el.dataset.cat;
        renderMemories();
      };
    });
    renderMemories();

    // Bottom ticker
    const tickParts = [];
    for (const t of revTurns.slice(0, 4)) {
      if (t.kind === 'passthrough') tickParts.push(`PASSTHROUGH ${String(t.reason||'').toUpperCase()}`);
      else if (t.skill) tickParts.push(`SKILL ${t.skill.toUpperCase()} S${t.skill_slot}${t.in_pass?' (0-REPLAY)':''} · ${t.probe_ms}MS`);
      else tickParts.push(`TURN ${t.quadrant}${t.category ? ' '+t.category.toUpperCase() : ''}${(t.surfaced_ids||[]).length ? ' +'+t.surfaced_ids.length+' MEM' : ''} · ${t.probe_ms}MS`);
    }
    for (const w of writes.slice(0, 2)) {
      if (w.applied && w.applied.length) tickParts.push(`COMMIT [${w.source}] ${w.applied.join(', ')}`);
    }
    document.getElementById('tickerText').textContent = tickParts.length ? tickParts.join('   //   ') : 'STANDBY · NO RECENT EVENTS · PASS-0 FOK ARMED';
  }

  function renderMemories() {
    if (!state.snap) return;
    const q = (document.getElementById('memSearch').value || '').trim().toLowerCase();
    const sc = document.getElementById('scopeFilter').value;
    const cat = document.getElementById('catFilter').value;
    const all = state.snap.memories || [];
    const filtered = all.filter((m) => {
      if (sc && m.scope !== sc) return false;
      if (cat && m.category !== cat) return false;
      if (q) {
        const hay = `${m.id} ${m.key} ${m.value} ${(m.tags||[]).join(' ')} ${m.scope} ${m.category}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const box = document.getElementById('memList');
    if (!filtered.length) {
      box.innerHTML = `<div class="empty">${all.length ? 'NO MEMORIES MATCH CURRENT FILTER' : 'MEMORY BANK EMPTY (WRITE-ONLY GATE MODE ACTIVE)'}</div>`;
      return;
    }
    box.innerHTML = filtered.map((m) => {
      const hist = state.expandedHist[m.id];
      const histHtml = hist
        ? `<div class="hist-box">${hist.map((h) => `<div><b style="color:${h.status==='active'?'var(--green)':'var(--ash)'}">v${h.version} ${esc(h.status.toUpperCase())}</b> [${esc(h.id)}] ${esc(h.value)}</div>`).join('')}</div>`
        : '';
      const opsHtml = state.opsUnlocked
        ? `<button class="btn" data-edit="${esc(m.id)}">EDIT</button><button class="btn btn-danger" data-del="${esc(m.id)}">DEL</button>`
        : '';
      return `
        <div class="mem-card cat-${esc(m.category)}">
          <div class="mem-card-top">
            <span><span class="mem-id">${esc(m.id)}</span> · v${m.version} · ${esc(m.category)}</span>
            <span style="color:var(--orange)">${esc(m.scope)}</span>
          </div>
          <div class="mem-key">${esc(m.key)}</div>
          <div class="mem-val">${esc(m.value)}</div>
          <div class="mem-tags">${(m.tags || []).map((t) => `<span class="tag">#${esc(t)}</span>`).join('')}</div>
          <div class="mem-actions">
            <button class="btn" data-hist="${esc(m.id)}">${hist ? 'HIDE LINEAGE' : 'LINEAGE'}</button>
            ${opsHtml}
          </div>
          ${histHtml}
        </div>
      `;
    }).join('');

    box.querySelectorAll('[data-hist]').forEach((btn) => {
      btn.onclick = async () => {
        const id = btn.dataset.hist;
        if (state.expandedHist[id]) { delete state.expandedHist[id]; renderMemories(); return; }
        const r = await fetch(`/fok/memories/${encodeURIComponent(id)}/history`, { headers: authHeaders() });
        if (r.ok) {
          const data = await r.json();
          state.expandedHist[id] = data.history || [];
          renderMemories();
        }
      };
    });
    box.querySelectorAll('[data-edit]').forEach((btn) => {
      btn.onclick = async () => {
        const id = btn.dataset.edit;
        const item = all.find((x) => x.id === id);
        if (!item) return;
        const nv = window.prompt(`Update memory ${id} (${item.key}):`, item.value);
        if (nv === null || !nv.trim() || nv.trim() === item.value) return;
        const r = await fetch(`/fok/memories/${encodeURIComponent(id)}`, {
          method: 'PATCH',
          headers: authHeaders({ 'Content-Type': 'application/json', 'X-FOK-Scope': item.scope, 'X-FOK-Tenant': item.tenant_id || 'default' }),
          body: JSON.stringify({ value: nv.trim() }),
        });
        if (!r.ok) window.alert('Update failed: ' + (await r.text()));
        else fetchSnapshot();
      };
    });
    box.querySelectorAll('[data-del]').forEach((btn) => {
      btn.onclick = async () => {
        const id = btn.dataset.del;
        const item = all.find((x) => x.id === id);
        if (!item) return;
        if (!window.confirm(`Delete (tombstone) memory ${id} (${item.key}) in scope ${item.scope}?`)) return;
        const r = await fetch(`/fok/memories/${encodeURIComponent(id)}`, {
          method: 'DELETE',
          headers: authHeaders({ 'X-FOK-Scope': item.scope, 'X-FOK-Tenant': item.tenant_id || 'default' }),
        });
        if (!r.ok) window.alert('Delete failed: ' + (await r.text()));
        else fetchSnapshot();
      };
    });
  }

  // =========================================================================
  // Controls & Polling
  // =========================================================================
  document.getElementById('memSearch').addEventListener('input', renderMemories);
  document.getElementById('scopeFilter').addEventListener('change', renderMemories);
  document.getElementById('catFilter').addEventListener('change', renderMemories);

  document.getElementById('btnOps').addEventListener('click', () => {
    state.opsUnlocked = !state.opsUnlocked;
    const b = document.getElementById('btnOps');
    b.textContent = state.opsUnlocked ? 'OPS UNLOCKED' : 'OPS LOCKED';
    b.className = 'btn ' + (state.opsUnlocked ? 'btn-active' : '');
    document.getElementById('opsAddWrap').style.display = state.opsUnlocked ? 'block' : 'none';
    renderMemories();
  });

  document.getElementById('addMemForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const scope = (document.getElementById('addScope').value || 'default').trim() || 'default';
    const tags = (document.getElementById('addTags').value || '').split(',').map(s => s.trim()).filter(Boolean);
    const payload = {
      category: document.getElementById('addCat').value,
      key: document.getElementById('addKey').value.trim(),
      value: document.getElementById('addVal').value.trim(),
      tags,
      scope,
    };
    const r = await fetch('/fok/memories', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json', 'X-FOK-Scope': scope }),
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      window.alert('Add failed: ' + (await r.text()));
      return;
    }
    document.getElementById('addKey').value = '';
    document.getElementById('addVal').value = '';
    document.getElementById('addTags').value = '';
    fetchSnapshot();
  });

  // Cartridge Bay Live Event Handlers (Toggle, Pin, Scale Sliders, Hot-Swap Shelf)
  function setCartMsg(msg, isErr = false) {
    const el = document.getElementById('cartMsg');
    el.style.color = isErr ? 'var(--red)' : 'var(--cyan)';
    el.textContent = msg;
  }

  function requireOpsUnlocked() {
    if (state.opsUnlocked) return true;
    setCartMsg('OPS LOCKED — CLICK "OPS LOCKED" TO UNLOCK CARTRIDGE CONTROLS', true);
    if (state.snap) renderCartridgeBay(state.snap);
    return false;
  }

  document.getElementById('btnToggleSkills').addEventListener('click', async () => {
    if (!requireOpsUnlocked()) return;
    const cur = !!(state.snap && state.snap.enable_skills);
    setCartMsg(cur ? 'DISARMING SKILLS...' : 'ARMING SKILLS...');
    const r = await fetch('/fok/cartridges/config', {
      method: 'PATCH',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ enable_skills: !cur }),
    });
    if (!r.ok) { setCartMsg('ERR: ' + (await r.text()), true); return; }
    setCartMsg(!cur ? 'STAGE H SKILLS ARMED' : 'SKILLS ON STANDBY');
    fetchSnapshot();
  });

  document.getElementById('selPinSkill').addEventListener('change', async (e) => {
    if (!requireOpsUnlocked()) return;
    const val = e.target.value;
    setCartMsg(`SETTING ROUTE -> ${val.toUpperCase()}...`);
    const r = await fetch('/fok/cartridges/config', {
      method: 'PATCH',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ pinned_skill: val }),
    });
    if (!r.ok) { setCartMsg('ERR: ' + (await r.text()), true); return; }
    setCartMsg(`ROUTE ACTIVE: ${val.toUpperCase()}`);
    fetchSnapshot();
  });

  document.getElementById('btnRescanCart').addEventListener('click', async () => {
    setCartMsg('RESCANNING .FOKPKG SHELF...');
    const r = await fetch('/fok/cartridges/rescan', { method: 'POST', headers: authHeaders() });
    if (!r.ok) { setCartMsg('ERR: ' + (await r.text()), true); return; }
    const d = await r.json();
    setCartMsg(`VERIFIED ${d.count} .FOKPKG BUNDLE(S)`);
    fetchSnapshot();
  });

  document.getElementById('slotList').addEventListener('input', (e) => {
    if (e.target.classList.contains('slot-slider')) {
      const lbl = document.getElementById('scLbl_' + e.target.dataset.slot);
      if (lbl) lbl.textContent = Number(e.target.value).toFixed(2) + '×';
    }
  });

  document.getElementById('slotList').addEventListener('change', async (e) => {
    if (!e.target.classList.contains('slot-slider')) return;
    if (!requireOpsUnlocked()) return;
    const sl = e.target.dataset.slot;
    const val = Number(e.target.value);
    const r = await fetch('/fok/cartridges/config', {
      method: 'PATCH',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ slot_scales: { [sl]: val } }),
    });
    if (!r.ok) { setCartMsg('SCALE ERR: ' + (await r.text()), true); return; }
    setCartMsg(`SLOT ${sl} SCALE -> ${val.toFixed(2)}×`);
    fetchSnapshot();
  });

  async function hotSwapCartridge(name, slot, scale, triggerBtn = null) {
    if (!requireOpsUnlocked()) return;
    if (!name || !slot || slot < 1) return;
    setCartMsg(`HOT-SWAPPING ${name.toUpperCase()} -> SLOT ${slot} (~3S)...`);
    if (triggerBtn) triggerBtn.disabled = true;
    const r = await fetch('/fok/cartridges/mount', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ name, slot: Number(slot), scale: Number(scale || 0.8) }),
    });
    if (!r.ok) { setCartMsg('SWAP ERR: ' + (await r.text()), true); fetchSnapshot(); return; }
    const d = await r.json();
    setCartMsg(`SWAPPED ${name.toUpperCase()} -> S${slot} IN ${d.result.elapsed_ms}MS!`);
    fetchSnapshot();
  }

  async function ejectGpuSlot(slot, name = '', triggerBtn = null) {
    if (!requireOpsUnlocked()) return;
    const s = Number(slot);
    if (!s || s < 1) return;
    const lbl = name ? `${name.toUpperCase()} (S${s})` : `SLOT ${s}`;
    setCartMsg(`EJECTING ${lbl} (~3S)...`);
    if (triggerBtn) triggerBtn.disabled = true;
    const r = await fetch('/fok/cartridges/clear', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ slot: s }),
    });
    if (!r.ok) { setCartMsg('EJECT ERR: ' + (await r.text()), true); fetchSnapshot(); return; }
    const d = await r.json();
    setCartMsg(`EJECTED ${lbl} IN ${d.result.elapsed_ms}MS`);
    fetchSnapshot();
  }

  async function clearAllGpuSlots(triggerBtn = null) {
    if (!requireOpsUnlocked()) return;
    if (!window.confirm('Clear all skill & style GPU slots (S1+)? Slot 0 (Memory) will be preserved.')) return;
    setCartMsg('CLEARING ALL NON-MEMORY GPU SLOTS (~3S)...');
    if (triggerBtn) triggerBtn.disabled = true;
    const r = await fetch('/fok/cartridges/clear', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ all: true }),
    });
    if (!r.ok) { setCartMsg('CLEAR ERR: ' + (await r.text()), true); fetchSnapshot(); return; }
    const d = await r.json();
    const n = (d.result.cleared_slots || []).length;
    setCartMsg(n ? `CLEARED ${n} GPU SLOT${n === 1 ? '' : 'S'} IN ${d.result.elapsed_ms}MS (MEMORY KEPT)` : 'NO SKILL SLOTS LOADED');
    fetchSnapshot();
  }

  document.getElementById('btnClearSlots').addEventListener('click', (e) => {
    clearAllGpuSlots(e.currentTarget);
  });

  // Bidirectional drag-and-drop:
  //   1) Drag .shelf-item -> any GPU slot card or open bay chip to load/swap
  //   2) Drag occupied .slot-card (S1+) -> #shelfList (or click ✕) to eject
  const shelfListEl = document.getElementById('shelfList');
  const slotListDomEl = document.getElementById('slotList');

  slotListDomEl.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-act="eject-slot"]');
    if (!btn) return;
    await ejectGpuSlot(btn.dataset.slot, btn.dataset.name || '', btn);
  });

  slotListDomEl.addEventListener('dragstart', (e) => {
    if (e.target.closest('input, button, select')) {
      e.preventDefault();
      return;
    }
    const card = e.target.closest('.slot-card[data-drag-slot]');
    if (!card) return;
    const slot = Number(card.dataset.dragSlot);
    const name = card.dataset.dragSlotName || '';
    state.draggingSlot = { slot, name };
    card.classList.add('dragging');
    shelfListEl.classList.add('eject-active');
    if (e.dataTransfer) {
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', JSON.stringify({ ejectSlot: slot, name }));
    }
    setCartMsg(`DRAGGING S${slot} (${name.toUpperCase()}) -> DROP ON LIBRARY TO EJECT` + (state.opsUnlocked ? '' : ' [UNLOCK OPS FIRST]'));
  });

  slotListDomEl.addEventListener('dragend', () => {
    state.draggingSlot = null;
    shelfListEl.classList.remove('eject-active', 'eject-hover');
    slotListDomEl.querySelectorAll('.dragging').forEach((el) => el.classList.remove('dragging'));
  });

  shelfListEl.addEventListener('dragover', (e) => {
    if (!state.draggingSlot) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
    shelfListEl.classList.add('eject-hover');
  });

  shelfListEl.addEventListener('dragleave', (e) => {
    if (!shelfListEl.contains(e.relatedTarget)) {
      shelfListEl.classList.remove('eject-hover');
    }
  });

  shelfListEl.addEventListener('drop', async (e) => {
    if (!state.draggingSlot) return;
    e.preventDefault();
    const payload = state.draggingSlot;
    state.draggingSlot = null;
    shelfListEl.classList.remove('eject-active', 'eject-hover');
    await ejectGpuSlot(payload.slot, payload.name);
  });

  shelfListEl.addEventListener('dragstart', (e) => {
    const item = e.target.closest('.shelf-item[draggable="true"]');
    if (!item) return;
    const name = item.dataset.dragName;
    const scale = Number(item.dataset.dragScale || 0.8);
    state.draggingCartridge = { name, scale };
    item.classList.add('dragging');
    slotListDomEl.classList.add('drag-active');
    if (e.dataTransfer) {
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', JSON.stringify({ name, scale }));
    }
    setCartMsg(`DRAGGING ${name.toUpperCase()} -> DROP ON ANY GPU SLOT (S1+)` + (state.opsUnlocked ? '' : ' [UNLOCK OPS FIRST]'));
  });

  shelfListEl.addEventListener('dragend', () => {
    state.draggingCartridge = null;
    slotListDomEl.classList.remove('drag-active');
    shelfListEl.querySelectorAll('.dragging').forEach((el) => el.classList.remove('dragging'));
    slotListDomEl.querySelectorAll('.drop-hover').forEach((el) => el.classList.remove('drop-hover'));
  });

  slotListDomEl.addEventListener('dragover', (e) => {
    if (!state.draggingCartridge) return;
    const target = e.target.closest('[data-drop-slot]');
    if (!target) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
    if (!target.classList.contains('drop-hover')) {
      slotListDomEl.querySelectorAll('.drop-hover').forEach((el) => el.classList.remove('drop-hover'));
      target.classList.add('drop-hover');
    }
  });

  slotListDomEl.addEventListener('dragleave', (e) => {
    const target = e.target.closest('[data-drop-slot]');
    if (target && !target.contains(e.relatedTarget)) {
      target.classList.remove('drop-hover');
    }
  });

  slotListDomEl.addEventListener('drop', async (e) => {
    if (!state.draggingCartridge) return;
    const target = e.target.closest('[data-drop-slot]');
    if (!target) return;
    e.preventDefault();
    target.classList.remove('drop-hover');
    slotListDomEl.classList.remove('drag-active');
    const payload = state.draggingCartridge;
    state.draggingCartridge = null;
    if (!payload || !payload.name) return;
    const slot = Number(target.dataset.dropSlot);
    await hotSwapCartridge(payload.name, slot, payload.scale);
  });

  shelfListEl.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-act]');
    if (!btn) return;
    if (!requireOpsUnlocked()) return;
    const act = btn.dataset.act;
    const name = btn.dataset.name;
    if (act === 'mount-ref') {
      setCartMsg(`MOUNTING REF: ${name.toUpperCase()}...`);
      const r = await fetch('/fok/cartridges/mount', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ name }),
      });
      if (!r.ok) { setCartMsg('MOUNT ERR: ' + (await r.text()), true); return; }
      const d = await r.json();
      setCartMsg(`MOUNTED ${name.toUpperCase()} (${d.result.cards} CARDS)`);
      fetchSnapshot();
    } else if (act === 'unmount-ref') {
      setCartMsg(`UNMOUNTING REF: ${name.toUpperCase()}...`);
      const r = await fetch('/fok/cartridges/unmount', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ name }),
      });
      if (!r.ok) { setCartMsg('UNMOUNT ERR: ' + (await r.text()), true); return; }
      setCartMsg(`UNMOUNTED ${name.toUpperCase()}`);
      fetchSnapshot();
    } else if (act === 'swap-slot-sel') {
      const card = btn.closest('.shelf-item');
      const sel = card ? card.querySelector('.shelf-slot-sel') : null;
      const slot = Number(sel ? sel.value : btn.dataset.slot);
      const scale = Number(btn.dataset.scale || 0.8);
      await hotSwapCartridge(name, slot, scale, btn);
    }
  });

  document.getElementById('btnPoll').addEventListener('click', () => {
    state.pollOn = !state.pollOn;
    const b = document.getElementById('btnPoll');
    b.className = 'btn ' + (state.pollOn ? 'btn-active' : '');
    b.textContent = state.pollOn ? 'POLL 2S' : 'PAUSED';
  });
  document.getElementById('btnRefresh').addEventListener('click', fetchSnapshot);
  document.getElementById('btnRetry').addEventListener('click', fetchSnapshot);

  async function fetchSnapshot() {
    try {
      const r = await fetch('/fok/dashboard/snapshot', { headers: authHeaders() });
      if (r.status === 401) {
        document.getElementById('btnAuth').style.display = 'inline-block';
        document.getElementById('commTitle').textContent = '認証必要 // AUTH REQUIRED';
        document.getElementById('commMsg').textContent = 'Proxy requires a Bearer API key. Click AUTH KEY in the top bar.';
        document.getElementById('commLost').classList.add('show');
        return;
      }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const snap = await r.json();
      state.lastOkAt = Date.now();
      document.getElementById('commLost').classList.remove('show');
      render(snap);
    } catch (err) {
      if (Date.now() - state.lastOkAt > 8000 || !state.snap) {
        document.getElementById('commTitle').textContent = '通信途絶 // COMM LOST';
        document.getElementById('commMsg').textContent = String(err);
        document.getElementById('commLost').classList.add('show');
      }
      const sc = document.getElementById('statusChip');
      sc.className = 'chip chip-err';
      sc.textContent = 'OFFLINE 通信途絶';
    }
  }

  setInterval(() => {
    const d = new Date();
    document.getElementById('clock').textContent = `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  }, 1000);
  setInterval(() => { if (state.pollOn) fetchSnapshot(); }, 2000);
  fetchSnapshot();
})();
</script>
</body>
</html>
"""


def render_dashboard_html(*, require_auth: bool = False) -> str:
    """Render the self-contained NERV-Wall-styled Looped FOK Observatory HTML page."""
    return DASHBOARD_TEMPLATE.replace("__REQUIRE_AUTH__", "true" if require_auth else "false")
