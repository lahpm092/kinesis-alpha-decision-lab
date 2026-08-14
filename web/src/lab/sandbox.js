// lab/sandbox.js — chess pieces playing football under the Laws, with the
// kick sphere live on the ball carrier.
//
// The composition is the family's (kinesis-alpha docs/SIM-CONTRACT.md):
// kernel/engine.js decides the football, kernel/physics.js owns the Rapier
// ball and the soft nets, kernel/pitch.js and kernel/pieces.js draw, and this
// file is UI and glue. What the lab adds on top:
//
//   · a PLACEMENT editor — a setup/play toggle; in setup the engine is frozen
//     and pieces can be dragged on the pitch plane and tuned with four
//     sliders (accuracy → aim_sigma inversely, v_max, a_max, d_max);
//   · the SPHERE — geodesic/kickfield.js recomputed at ≤ 5 Hz on a frozen
//     snapshot of the state, drawn by spherevis on the current carrier;
//   · the RECEIPT — when an AI piece kicks, one mono line for three seconds:
//     intended vs sampled direction, and the probability the engine spent.
//
// The engine exposes no placement API, so setup mode writes agent.p / agent.v
// / agent.sim directly on the live state (and mirrors sim edits onto the
// squad profile, so a restart keeps them). That is the one place this view
// reaches past `get state()`'s read-only intent, and it is the whole point of
// a sandbox.
//
// Contract: export async function render(mountEl, ctx) -> dispose().

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { Match } from '../kernel/engine.js';
import { aimSigma } from '../kernel/aiming.js';
import { createPhysics, BALL_RADIUS } from '../kernel/physics.js';
import { createPitch, PITCH } from '../kernel/pitch.js';
import { makePiece, pieceForPosition, disposeShared } from '../kernel/pieces.js';
import { T as THEME } from '../core/theme.js';

import { icosphere } from '../geodesic/icosphere.js';
import { kickField } from '../geodesic/kickfield.js';
import { createKickSphere } from '../spherevis/spherevis.js';

import {
  makeSquads, ATTRS, attrGet, attrSet, accuracyToSigma,
  pickCarrier, buildKickSnapshot, facingOf, KICK,
  receiptFor, noticeFor, fmtClock, clamp, deg,
} from './squads.js';

// ---------------------------------------------------------------------------
// constants

const FIXED = 1 / 60;
const SPEEDS = [0.5, 1, 4];
const PERIOD_S = 180;              // 3-minute halves; the Laws still apply
const SEED = 7;
const SPHERE_PERIOD = 0.2;         // s — ≤ 5 Hz, per the architecture
const SPHERE_RADIUS = 2.6;
const SPHERE_HEIGHT = 1.0;         // m — centre of the instrument above turf
const RECEIPT_S = 3.0;
const STEP_BUDGET_MS = 11;
const MAX_STEPS_PER_FRAME = 20;
const EASE = 'cubic-bezier(0.22, 1, 0.36, 1)';

const GLYPH = { king: '♚', queen: '♛', rook: '♜',
                bishop: '♝', knight: '♞', pawn: '♟' };

const PHASE_LABEL = {
  kickoff: 'kick-off · law 8', open: 'in play', throw_in: 'throw-in · law 15',
  corner: 'corner · law 17', goal_kick: 'goal kick · law 16',
  free_kick: 'free kick · law 13', penalty: 'penalty · law 14',
  goal: 'goal · law 10', half_time: 'half time · law 7',
  full_time: 'full time · law 7',
};

const lerp = (a, b, t) => a + (b - a) * t;
const wrapA = (a) => {
  let r = a;
  while (r > Math.PI) r -= 2 * Math.PI;
  while (r < -Math.PI) r += 2 * Math.PI;
  return r;
};
const lerpAngle = (a, b, t) => a + wrapA(b - a) * t;

// ---------------------------------------------------------------------------
// styles — scoped to .sbx-*; the family tokens with hard fallbacks so the
// view stands alone if the shell's stylesheet has not loaded yet.

const GRAIN_SVG = encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240">'
  + '<filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.9" '
  + 'numOctaves="2" stitchTiles="stitch"/></filter>'
  + '<rect width="240" height="240" filter="url(#n)"/></svg>');

const CSS = `
.sbx-root { position: relative; width: 100%; height: 100%; min-height: 540px;
  background: var(--coal, #14100A); border: 1px solid var(--rule, #3A2F1F);
  overflow: hidden; color: var(--bone, #EFE4CB);
  font-family: "Iowan Old Style", Palatino, Georgia, serif;
  font-variant-numeric: tabular-nums; }
.sbx-root *, .sbx-root *::before, .sbx-root *::after {
  box-sizing: border-box; border-radius: 0; }
.sbx-root canvas.sbx-gl { position: absolute; inset: 0; width: 100%;
  height: 100%; display: block; }
.sbx-mono { font-family: ui-monospace, "SF Mono", Menlo, monospace; }
.sbx-hud { position: absolute; z-index: 3; pointer-events: none;
  font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 10px;
  letter-spacing: 0.12em; color: var(--bone-2, #B3A382); line-height: 1.8; }
.sbx-tl { top: 12px; left: 14px; }
.sbx-tr { top: 12px; right: 286px; text-align: right; }
.sbx-bl { bottom: 62px; left: 14px; }
.sbx-phase { color: var(--amber, #FFB454); letter-spacing: 0.22em;
  text-transform: uppercase; font-size: 9px; }
.sbx-score { font-family: "Iowan Old Style", Palatino, Georgia, serif;
  font-size: 24px; font-weight: 400; color: var(--bone, #EFE4CB); }
.sbx-score .sa { color: var(--side-a, #C9563A); }
.sbx-score .sb { color: var(--side-b, #4E6E8E); }
.sbx-score i { font-style: normal; font-family: ui-monospace, "SF Mono",
  Menlo, monospace; font-size: 9px; letter-spacing: 0.2em; }
.sbx-receipt { position: absolute; z-index: 3; bottom: 62px; right: 286px;
  max-width: 44em; text-align: right; font-family: ui-monospace, "SF Mono",
  Menlo, monospace; font-size: 10px; letter-spacing: 0.06em; line-height: 1.8;
  color: var(--amber, #FFB454); pointer-events: none; opacity: 0;
  transition: opacity 320ms ${EASE}; }
.sbx-receipt.on { opacity: 1; }
.sbx-btns { position: absolute; z-index: 4; bottom: 12px; left: 14px;
  right: 14px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.sbx-root .fbtn { font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 9px; letter-spacing: 0.2em; text-transform: uppercase;
  background: var(--coal-2, #1D1710); border: 1px solid var(--rule, #3A2F1F);
  color: var(--bone-2, #B3A382); padding: 7px 12px; cursor: pointer;
  transition: color 320ms ${EASE}, border-color 320ms ${EASE}; }
.sbx-root .fbtn:hover { color: var(--bone, #EFE4CB); }
.sbx-root .fbtn.on { color: var(--amber, #FFB454);
  border-color: var(--amber-2, #E89B3E); }
.sbx-sep { width: 1px; height: 18px; background: var(--rule, #3A2F1F); }
.sbx-panel { position: absolute; z-index: 4; top: 12px; right: 12px;
  width: 258px; max-height: calc(100% - 84px); overflow-y: auto;
  background: var(--coal-2, #1D1710); border: 1px solid var(--rule, #3A2F1F); }
.sbx-ph { display: flex; justify-content: space-between; gap: 8px;
  padding: 9px 12px; border-bottom: 1px solid var(--rule, #3A2F1F);
  font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 9px;
  letter-spacing: 0.22em; text-transform: uppercase;
  color: var(--bone-2, #B3A382); }
.sbx-pb { padding: 12px; display: grid; gap: 12px; }
.sbx-sec { font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 8.5px; letter-spacing: 0.24em; text-transform: uppercase;
  color: var(--bone-2, #B3A382); }
.sbx-hair { height: 1px; background: var(--rule, #3A2F1F); }
.sbx-name { font-size: 17px; font-weight: 400; color: var(--bone, #EFE4CB); }
.sbx-role { font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 9px; letter-spacing: 0.18em; text-transform: uppercase;
  color: var(--bone-2, #B3A382); }
.sbx-attr { display: grid; gap: 4px; }
.sbx-attr-top { display: flex; justify-content: space-between;
  align-items: baseline; gap: 8px; }
.sbx-attr-top i { font-style: normal; font-family: ui-monospace, "SF Mono",
  Menlo, monospace; font-size: 8.5px; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--bone-2, #B3A382); }
.sbx-attr-top b { font-family: "Iowan Old Style", Palatino, Georgia, serif;
  font-size: 13.5px; font-weight: 400; font-variant-numeric: tabular-nums;
  color: var(--bone, #EFE4CB); }
.sbx-attr-top b u { text-decoration: none; font-size: 10px;
  color: var(--bone-2, #B3A382); }
.sbx-attr input[type=range] { width: 100%; height: 14px; margin: 0;
  accent-color: var(--amber, #FFB454); background: transparent; }
.sbx-sigma { font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 8.5px; letter-spacing: 0.08em; color: var(--bone-2, #B3A382); }
.sbx-read { font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 10px; letter-spacing: 0.06em; line-height: 1.7;
  color: var(--bone, #EFE4CB); }
.sbx-note { font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 9px; letter-spacing: 0.05em; line-height: 1.7;
  color: var(--bone-2, #B3A382); }
.sbx-grain { position: absolute; inset: 0; z-index: 6; pointer-events: none;
  opacity: 0.05; mix-blend-mode: multiply;
  background-image: url("data:image/svg+xml,${GRAIN_SVG}"); }
@media (prefers-reduced-motion: reduce) {
  .sbx-root * { transition: none !important; } }
`;

function ensureCss() {
  if (document.getElementById('sbx-css')) return;
  const s = document.createElement('style');
  s.id = 'sbx-css';
  s.textContent = CSS;
  document.head.append(s);
}

/** Tiny element helper — this view has no core/ui dependency. */
function h(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

// ---------------------------------------------------------------------------
// render

export async function render(mountEl, ctx) {
  const T = (ctx && ctx.theme) || THEME;
  ensureCss();

  // ---- DOM ----------------------------------------------------------------
  const root = h('div', 'sbx-root');
  mountEl.appendChild(root);

  const hudTL = h('div', 'sbx-hud sbx-tl');
  const hudClock = h('div', null, '00:00 / 03:00 · first half');
  const hudPhase = h('div', 'sbx-phase', 'kick-off · law 8');
  hudTL.append(hudClock, hudPhase);

  const hudTR = h('div', 'sbx-hud sbx-tr');
  const hudScore = h('div', 'sbx-score');
  hudTR.append(hudScore);

  const hudBL = h('div', 'sbx-hud sbx-bl');
  const receiptEl = h('div', 'sbx-receipt');
  const btns = h('div', 'sbx-btns');

  const panel = h('aside', 'panel sbx-panel');
  const panelHead = h('div', 'panel-head sbx-ph');
  panelHead.append(h('span', null, 'sandbox · 7v7'), h('span', null, 'laws live'));
  const panelBody = h('div', 'panel-body sbx-pb');
  panel.append(panelHead, panelBody);

  // sphere section
  const sphereSec = h('div');
  sphereSec.style.display = 'grid';
  sphereSec.style.gap = '10px';
  sphereSec.append(h('div', 'sbx-sec', 'the sphere'));
  const kickRow = h('div', 'sbx-attr');
  const kickTop = h('div', 'sbx-attr-top');
  const kickVal = h('b');
  kickTop.append(h('i', null, 'kick speed'), kickVal);
  const kickInput = h('input');
  kickInput.type = 'range';
  kickInput.min = String(KICK.min);
  kickInput.max = String(KICK.max);
  kickInput.step = '0.5';
  kickRow.append(kickTop, kickInput);
  const readout = h('div', 'sbx-read', '—');
  sphereSec.append(kickRow, readout);

  const pieceBox = h('div');
  pieceBox.style.display = 'grid';
  pieceBox.style.gap = '10px';

  const footNote = h('div', 'sbx-note',
    'sandbox squads — authored ceilings, not measurements. '
    + 'ai kicks sample their own halo; the receipt shows the draw.');

  panelBody.append(sphereSec, h('div', 'sbx-hair'), pieceBox,
                   h('div', 'sbx-hair'), footNote);

  root.append(hudTL, hudTR, hudBL, receiptEl, btns, panel);

  // the family grain, only if the shell has not already laid one down
  if (!document.querySelector('.grain, #grain')) {
    root.append(h('div', 'sbx-grain'));
  }

  // ---- state --------------------------------------------------------------
  const S = {
    mode: 'play',          // 'setup' | 'play'
    playing: false,
    speed: 1,
    sphereOn: true,
    kickSpeed: KICK.def,
    selected: null,
  };
  kickInput.value = String(S.kickSpeed);
  kickVal.innerHTML = '';
  const setKickVal = () => {
    kickVal.textContent = `${S.kickSpeed.toFixed(1)} `;
    kickVal.append(h('u', null, 'm/s'));
  };
  setKickVal();

  const squads = makeSquads();
  const profileById = new Map();
  for (const side of ['a', 'b']) for (const p of squads[side]) profileById.set(p.id, p);

  // ---- three.js -----------------------------------------------------------
  const renderer = new THREE.WebGLRenderer({ antialias: true,
                                             powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.classList.add('sbx-gl');
  root.prepend(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.5, 640);
  // a low broadcast-ish 3/4 angle to start
  // Elevated main-stand view: the whole pitch in frame, near-touchline pieces
  // visibly ON the turf (a lower angle made them float in the foreground).
  camera.position.set(PITCH.length / 2, 58, -46);

  const pitch = createPitch(scene, { showLabels: false, goals: true,
                                     lights: true, atmosphere: true });

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 8;
  controls.maxDistance = 260;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(PITCH.length / 2, 0, PITCH.width / 2);

  const ballGeo = new THREE.SphereGeometry(BALL_RADIUS, 20, 14);
  const ballMat = new THREE.MeshStandardMaterial({
    color: T.bone, roughness: 0.42, metalness: 0.05,
    emissive: T.amber, emissiveIntensity: 0.22,
  });
  const ballMesh = new THREE.Mesh(ballGeo, ballMat);
  scene.add(ballMesh);

  const pieceRoot = new THREE.Group();
  scene.add(pieceRoot);
  const pieces = new Map();          // id -> THREE.Group
  const pickList = [];
  for (const side of ['a', 'b']) {
    for (const p of squads[side]) {
      const g = makePiece(pieceForPosition(p.position, p.id), {
        side, label: p.label,
      });
      g.userData.playerId = p.id;
      pieceRoot.add(g);
      pieces.set(p.id, g);
      pickList.push(g);
    }
  }

  // the instrument
  const grid = icosphere(3);
  const sphere = createKickSphere({ radius: SPHERE_RADIUS, subdiv: 3 });
  sphere.group.visible = false;
  scene.add(sphere.group);

  const netMeshes = [];              // { mesh, geo, mat }
  function attachNets(ph) {
    for (const key of ['a', 'b']) {
      const net = ph.nets && ph.nets[key];
      if (!net) continue;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(net.positions, 3));
      geo.setIndex(new THREE.BufferAttribute(net.lineIndices, 1));
      const mat = new THREE.LineBasicMaterial({
        color: T.bone2, transparent: true, opacity: 0.30, depthWrite: false,
      });
      const mesh = new THREE.LineSegments(geo, mat);
      mesh.frustumCulled = false;      // its bounds move every time it is hit
      mesh.renderOrder = 6;
      scene.add(mesh);
      netMeshes.push({ mesh, geo, mat });
    }
  }

  // ---- physics + engine ---------------------------------------------------
  let phys = null;
  try {
    phys = await createPhysics({ pitch: [PITCH.length, PITCH.width] });
    attachNets(phys);
  } catch (err) {
    // The engine integrates its own ball when no adapter is given — the match
    // still runs, only the nets are lost.
    console.warn('[sandbox] rapier unavailable, engine ball only:', err);
    phys = null;
  }

  const ballRead = [0, 0, 0];
  const velRead = [0, 0, 0];
  const adapter = phys ? {
    get p() { return phys.ball.readP(ballRead); },
    get v() { return phys.ball.readV(velRead); },
    setPose(p, v) { phys.ball.setPose(p, v); },
  } : null;

  const match = new Match({
    squads,
    seed: SEED,
    pitch: [PITCH.length, PITCH.width],
    ball: adapter,
    rules: { periodLength: PERIOD_S },
  });

  const handles = new Map();
  if (phys) {
    for (const id of profileById.keys()) handles.set(id, phys.addPlayer(id));
    phys.ball.setPose(match.state.ball.p, match.state.ball.v);
    phys.drainGoals();
  }

  // ---- interpolation ------------------------------------------------------
  const poses = new Map();           // id -> {px,py,ph, x,y,h, rx,ry,rh}
  function snapshot(hard) {
    for (const a of match.state.players) {
      let rec = poses.get(a.id);
      if (!rec) {
        rec = { px: a.p[0], py: a.p[1], ph: a.heading,
                x: a.p[0], y: a.p[1], h: a.heading,
                rx: a.p[0], ry: a.p[1], rh: a.heading, present: true };
        poses.set(a.id, rec);
      }
      rec.px = rec.x; rec.py = rec.y; rec.ph = rec.h;
      rec.x = a.p[0]; rec.y = a.p[1]; rec.h = a.heading;
      rec.present = true;
      if (hard || Math.hypot(rec.x - rec.px, rec.y - rec.py) > 2) {
        rec.px = rec.x; rec.py = rec.y; rec.ph = rec.h;
      }
    }
    for (const [id, rec] of poses) {
      const on = match.state.players.some((a) => a.id === id);
      if (!on && rec.present && handles.has(id)) handles.get(id).setPose(-60, -60, 0);
      rec.present = on;
    }
  }
  snapshot(true);

  // ---- receipts -----------------------------------------------------------
  const receipts = [];               // { text, until }
  function pushLine(text) {
    if (!text) return;
    receipts.push({ text, until: performance.now() / 1000 + RECEIPT_S });
    if (receipts.length > 3) receipts.shift();
    renderReceipts();
  }
  function renderReceipts() {
    const now = performance.now() / 1000;
    while (receipts.length && receipts[0].until <= now) receipts.shift();
    receiptEl.textContent = receipts.map((r) => r.text).join('\n');
    receiptEl.style.whiteSpace = 'pre-line';
    receiptEl.classList.toggle('on', receipts.length > 0);
  }

  // ---- one fixed step -----------------------------------------------------
  function syncBall() {
    if (!phys) return;
    const b = match.state.ball;
    phys.ball.readP(ballRead);
    phys.ball.readV(velRead);
    const dp = Math.abs(b.p[0] - ballRead[0]) + Math.abs(b.p[1] - ballRead[1])
             + Math.abs(b.p[2] - ballRead[2]);
    const dv = Math.abs(b.v[0] - velRead[0]) + Math.abs(b.v[1] - velRead[1])
             + Math.abs(b.v[2] - velRead[2]);
    if (dp > 1e-4 || dv > 1e-3) phys.ball.setPose(b.p, b.v);
  }

  let sensorGoals = 0;
  function tick() {
    match.step(FIXED);
    syncBall();
    if (phys) {
      for (const a of match.state.players) {
        const hnd = handles.get(a.id);
        if (hnd) hnd.setPose(a.p[0], a.p[1], a.heading);
      }
      phys.step(FIXED);
      const sensed = phys.drainGoals();
      if (sensed.length) {
        sensorGoals += sensed.length;
        const law = match.state.score.a + match.state.score.b;
        if (law !== sensorGoals) {
          console.warn('[sandbox] goal sensor and law 10 disagree',
                       { sensor: sensorGoals, law });
        }
      }
    }
    snapshot(false);
    // receipts are built on the step of the kick, while the ball's velocity is
    // still the launch vector the engine sampled
    for (const ev of match.drainEvents()) {
      const line = receiptFor(ev, match.state) || noticeFor(ev, match.state);
      if (line) pushLine(line);
      // a period end (or a full-time rollover) rebuilds the agents; the open
      // panel re-reads its values from whoever is live now
      if (ev.type === 'period_end') renderPiecePanel();
    }
  }

  // ---- the sphere ---------------------------------------------------------
  let sphereClock = 0;
  let carrierId = null;
  function hideSphere() {
    sphere.group.visible = false;
    readout.textContent = '—';
  }
  function updateSphere() {
    const st = match.state;
    if (!S.sphereOn || st.phase === 'goal' || st.phase === 'half_time'
        || st.phase === 'full_time') { hideSphere(); return; }
    const pick = pickCarrier(st);
    if (!pick) { hideSphere(); return; }
    const carrier = pick.agent;
    carrierId = carrier.id;
    let field = null;
    try {
      field = kickField(grid, buildKickSnapshot(st, carrier, S.kickSpeed));
    } catch (err) {
      console.warn('[sandbox] kickfield:', err);
    }
    if (!field) { hideSphere(); return; }
    const dir = st.attackDir[carrier.side];
    const kind = field.best && field.best.outcome === 2 ? 'shot' : 'pass';
    const sig = aimSigma(carrier.sim, kind, 14, 0);
    try {
      sphere.update(field, { facing: facingOf(carrier, dir),
                             sigma: sig.az, level: 0.7 });
      sphere.group.visible = true;
    } catch (err) {
      console.warn('[sandbox] spherevis:', err);
      hideSphere();
      return;
    }
    const b = field.best;
    readout.textContent = b
      ? `${(carrier.label || carrier.id).toLowerCase()}${pick.held ? '' : ' (nearest)'}`
        + ` · best ${b.value.toFixed(2)} · `
        + (b.outcome === 2 ? 'shot'
           : b.outcome === 1
             ? `pass → ${b.receiver ? String(b.receiver.id).toLowerCase() : '—'}`
             : '—')
        + ` · σ ${deg(sig.az).toFixed(1)}°`
      : `${(carrier.label || carrier.id).toLowerCase()} · no live direction — the field is dark`;
  }

  // ---- HUD ----------------------------------------------------------------
  function renderScore() {
    const s = match.state.score;
    hudScore.textContent = '';
    const ia = h('i', 'sa', 'a ');
    const ib = h('i', 'sb', ' b');
    hudScore.append(ia, `${s.a} — ${s.b}`, ib);
  }
  function renderHud() {
    const st = match.state;
    hudClock.textContent = `${fmtClock(st.periodClock)} / ${fmtClock(PERIOD_S)}`
      + ` · ${st.period === 1 ? 'first half' : 'second half'}`;
    hudPhase.textContent = PHASE_LABEL[st.phase] || st.phase;
    renderScore();
    const bulge = phys ? Math.max(phys.nets.a.bulge, phys.nets.b.bulge) : null;
    hudBL.textContent = `${S.mode} · ${S.speed}× · `
      + (phys ? 'rapier ball + soft nets' : 'engine ball')
      + ` · bulge ${bulge == null ? '—' : `${bulge.toFixed(2)} m`}`;
  }

  // ---- buttons ------------------------------------------------------------
  function fbtn(label, onclick) {
    const b = h('button', 'fbtn', label);
    b.type = 'button';
    b.addEventListener('click', onclick);
    return b;
  }
  const modeBtn = fbtn('setup', () => setMode(S.mode === 'setup' ? 'play' : 'setup'));
  const playBtn = fbtn('kick off', () => {
    if (S.mode === 'setup') setMode('play');
    S.playing = !S.playing;
    refreshBtns();
  });
  const resetBtn = fbtn('restart', () => {
    match.reset(SEED);
    if (phys) { phys.ball.setPose(match.state.ball.p, match.state.ball.v); phys.drainGoals(); }
    sensorGoals = 0;
    receipts.length = 0;
    renderReceipts();
    snapshot(true);
    updateSphere();
    S.playing = false;
    refreshBtns();
    renderHud();
    renderPiecePanel();
  });
  const speedBtns = SPEEDS.map((v) => fbtn(`${v}×`, () => {
    S.speed = v;
    refreshBtns();
  }));
  const sphereBtn = fbtn('sphere', () => {
    S.sphereOn = !S.sphereOn;
    if (!S.sphereOn) hideSphere(); else updateSphere();
    refreshBtns();
  });
  function refreshBtns() {
    modeBtn.classList.toggle('on', S.mode === 'setup');
    playBtn.textContent = S.playing ? 'pause'
      : (match.state.t > 0 ? 'resume' : 'kick off');
    playBtn.classList.toggle('on', S.playing);
    for (let i = 0; i < SPEEDS.length; i++) {
      speedBtns[i].classList.toggle('on', S.speed === SPEEDS[i]);
    }
    sphereBtn.classList.toggle('on', S.sphereOn);
  }
  btns.append(modeBtn, playBtn, resetBtn, h('div', 'sbx-sep'),
              ...speedBtns, h('div', 'sbx-sep'), sphereBtn);
  refreshBtns();

  function setMode(mode) {
    if (S.mode === mode) return;
    S.mode = mode;
    if (mode === 'play') endDrag();
    refreshBtns();
    renderHud();
    renderPiecePanel();
  }

  // ---- placement panel ----------------------------------------------------
  function agentOf(id) {
    return match.state.players.find((a) => a.id === id) || null;
  }

  function renderPiecePanel() {
    pieceBox.textContent = '';
    pieceBox.append(h('div', 'sbx-sec', 'piece'));
    const id = S.selected;
    const prof = id ? profileById.get(id) : null;
    if (!prof) {
      pieceBox.append(h('div', 'sbx-note',
        S.mode === 'setup'
          ? 'click a piece to select it · drag it on the pitch · tune it below'
          : 'click a piece to select · setup pauses the match and lets you drag'));
      return;
    }
    const agent = agentOf(id);
    const kind = pieceForPosition(prof.position, prof.id);
    const head = h('div');
    head.append(h('div', 'sbx-name', prof.label.toLowerCase()));
    head.append(h('div', 'sbx-role',
      `${GLYPH[kind] || GLYPH.pawn} ${kind} · ${prof.position.toLowerCase()}`
      + (agent ? '' : ' · off the pitch')));
    pieceBox.append(head);

    // the live agent is re-resolved on every write: a restart or a full-time
    // rollover rebuilds the agents, and a stale closure would tune a ghost
    const liveSim = () => {
      const a = agentOf(prof.id);
      return a ? a.sim : prof.sim;
    };

    for (const spec of ATTRS) {
      const row = h('div', 'sbx-attr');
      const top = h('div', 'sbx-attr-top');
      const lab = h('i', null, spec.label);
      const val = h('b');
      top.append(lab, val);
      const input = h('input');
      input.type = 'range';
      input.min = String(spec.min);
      input.max = String(spec.max);
      input.step = String(spec.step);
      input.value = String(attrGet(liveSim(), spec.key));
      const sigmaLine = spec.key === 'accuracy' ? h('div', 'sbx-sigma') : null;
      const paint = () => {
        const v = attrGet(liveSim(), spec.key);
        val.textContent = `${v.toFixed(spec.places)}${spec.unit ? ' ' : ''}`;
        if (spec.unit) val.append(h('u', null, spec.unit));
        if (sigmaLine) {
          sigmaLine.textContent =
            `→ aim σ ${accuracyToSigma(v).toFixed(3)} rad — inverse map, live`;
        }
      };
      input.addEventListener('input', () => {
        // write the squad profile (a restart keeps it) AND the live agent
        const v = attrSet(prof.sim, spec.key, input.value);
        if (v == null) return;
        const a = agentOf(prof.id);
        if (a) attrSet(a.sim, spec.key, v);
        paint();
        sphereClock = SPHERE_PERIOD;   // fold the edit into the next field
      });
      paint();
      row.append(top, input);
      if (sigmaLine) row.append(sigmaLine);
      pieceBox.append(row);
    }
  }
  renderPiecePanel();

  kickInput.addEventListener('input', () => {
    S.kickSpeed = clamp(Number(kickInput.value), KICK.min, KICK.max);
    setKickVal();
    sphereClock = SPHERE_PERIOD;
  });

  // ---- selection + drag ---------------------------------------------------
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  const dragPoint = new THREE.Vector3();
  let drag = null;                   // { id }
  let downAt = null;

  function pickAt(clientX, clientY) {
    const r = renderer.domElement.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    ndc.x = ((clientX - r.left) / r.width) * 2 - 1;
    ndc.y = -((clientY - r.top) / r.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
    for (const hit of raycaster.intersectObjects(pickList, true)) {
      let o = hit.object;
      while (o && !o.userData.playerId) o = o.parent;
      if (o && o.userData.playerId) return o.userData.playerId;
    }
    return null;
  }

  function select(id) {
    S.selected = id || null;
    renderPiecePanel();
  }

  function moveAgentTo(id, x, y) {
    const a = agentOf(id);
    if (!a) return;
    const px = clamp(x, 0.6, PITCH.length - 0.6);
    const py = clamp(y, 0.6, PITCH.width - 0.6);
    a.p[0] = px; a.p[1] = py;
    a.v[0] = 0; a.v[1] = 0;
    a._speed = 0;
    a._target[0] = px; a._target[1] = py;
    const rec = poses.get(id);
    if (rec) {
      rec.px = rec.x = rec.rx = px;
      rec.py = rec.y = rec.ry = py;
    }
    const hnd = handles.get(id);
    if (hnd) hnd.setPose(px, py, a.heading);
    // a carried ball travels with the feet that hold it
    const b = match.state.ball;
    if (b.ownerId === id) {
      b.p[0] = px + Math.cos(a.heading) * 0.55;
      b.p[1] = py + Math.sin(a.heading) * 0.55;
      b.p[2] = BALL_RADIUS;
      b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
      if (phys) phys.ball.setPose(b.p, b.v);
    }
  }

  function endDrag() {
    drag = null;
    controls.enabled = true;
  }

  const onDown = (e) => {
    downAt = { x: e.clientX, y: e.clientY, t: performance.now() };
    if (S.mode !== 'setup') return;
    const id = pickAt(e.clientX, e.clientY);
    if (!id) return;
    select(id);
    drag = { id };
    controls.enabled = false;
    try { renderer.domElement.setPointerCapture(e.pointerId); } catch (_) { /* fine */ }
  };
  const onMove = (e) => {
    if (!drag) return;
    const r = renderer.domElement.getBoundingClientRect();
    ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1;
    ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
    if (raycaster.ray.intersectPlane(dragPlane, dragPoint)) {
      moveAgentTo(drag.id, dragPoint.x, dragPoint.z);
      // the field refreshes on its own ≤ 5 Hz clock while the piece moves
    }
  };
  const onUp = (e) => {
    const wasDrag = !!drag;
    endDrag();
    if (!downAt) return;
    const moved = Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y);
    const quick = performance.now() - downAt.t < 500;
    downAt = null;
    if (wasDrag || moved > 6 || !quick) return;
    select(pickAt(e.clientX, e.clientY));
  };
  renderer.domElement.addEventListener('pointerdown', onDown);
  renderer.domElement.addEventListener('pointermove', onMove);
  renderer.domElement.addEventListener('pointerup', onUp);
  renderer.domElement.addEventListener('pointercancel', onUp);

  // ---- resize -------------------------------------------------------------
  function resize() {
    const w = root.clientWidth || 1;
    const hgt = root.clientHeight || Math.round((w * 9) / 16);
    renderer.setSize(w, hgt, false);
    camera.aspect = w / hgt;
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(root);
  resize();

  // ---- loop ---------------------------------------------------------------
  const viewBall = [PITCH.length / 2, PITCH.width / 2, BALL_RADIUS];
  let raf = 0;
  let last = 0;
  let acc = 0;
  let uiClock = 0;
  let disposed = false;

  function frame(now) {
    if (disposed) return;
    // the contract's liveness rule: a canvas that has left the DOM stops its loop
    if (!renderer.domElement.isConnected) { raf = 0; return; }
    raf = requestAnimationFrame(frame);
    const dt = last ? Math.min(0.25, (now - last) / 1000) : FIXED;
    last = now;

    if (S.mode === 'play' && S.playing) {
      acc += dt * S.speed;
      const t0 = performance.now();
      let n = 0;
      while (acc >= FIXED && n < MAX_STEPS_PER_FRAME) {
        tick();
        acc -= FIXED;
        n += 1;
        if (performance.now() - t0 > STEP_BUDGET_MS) break;
      }
      if (acc > FIXED * 4) acc = FIXED * 4;
    } else {
      acc = 0;
    }

    // interpolate pieces
    const alpha = clamp(acc / FIXED, 0, 1);
    const ownerId = match.state.ball.ownerId;
    for (const [id, g] of pieces) {
      const rec = poses.get(id);
      if (!rec || !rec.present) { g.visible = false; continue; }
      g.visible = true;
      rec.rx = lerp(rec.px, rec.x, alpha);
      rec.ry = lerp(rec.py, rec.y, alpha);
      rec.rh = lerpAngle(rec.ph, rec.h, alpha);
      g.position.set(rec.rx, 0, rec.ry);
      g.setHeading(rec.rh);
      g.setHighlight(id === S.selected || id === ownerId);
    }

    // the ball: Rapier's word when it is available, the engine's otherwise
    if (phys && S.mode === 'play') phys.ball.readP(viewBall);
    else {
      const b = match.state.ball;
      viewBall[0] = b.p[0]; viewBall[1] = b.p[1]; viewBall[2] = b.p[2];
    }
    ballMesh.position.set(viewBall[0], Math.max(BALL_RADIUS, viewBall[2]), viewBall[1]);

    // the sphere rides the ball; the field refreshes at ≤ 5 Hz
    sphereClock += dt;
    if (sphereClock >= SPHERE_PERIOD) {
      sphereClock = 0;
      updateSphere();
    }
    if (sphere.group.visible) {
      sphere.group.position.set(viewBall[0], SPHERE_HEIGHT, viewBall[1]);
    }

    for (const nm of netMeshes) nm.geo.attributes.position.needsUpdate = true;
    controls.update();
    renderer.render(scene, camera);

    uiClock += dt;
    if (uiClock > 0.25) {
      uiClock = 0;
      renderHud();
      renderReceipts();
    }
  }
  raf = requestAnimationFrame(frame);
  renderHud();
  updateSphere();

  // QA hook: only with ?debug=1 — lets headless probes read the live scene.
  if (new URLSearchParams(location.search).get('debug') === '1') {
    window.__lab = { scene, pieces, poses, match, squads, S };
  }

  // ---- dispose ------------------------------------------------------------
  return function dispose() {
    if (disposed) return;
    disposed = true;
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    ro.disconnect();
    renderer.domElement.removeEventListener('pointerdown', onDown);
    renderer.domElement.removeEventListener('pointermove', onMove);
    renderer.domElement.removeEventListener('pointerup', onUp);
    renderer.domElement.removeEventListener('pointercancel', onUp);
    controls.dispose();
    try { sphere.dispose(); } catch (_) { /* going away anyway */ }
    scene.remove(sphere.group);
    for (const nm of netMeshes) {
      scene.remove(nm.mesh);
      nm.geo.dispose();
      nm.mat.dispose();
    }
    netMeshes.length = 0;
    for (const g of pieces.values()) g.dispose();
    pieces.clear();
    disposeShared();
    ballGeo.dispose();
    ballMat.dispose();
    pitch.dispose();
    renderer.dispose();
    renderer.domElement.remove();
    if (phys) phys.dispose();
    root.remove();
  };
}
