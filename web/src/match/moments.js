// match/moments.js — real-match moments, replayed with the sphere.
//
// Two routes, one module: #/moments lists what store/match.json indexes, and
// #/moments/<id> replays one moment in the darkroom — kernel pitch, chess
// pieces on the tracked positions, the amber ball, and THE SPHERE on the
// ball carrier: the kick field of the frozen frame, recomputed on pause and
// while scrubbing, next to a readout that puts the kick that was taken
// against the kick the sphere wanted. That comparison is the whole repo in
// two lines.
//
// View contract: export async function render(mountEl, ctx) -> dispose().
// The frozen-state logic lives in ./replay.js (pure, node-tested); the
// contract checks live in ./schema.js. This file owns DOM and three.js only.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createPitch, toWorld } from '../kernel/pitch.js';
import { makePiece } from '../kernel/pieces.js';
import { traceFlight, BALL } from '../kernel/aiming.js';
import { T } from '../core/theme.js';
import { icosphere } from '../geodesic/icosphere.js';
import { kickField } from '../geodesic/kickfield.js';
import { validateMoment, validateMatchIndex } from './schema.js';
import {
  pickCarrier, fieldCtxFor, facingOf, interpState, actualKickDir,
  azElDeg, arcDeg, gapFrames, DEFAULT_KICK_SPEED,
} from './replay.js';

// Family team colours (the performance lab's): team A the bone set, team B
// the slate set. Kit hexes from the moment file stay in the copy, not on the
// pieces — a white Madrid piece on a bone pitch is a piece lost.
const TEAM_TINT = { A: '#EFE6D2', B: '#7C8B96' };
const OUTCOME = ['nothing', 'pass', 'shot'];
const FIELD_HZ = 5;                      // sphere recompute ceiling while scrubbing
const BASE = (import.meta.env && import.meta.env.BASE_URL) || '/';
const storeUrl = (p) => BASE.replace(/\/$/, '') + '/store/' + p;

// ------------------------------------------------------------------- DOM

const el = (tag, cls, ...kids) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  for (const k of kids) {
    if (k == null) continue;
    n.append(typeof k === 'string' ? document.createTextNode(k) : k);
  }
  return n;
};
const chip = (text, mod) => el('span', 'chip' + (mod ? ` chip--${mod}` : ''), text);
const fmt = (v, d = 2) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(d));
const fmtDeg = (x) => (x == null || !Number.isFinite(x) ? '—'
  : `${x < 0 ? '−' : '+'}${Math.abs(x).toFixed(1)}°`);

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} → ${res.status}`);
  return res.json();
}

// ----------------------------------------------------------------- style
//
// The family stylesheet is the shell's; the view carries its own copy of the
// atoms it uses, scoped under .mview and reading the shared tokens with the
// palette hard-coded as fallback, so the view renders lawfully even mounted
// bare. 1px rules, zero radius, two typefaces, one easing.

const STYLE_ID = 'mview-style';
const CSS = `
.mview { --m-serif: var(--serif, "Iowan Old Style", Palatino, "Book Antiqua", Georgia, serif);
  --m-mono: var(--mono, ui-monospace, "SF Mono", Menlo, monospace);
  --m-ease: var(--ease, cubic-bezier(0.22, 1, 0.36, 1));
  --m-fg: var(--fg, #EFE4CB); --m-fg2: var(--fg-2, #B3A382); --m-fg3: var(--fg-3, #B3A382);
  --m-rule: var(--rule, #3A2F1F); --m-bg2: var(--bg-2, #1D1710);
  --m-amber: #FFB454; --m-amber2: #E89B3E; --m-fail: #C56B4A; --m-sage: #7FB98A;
  color: var(--m-fg); font-family: var(--m-serif); }
.mview b, .mview strong { font-weight: 400; }
.mview .kicker { font-family: var(--m-mono); font-size: 10px; letter-spacing: 0.28em;
  text-transform: uppercase; color: var(--m-amber); display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.mview .h-title { font-family: var(--m-serif); font-weight: 400; letter-spacing: -0.01em;
  font-size: clamp(26px, 3vw, 40px); line-height: 1.12; margin-top: 8px; }
.mview .h-sub { font-family: var(--m-serif); font-size: clamp(14px, 1.4vw, 17px);
  color: var(--m-fg2); margin-top: 8px; max-width: 58em; }
.mview .h-sub em { font-style: normal; color: var(--m-amber); }
.mview .chip { display: inline-block; font-family: var(--m-mono); font-size: 8.5px;
  letter-spacing: 0.18em; text-transform: uppercase; border: 1px solid var(--m-rule);
  padding: 2px 7px; color: var(--m-fg2); white-space: nowrap; }
.mview .chip--accent { color: var(--m-amber); border-color: var(--m-amber); }
.mview .chip--fail { color: var(--m-fail); border-color: var(--m-fail); }
.mview .chip--dim { opacity: 0.75; }
.mview .backlink { font-family: var(--m-mono); font-size: 9px; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--m-fg3); text-decoration: none; cursor: pointer; }
.mview .backlink:hover { color: var(--m-amber); }
.mview .tr { display: grid; gap: 10px 16px; align-items: baseline; padding: 7px 0;
  border-bottom: 1px solid var(--m-rule); font-family: var(--m-mono); font-size: 9.5px;
  letter-spacing: 0.14em; text-transform: uppercase; color: var(--m-fg3); min-width: 0; }
.mview .tr:last-child { border-bottom: 0; }
.mview .tr--h { padding: 0 0 8px; font-size: 9px; letter-spacing: 0.24em; color: var(--m-fg2); }
.mview .tr b { font-family: var(--m-serif); font-weight: 400; font-size: 15px; letter-spacing: 0;
  font-variant-numeric: tabular-nums; color: var(--m-fg); text-transform: none; }
.mview .tr .name { font-family: var(--m-serif); font-size: 15px; letter-spacing: 0;
  text-transform: none; color: var(--m-fg); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mview .tr.is-link { cursor: pointer; transition: background 320ms var(--m-ease); }
.mview .tr.is-link:hover { background: rgba(255, 180, 84, 0.04); }
.mview .panel { min-width: 0; border: 1px solid var(--m-rule); background: var(--m-bg2);
  padding: clamp(11px, 1.4vw, 18px); display: flex; flex-direction: column; gap: 10px; }
.mview .panel-h { display: flex; align-items: center; justify-content: space-between; gap: 10px;
  flex-wrap: wrap; font-family: var(--m-mono); font-size: 9px; letter-spacing: 0.22em;
  text-transform: uppercase; color: var(--m-fg2); border-bottom: 1px solid var(--m-rule);
  padding-bottom: 9px; }
.mview .kv { display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
  font-family: var(--m-mono); font-size: 10px; letter-spacing: 0.13em; text-transform: uppercase;
  color: var(--m-fg2); padding: 3px 0; min-width: 0; }
.mview .kv b { font-family: var(--m-serif); font-weight: 400; font-size: 15px; letter-spacing: 0;
  font-variant-numeric: tabular-nums; color: var(--m-fg); text-transform: none;
  white-space: nowrap; text-align: right; }
.mview .kv .why { font-family: var(--m-mono); font-size: 8.5px; letter-spacing: 0.04em;
  text-transform: none; color: var(--m-fg3); opacity: 0.85; text-align: right; max-width: 60%; }
.mview .rule { height: 1px; background: var(--m-rule); margin: 6px 0; }
.mview .mnote { font-family: var(--m-mono); font-size: 8.5px; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--m-fg3); }
.mview .mnote.is-fail { color: var(--m-fail); }
.mview .mgrid { display: grid; grid-template-columns: minmax(0, 1.85fr) minmax(280px, 1fr);
  gap: clamp(12px, 1.6vw, 22px); align-items: start; margin-top: 18px; }
@media (max-width: 1020px) { .mview .mgrid { grid-template-columns: minmax(0, 1fr); } }
.mview .viewer3d { position: relative; aspect-ratio: 16 / 10; background: var(--m-bg2);
  border: 1px solid var(--m-rule); overflow: hidden; }
.mview .viewer3d canvas { position: absolute; inset: 0; width: 100%; height: 100%;
  display: block; cursor: grab; touch-action: none; }
.mview .viewer3d canvas:active { cursor: grabbing; }
.mview .timerow { display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  margin-top: 8px; font-family: var(--m-mono); font-size: 9px; letter-spacing: 0.16em;
  text-transform: uppercase; color: var(--m-fg3); }
.mview .fbtn { appearance: none; background: none; border: 1px solid var(--m-rule);
  color: var(--m-fg3); font-family: var(--m-mono); font-size: 9px; letter-spacing: 0.2em;
  text-transform: uppercase; padding: 4px 10px; cursor: pointer;
  transition: color 320ms var(--m-ease), border-color 320ms var(--m-ease); }
.mview .fbtn:hover { color: var(--m-fg2); border-color: var(--m-fg3); }
.mview .fbtn.is-on { color: var(--m-amber); border-color: var(--m-amber); }
.mview .scenerail { position: relative; flex: 1; min-width: 160px; display: flex; align-items: center; }
.mview .scenerail input[type="range"] { width: 100%; accent-color: var(--m-amber2);
  height: 14px; background: transparent; }
.mview .scenerail .tick { position: absolute; top: 0; bottom: 0; width: 1px;
  background: var(--m-amber2); pointer-events: none; }
.mview .scenerail .tick--fail { background: var(--m-fail); opacity: 0.55; }
.mview .flabel { font-variant-numeric: tabular-nums; white-space: nowrap; }
.mview .section-head { display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap;
  border-bottom: 1px solid var(--m-rule); padding-bottom: 10px; margin: 26px 0 12px; }
.mview .section-head .t { font-family: var(--m-serif); font-size: clamp(18px, 1.8vw, 24px); }
.mview .section-head .m { font-family: var(--m-mono); font-size: 9px; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--m-fg3); margin-left: auto; }
@media (prefers-reduced-motion: reduce) {
  .mview * { transition: none !important; animation: none !important; }
}`;

function ensureStyle() {
  if (document.getElementById(STYLE_ID)) return;
  const s = document.createElement('style');
  s.id = STYLE_ID;
  s.textContent = CSS;
  document.head.appendChild(s);
}

// ---------------------------------------------------------------- view

/**
 * @param {HTMLElement} mountEl
 * @param {{theme: object}} ctx
 * @returns {Promise<Function>} dispose
 */
export async function render(mountEl, ctx) {
  const theme = ctx?.theme ?? T;
  ensureStyle();
  const root = el('div', 'mview');
  mountEl.appendChild(root);

  let disposeInner = null;
  const routeId = () => {
    const m = (location.hash || '').match(/^#\/moments\/([^/?#]+)/);
    return m ? decodeURIComponent(m[1]) : null;
  };

  const show = async () => {
    if (disposeInner) { disposeInner(); disposeInner = null; }
    root.textContent = '';
    try {
      const id = routeId();
      disposeInner = id
        ? await renderDetail(root, id, theme)
        : await renderIndex(root);
    } catch (err) {
      root.textContent = '';
      root.append(
        el('div', 'kicker', 'moments'),
        el('div', 'mnote is-fail', `could not load — ${String(err && err.message || err).toLowerCase()}`),
        el('div', 'mnote', 'run tools/make_demo_moment.mjs (or the pipeline) so store/ has content'),
      );
    }
  };

  // The shell may re-route on its own; if it does not, the view handles its
  // own index ↔ detail switches while the hash stays inside #/moments.
  const onHash = () => {
    if (!root.isConnected) return;
    if (!(location.hash || '').startsWith('#/moments')) return;
    show();
  };
  addEventListener('hashchange', onHash);
  await show();

  return () => {
    removeEventListener('hashchange', onHash);
    if (disposeInner) { disposeInner(); disposeInner = null; }
    root.remove();
  };
}

export default render;

// --------------------------------------------------------------- index

async function renderIndex(root) {
  const j = await fetchJson(storeUrl('match.json'));
  const errs = validateMatchIndex(j);

  root.append(
    el('div', 'kicker', 'el clásico · decisive moments',
      j.fixture ? chip('fixture', 'accent') : null),
    el('div', 'h-title', j.match?.name || '—'),
    el('div', 'h-sub',
      `${(j.match?.competition || '').toLowerCase()} · ${j.match?.date || '—'} · ${(j.match?.venue || '').toLowerCase()} — `,
      'each row is one decisive window read from the broadcast into frozen game states. ',
      el('em', '', 'open a moment to put the sphere on the ball.')),
  );

  if (errs.length) {
    for (const e of errs) root.append(el('div', 'mnote is-fail', e.toLowerCase()));
    return () => {};
  }

  const cols = '110px minmax(0, 1.3fr) minmax(0, 1fr) 90px 90px';
  const table = el('div', '');
  const head = el('div', 'tr tr--h',
    el('span', '', 'time'), el('span', '', 'moment'), el('span', '', 'team'),
    el('span', '', 'kicker'), el('span', '', 'p(goal)'));
  head.style.gridTemplateColumns = cols;
  table.append(head);

  const teamName = (side) =>
    j.teams?.[side === 'home' ? 'A' : side === 'away' ? 'B' : side]?.name || side || '—';

  for (const r of j.moments) {
    const row = el('div', 'tr is-link');
    row.style.gridTemplateColumns = cols;
    row.append(
      el('b', '', r.event?.gameTime || '—'),
      el('span', 'name', r.event?.label || r.id),
      el('span', '', (teamName(r.event?.team) || '—').toLowerCase()),
      el('b', '', r.kicker != null ? `${(r.kickerTeam || '').toLowerCase()} ${r.kicker}`.trim() : '—'),
      el('b', '', '—'),                    // p(goal): computed live later
    );
    row.addEventListener('click', () => { location.hash = `#/moments/${r.id}`; });
    table.append(row);
  }
  if (!j.moments.length) {
    table.append(el('div', 'mnote', 'no moments in the store yet — the pipeline writes them'));
  }

  root.append(
    el('div', 'section-head', el('span', 't', 'The moments'),
      el('span', 'm', `${j.moments.length} indexed · p(goal) computed live in the viewer`)),
    table,
  );
  return () => {};
}

// -------------------------------------------------------------- detail

async function renderDetail(root, id, theme) {
  const [moment, index] = await Promise.all([
    fetchJson(storeUrl(`moments/${id}.json`)),
    fetchJson(storeUrl('match.json')).catch(() => null),
  ]);

  const errs = validateMoment(moment);
  const back = el('a', 'backlink', '← moments');
  back.addEventListener('click', (e) => { e.preventDefault(); location.hash = '#/moments'; });

  if (errs.length) {
    root.append(
      el('div', 'kicker', `moment · ${id}`), back,
      el('div', 'h-sub', 'this file does not honour the moment contract, so nothing is drawn from it:'),
      ...errs.map((e) => el('div', 'mnote is-fail', e.toLowerCase())),
    );
    return () => {};
  }

  const prov = moment.provenance;
  const fixture = !!index?.fixture;
  const kickerLabel = `${moment.attack.team.toLowerCase()} ${moment.kick.kicker}`;

  root.append(
    el('div', 'kicker', back, `moment · ${moment.id}`,
      fixture ? chip('fixture', 'accent') : null,
      chip(`ball ${prov.ball}`, prov.ball === 'measured' ? 'dim' : 'fail'),
      chip(`positions ${prov.positions}`, 'dim'),
      chip(`velocities ${prov.velocities}`, 'dim')),
    el('div', 'h-title',
      `${moment.event.label} · ${moment.event.gameTime} · ${moment.teams[moment.attack.team].name}`),
    el('div', 'h-sub',
      `${moment.teams.A.name.toLowerCase()} v ${moment.teams.B.name.toLowerCase()} — `,
      `${moment.frames.length} frames at ${moment.source.fps} fps. the sphere sits on the ball carrier: `,
      el('em', '', 'every direction scored, the best one drawn, the taken one measured against it.')),
  );

  // ---- layout ----
  const wrap = el('div', 'viewer3d');
  const playBtn = el('button', 'fbtn', 'play');
  const speedBtns = [0.5, 1, 2].map((s) => el('button', 'fbtn' + (s === 1 ? ' is-on' : ''), `×${s}`));
  const range = document.createElement('input');
  range.type = 'range';
  range.min = '0';
  range.max = String(moment.frames.length - 1);
  range.step = '1';
  range.value = String(moment.kick.frame);
  const rail = el('div', 'scenerail', range);
  const flabel = el('span', 'flabel', '');
  const gapNote = el('span', 'mnote is-fail', 'ball withheld this frame — the gap stays a gap');
  gapNote.style.display = 'none';
  const timerow = el('div', 'timerow', playBtn, ...speedBtns, rail, flabel, gapNote);

  // rail ticks: amber at the kick, fail where the record admits a hole
  const nF = moment.frames.length;
  const pct = (i) => (nF > 1 ? `${((i / (nF - 1)) * 100).toFixed(2)}%` : '0%');
  const kickTick = el('i', 'tick');
  kickTick.style.left = pct(moment.kick.frame);
  rail.append(kickTick);
  const gaps = gapFrames(moment);
  for (const i of gaps) {
    const t = el('i', 'tick tick--fail');
    t.style.left = pct(i);
    rail.append(t);
  }

  const readout = el('div', 'panel');
  const left = el('div', '', wrap, timerow);
  root.append(el('div', 'mgrid', left, readout));

  // ---- three ----
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  wrap.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 16 / 10, 0.1, 700);

  const L = moment.pitch.length, W = moment.pitch.width;
  const dirX = moment.attack.goal.x > L / 2 ? 1 : -1;
  const tx = L / 2 + dirX * L * 0.30;
  camera.position.set(tx - dirX * 30, 26, W / 2 + 46);

  const pitchH = createPitch(scene, { atmosphere: true, lights: true, goals: true });

  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(tx, 1.0, W / 2);
  controls.enableDamping = !reduced;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.minDistance = 8;
  controls.maxDistance = 220;
  controls.update();

  // pieces — one per body the record ever saw; GK is the king, an outfield
  // track without a resolved position is the family's pawn, honestly
  const reg = new Map();
  for (const f of moment.frames) {
    for (const q of f.players) {
      const key = `${q.team}:${q.id}`;
      if (!reg.has(key)) reg.set(key, { team: q.team, id: q.id, gk: q.gk });
    }
  }
  for (const r of reg.values()) {
    r.piece = makePiece(r.gk ? 'king' : 'pawn', {
      color: TEAM_TINT[r.team],
      side: r.team === 'A' ? 'a' : 'b',
      label: String(r.id),
    });
    r.piece.visible = false;
    scene.add(r.piece);
  }

  // the ball — small amber sphere with a soft additive glow
  const ballGeo = new THREE.SphereGeometry(0.11, 20, 14);
  const ballMat = new THREE.MeshStandardMaterial({
    color: theme.amber, emissive: theme.amber2, emissiveIntensity: 0.55,
    roughness: 0.4, metalness: 0.0,
  });
  const ballMesh = new THREE.Mesh(ballGeo, ballMat);
  const glowCanvas = document.createElement('canvas');
  glowCanvas.width = glowCanvas.height = 64;
  {
    const g = glowCanvas.getContext('2d');
    const rad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    rad.addColorStop(0, 'rgba(255,255,255,0.9)');
    rad.addColorStop(0.4, 'rgba(255,255,255,0.28)');
    rad.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = rad;
    g.fillRect(0, 0, 64, 64);
  }
  const glowTex = new THREE.CanvasTexture(glowCanvas);
  const glowMat = new THREE.SpriteMaterial({
    map: glowTex, color: theme.amber, transparent: true, opacity: 0.55,
    depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const glow = new THREE.Sprite(glowMat);
  glow.scale.set(0.9, 0.9, 1);
  const ballG = new THREE.Group();
  ballG.add(ballMesh, glow);
  scene.add(ballG);

  // poses — MHR bones, when the pipeline has measured them; guarded path
  const poseLayer = makePoseLayer(scene, moment, theme);

  // ---- the sphere ----
  const SPH = icosphere(3);
  let vis = null;
  try {
    const mod = await import('../spherevis/spherevis.js');
    vis = mod.createKickSphere({ radius: 2.6, subdiv: 3 });
    vis.group.visible = false;
    scene.add(vis.group);
  } catch (_) {
    readout.append(el('div', 'mnote is-fail', 'spherevis unavailable — field computed, sphere not drawn'));
  }

  // ---- readout ----
  const kvRow = (k, why) => {
    const b = el('b', '', '—');
    const row = el('div', 'kv', el('span', '', k), b);
    if (why) row.append(el('span', 'why', why));
    return { row, b };
  };

  readout.append(el('div', 'panel-h',
    el('span', '', `the verdict · frame ${moment.kick.frame}`),
    chip(`kicker ${kickerLabel}`, 'accent')));

  const took = kvRow('the kick that was taken');
  const want = kvRow('the kick the sphere wanted');
  const wantWhy = el('div', 'kv', el('span', '', 'outcome'), el('b', '', '—'));
  const sep = kvRow('separation', 'great arc, taken vs wanted');
  const spd = kvRow('strike speed');
  readout.append(took.row, want.row, wantWhy, sep.row, spd.row, el('div', 'rule'));

  readout.append(el('div', 'panel-h', el('span', '', 'frozen state · live'),
    el('span', '', 'pause or scrub')));
  const liveCar = kvRow('carrier');
  const liveBest = kvRow('best direction');
  const liveP = kvRow('p(best)');
  const liveRx = kvRow('receiver');
  readout.append(liveCar.row, liveBest.row, liveP.row, liveRx.row);

  if (prov.notes?.length) {
    readout.append(el('div', 'rule'),
      ...prov.notes.slice(0, 3).map((n) => el('div', 'mnote', n.toLowerCase())));
  }

  // the thesis, computed once from the frozen kick frame
  let theKick = null;                    // {ctx, best} — the ghost flies this
  {
    const kc = pickCarrier(moment, moment.kick.frame);
    const takenDir = actualKickDir(moment);
    let bestK = null;
    if (kc) {
      const kctx = fieldCtxFor(moment, moment.kick.frame, kc);
      bestK = kickField(SPH, kctx).best;
      if (bestK) theKick = { ctx: kctx, best: bestK };
    }
    if (takenDir) {
      const a = azElDeg(takenDir);
      took.b.textContent = `az ${fmtDeg(a.az)} · el ${fmtDeg(a.el)}`;
    } else {
      took.row.append(el('span', 'why', 'ball withheld around the kick — no direction to read'));
    }
    if (bestK) {
      const a = azElDeg(bestK.dir);
      want.b.textContent = `az ${fmtDeg(a.az)} · el ${fmtDeg(a.el)}`;
      wantWhy.lastChild.textContent = `${OUTCOME[bestK.outcome]} · p ${fmt(bestK.value)}`
        + (bestK.receiver ? ` → ${bestK.receiver.team.toLowerCase()} ${bestK.receiver.id}` : '');
    }
    if (takenDir && bestK) sep.b.textContent = `${arcDeg(takenDir, bestK.dir).toFixed(1)}°`;
    spd.b.textContent = moment.kick.speedEst != null
      ? `${fmt(moment.kick.speedEst, 1)} m/s`
      : `${DEFAULT_KICK_SPEED} m/s`;
    spd.row.append(el('span', 'why',
      moment.kick.speedEst != null ? 'kick.speedEst' : 'no estimate — kernel default'));
  }

  // ---- the ghost ball ----------------------------------------------------
  // Press G (or the GHOST button): the kick the sphere wanted, flown through
  // the kernel integrator as a sienna arc, beside the amber trail of what the
  // record says actually happened. The counterfactual, drawn.
  let ghostBtn = null;
  const ghostBits = [];                  // {obj, geo, mat} to dispose
  if (theKick) {
    const { ctx, best } = theKick;
    const mkLine = (pts, color, dashed) => {
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = dashed
        ? new THREE.LineDashedMaterial({ color, dashSize: 0.5, gapSize: 0.35,
            transparent: true, opacity: 0.9 })
        : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 });
      const line = new THREE.Line(geo, mat);
      if (dashed) line.computeLineDistances();
      line.visible = false;
      scene.add(line);
      ghostBits.push({ obj: line, geo, mat });
      return line;
    };
    // the wanted flight, traced by the same integrator the score used
    const wpts = [];
    const v0 = best.dir.map((c) => c * ctx.speed);
    const gx = ctx.goal ? ctx.goal.x : null;
    const gs = gx != null ? Math.sign(gx - ctx.from[0]) || 1 : 0;
    traceFlight([ctx.from[0], ctx.from[1], BALL.radius], v0, 0, {
      dt: 0.02, maxT: 2.6,
      onStep: (p) => {
        wpts.push(toWorld([p[0], p[1]], p[2]).clone());
        // a wanted SHOT ends its story half a metre past the goal line
        return !(best.outcome === 2 && gx != null && (p[0] - gx) * gs > 0.5);
      },
    });
    const ghostLine = mkLine(wpts, T.sienna2 || '#C25E32', true);
    // the recorded flight, where the record has a ball
    const apts = [];
    const f0 = moment.kick.frame;
    for (let i = f0; i < Math.min(nF, f0 + Math.round(2.6 * (moment.source.fps || 12.5))); i++) {
      const b = moment.frames[i].ball;
      if (b) apts.push(toWorld([b[0], b[1]], b[2]).clone());
    }
    const takenLine = apts.length > 1 ? mkLine(apts, T.amber || '#FFB454', false) : null;

    let ghostOn = false;
    ghostBtn = el('button', 'fbtn', 'ghost');
    const setGhost = (v) => {
      ghostOn = v;
      ghostBtn.classList.toggle('is-on', v);
      ghostLine.visible = v;
      if (takenLine) takenLine.visible = v;
    };
    ghostBtn.addEventListener('click', () => setGhost(!ghostOn));
    timerow.insertBefore(ghostBtn, rail);
    const onKey = (e) => {
      if (e.key === 'g' && !e.metaKey && !e.ctrlKey) setGhost(!ghostOn);
    };
    addEventListener('keydown', onKey);
    ghostBits.push({ obj: null, geo: null, mat: null, off: () => removeEventListener('keydown', onKey) });
  }

  // ---- playback state ----
  const fps = moment.source.fps || 12.5;
  let frameF = moment.kick.frame;
  let playing = false;
  let speed = 1;
  let disposed = false;

  const liveReadout = (r) => {
    if (!r) {
      liveCar.b.textContent = '—';
      liveBest.b.textContent = '—';
      liveP.b.textContent = '—';
      liveRx.b.textContent = '—';
      return;
    }
    liveCar.b.textContent = `${r.carrier.player.team.toLowerCase()} ${r.carrier.player.id}`;
    const best = r.field.best;
    if (!best) {
      liveBest.b.textContent = '—';
      liveP.b.textContent = '0.00';
      liveRx.b.textContent = '—';
      return;
    }
    const a = azElDeg(best.dir);
    liveBest.b.textContent = `${OUTCOME[best.outcome]} · az ${fmtDeg(a.az)} · el ${fmtDeg(a.el)}`;
    liveP.b.textContent = fmt(best.value);
    liveRx.b.textContent = best.receiver
      ? `${best.receiver.team.toLowerCase()} ${best.receiver.id}` : '—';
  };

  // frozen-state field: immediate on pause, ≤ FIELD_HZ while scrubbing
  let lastFieldAt = 0;
  let fieldTimer = 0;
  const computeFieldNow = (f) => {
    if (disposed) return;
    lastFieldAt = performance.now();
    const fi = Math.max(0, Math.min(nF - 1, Math.round(f)));
    const carrier = pickCarrier(moment, fi);
    if (!carrier) {
      if (vis) vis.group.visible = false;
      liveReadout(null);
      return;
    }
    const ctx = fieldCtxFor(moment, fi, carrier);
    const field = kickField(SPH, ctx);
    if (vis) {
      vis.group.visible = true;
      vis.group.position.copy(toWorld(ctx.from, ctx.fromZ));
      vis.update(field, { facing: facingOf(carrier, ctx), level: 0.7 });
    }
    liveReadout({ field, carrier, fi });
  };
  const scheduleField = (f) => {
    const wait = Math.max(0, 1000 / FIELD_HZ - (performance.now() - lastFieldAt));
    clearTimeout(fieldTimer);
    fieldTimer = setTimeout(() => computeFieldNow(f), wait);
  };

  const applyState = (f) => {
    const st = interpState(moment.frames, f);
    const seen = new Set();
    for (const q of st.players) {
      const key = `${q.team}:${q.id}`;
      const r = reg.get(key);
      if (!r) continue;
      seen.add(key);
      r.piece.visible = true;
      r.piece.position.set(q.p[0], 0, q.p[1]);
      const s = Math.hypot(q.v[0], q.v[1]);
      if (s > 0.4) r.piece.setHeading(Math.atan2(q.v[1], q.v[0]));
    }
    for (const [key, r] of reg) if (!seen.has(key)) r.piece.visible = false;

    if (st.ball) {
      ballG.visible = true;
      ballG.position.copy(toWorld([st.ball[0], st.ball[1]], st.ball[2]));
      gapNote.style.display = 'none';
    } else {
      ballG.visible = false;
      gapNote.style.display = '';
    }

    const carrier = pickCarrier(moment, Math.max(0, Math.min(nF - 1, Math.round(f))));
    const carKey = carrier ? `${carrier.player.team}:${carrier.player.id}` : null;
    for (const [key, r] of reg) r.piece.setHighlight(key === carKey);

    if (poseLayer) poseLayer.update(st);
    flabel.textContent = `f ${Math.round(f)} · ${st.t.toFixed(2)} s`;
  };

  const setPlaying = (v) => {
    playing = v;
    playBtn.textContent = v ? 'pause' : 'play';
    playBtn.classList.toggle('is-on', v);
    if (v) {
      if (frameF >= nF - 1) frameF = 0;
      if (vis) vis.group.visible = false;   // the sphere reads frozen states only
      liveReadout(null);
    } else {
      computeFieldNow(frameF);
    }
  };

  playBtn.addEventListener('click', () => setPlaying(!playing));
  speedBtns.forEach((b, i) => b.addEventListener('click', () => {
    speed = [0.5, 1, 2][i];
    speedBtns.forEach((x, k) => x.classList.toggle('is-on', k === i));
  }));
  range.addEventListener('input', () => {
    if (playing) setPlaying(false);
    frameF = +range.value;
    applyState(frameF);
    scheduleField(frameF);
  });

  // ---- loop ----
  const clock = new THREE.Clock();
  let raf = 0;
  const tick = () => {
    if (disposed || !renderer.domElement.isConnected) return;   // rAF dies with the canvas
    raf = requestAnimationFrame(tick);
    const dt = Math.min(clock.getDelta(), 0.1);
    if (playing) {
      frameF += dt * fps * speed;
      if (frameF >= nF - 1) { frameF = nF - 1; setPlaying(false); }
      range.value = String(Math.round(frameF));
      applyState(frameF);
    }
    controls.update();
    renderer.render(scene, camera);
  };

  const ro = new ResizeObserver(() => {
    const w = wrap.clientWidth, h = wrap.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  });
  ro.observe(wrap);

  applyState(frameF);
  computeFieldNow(frameF);
  raf = requestAnimationFrame(tick);

  return () => {
    disposed = true;
    cancelAnimationFrame(raf);
    clearTimeout(fieldTimer);
    ro.disconnect();
    controls.dispose();
    for (const r of reg.values()) { scene.remove(r.piece); r.piece.dispose(); }
    scene.remove(ballG);
    ballGeo.dispose(); ballMat.dispose(); glowMat.dispose(); glowTex.dispose();
    if (poseLayer) poseLayer.dispose();
    for (const g of ghostBits) {
      if (g.off) g.off();
      if (g.obj) scene.remove(g.obj);
      if (g.geo) g.geo.dispose();
      if (g.mat) g.mat.dispose();
    }
    if (vis) { scene.remove(vis.group); vis.dispose(); }
    pitchH.dispose();
    renderer.dispose();
  };
}

// ---------------------------------------------------------------- poses
//
// SAM 3D Body's MHR joints, drawn as bone-white segments with amber joints,
// anchored at the player's pitch position. The fixture ships no poses, so
// this path stays dark until the pipeline measures some — but it is code,
// not a promise. Joints arrive in millimetres; the root is put on the piece
// base by removing the root's horizontal offset and grounding the lowest
// joint of the frame.

// Kinematic parents for the SMPL-family body chain the MHR shares for its
// first 24 joints; extremity joints beyond it draw as points only until the
// pipeline pins the full MHR-70 topology.
const POSE_PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21];

function makePoseLayer(scene, moment, theme) {
  if (!Array.isArray(moment.poses) || moment.poses.length === 0) return null;

  const group = new THREE.Group();
  group.name = 'poses';
  scene.add(group);
  const owned = [];

  const recs = moment.poses.map((rec) => {
    const nJ = rec.joints[0].length;
    const edges = [];
    for (let j = 1; j < Math.min(nJ, POSE_PARENT.length); j++) {
      if (POSE_PARENT[j] >= 0) edges.push([POSE_PARENT[j], j]);
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position',
      new THREE.BufferAttribute(new Float32Array(edges.length * 6), 3));
    const lineMat = new THREE.LineBasicMaterial({
      color: theme.bone, transparent: true, opacity: 0.85,
    });
    const lines = new THREE.LineSegments(lineGeo, lineMat);
    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute('position',
      new THREE.BufferAttribute(new Float32Array(nJ * 3), 3));
    const ptMat = new THREE.PointsMaterial({
      color: theme.amber, size: 0.055, transparent: true, opacity: 0.9,
    });
    const pts = new THREE.Points(ptGeo, ptMat);
    const g = new THREE.Group();
    g.add(lines, pts);
    g.visible = false;
    group.add(g);
    owned.push(lineGeo, lineMat, ptGeo, ptMat);
    return { rec, g, lines, pts, edges, nJ };
  });

  const update = (st) => {
    for (const r of recs) {
      // shirt numbers repeat across teams; the attacking team wins the tie,
      // same law as replay.js resolveKicker
      const q = st.players.find((p) => p.id === r.rec.player && p.team === moment.attack.team)
        || st.players.find((p) => p.id === r.rec.player) || null;
      const idx = Math.round((st.t - r.rec.t0) * r.rec.fps);
      if (!q || idx < 0 || idx >= r.rec.joints.length) { r.g.visible = false; continue; }
      const J = r.rec.joints[idx];
      // mm → m; root on the piece base; lowest joint grounded
      const rx = J[0][0] / 1000, ry = J[0][1] / 1000;
      let minZ = Infinity;
      for (const j of J) minZ = Math.min(minZ, j[2] / 1000);
      const put = (arr, k, j) => {
        arr[k] = q.p[0] + (j[0] / 1000 - rx);
        arr[k + 1] = j[2] / 1000 - minZ;
        arr[k + 2] = q.p[1] + (j[1] / 1000 - ry);
      };
      const lp = r.lines.geometry.attributes.position.array;
      r.edges.forEach(([a, b], e) => { put(lp, e * 6, J[a]); put(lp, e * 6 + 3, J[b]); });
      r.lines.geometry.attributes.position.needsUpdate = true;
      const pp = r.pts.geometry.attributes.position.array;
      J.forEach((j, k) => put(pp, k * 3, j));
      r.pts.geometry.attributes.position.needsUpdate = true;
      r.g.visible = true;
    }
  };

  const dispose = () => {
    scene.remove(group);
    for (const o of owned) o.dispose();
  };

  return { update, dispose };
}
