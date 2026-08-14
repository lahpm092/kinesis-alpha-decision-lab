#!/usr/bin/env node
// tools/make_demo_moment.mjs — a deterministic FIXTURE moment for the viewer.
//
// Writes store/match.json and store/moments/demo-h2-8512.json following the
// moment schema in docs/ARCHITECTURE.md EXACTLY. Everything here is invented
// plausible geometry — a stand-in so the match viewer can be built and tested
// before the perception pipeline lands — and it says so: match.json carries
// "fixture": true and the moment's provenance is `modelled` with notes.
// The real pipeline (pipeline/08_export.py) replaces both files with the same
// schema; nothing in web/ should care which one it is reading.
//
// The synthesized window: 18 s at 12.5 fps (226 frames) of a late Real Madrid
// (team B) move at the Camp Nou 105-end — circulation on the right, a through
// ball in behind at t ≈ 12.4 s, and a first-time-ish shot by the number 9 at
// frame 200 (t = 16.0 s) into the far top corner. Ball legs follow the
// kernel's own laws: ground passes decelerate at BALL.roll exactly as
// stepBall's turf branch does, and the shot is integrated with the kernel
// stepBall itself, elevation solved by bisection to hit the corner.
//
// Deterministic: one seeded PRNG, no Date, no Math.random — re-running
// reproduces both files byte for byte.
//
// Run: node tools/make_demo_moment.mjs

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { BALL, stepBall } from '../web/src/kernel/aiming.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const STORE = join(ROOT, 'store');

// ---------------------------------------------------------------- constants

const FPS = 12.5;
const DT = 1 / FPS;                 // 0.08 s
const DUR = 18.0;                   // s
const NF = Math.round(DUR * FPS) + 1;   // 226 frames, t = 0 .. 18.0
const KICK_FRAME = 200;             // t = 16.0 s
const KICK_SPEED = 27.5;            // m/s, becomes kick.speedEst
const GOAL = { x: 105, y: 34, halfWidth: 3.66, height: 2.44 };
const CORNER = [105, 36.7, 2.10];   // aim: inside the far post, under the bar
const BALL_GAP = [118, 122];        // frames with ball withheld (occlusion)

// ------------------------------------------------------------------- prng

/** mulberry32 — small, seeded, deterministic. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(0xc1a51c0);

// ------------------------------------------------------------------ tracks
//
// Each player is a list of [t, x, y] waypoints, sampled with a C1 cubic
// Hermite (tangents from neighbour differences) plus a small seeded sway so
// nobody moves on rails. Waypoints are pinned wherever the ball script needs
// a body: receptions, the through-ball run, the strike point.

// Team A — Barcelona, defending the 105-end goal in this window.
const TEAM_A = [
  { id: 1, gk: true, wp: [[0, 103.0, 33.6], [6, 103.2, 33.0], [12, 103.3, 33.8], [15, 103.3, 34.4], [16, 103.5, 34.8], [16.6, 104.3, 36.0], [18, 104.4, 36.3]] },
  { id: 3, gk: false, wp: [[0, 88.5, 30.0], [6, 89.5, 30.5], [12, 91.0, 31.5], [14.2, 92.5, 33.0], [16, 94.6, 33.8], [17, 95.8, 34.6], [18, 96.2, 35.0]] },
  { id: 14, gk: false, wp: [[0, 88.0, 38.0], [6, 89.0, 37.5], [12, 91.5, 36.8], [14.2, 93.0, 36.2], [16, 94.6, 35.6], [18, 95.8, 35.6]] },
  { id: 18, gk: false, wp: [[0, 87.0, 50.0], [6, 88.5, 49.0], [12, 91.0, 47.5], [16, 93.2, 46.0], [18, 94.0, 45.2]] },
  { id: 20, gk: false, wp: [[0, 87.5, 18.5], [6, 88.5, 17.8], [12, 91.0, 17.0], [14, 92.6, 15.8], [16, 94.0, 15.2], [18, 95.0, 15.4]] },
  { id: 5, gk: false, wp: [[0, 79.0, 33.0], [6, 81.5, 32.0], [12, 85.0, 32.5], [16, 88.5, 33.0], [18, 89.5, 33.5]] },
  { id: 8, gk: false, wp: [[0, 77.5, 42.0], [6, 80.0, 41.0], [12, 83.5, 40.0], [16, 86.5, 39.0], [18, 87.5, 38.6]] },
  { id: 4, gk: false, wp: [[0, 78.0, 24.0], [6, 80.5, 25.0], [12, 84.0, 26.5], [16, 87.0, 27.5], [18, 88.0, 28.0]] },
  { id: 10, gk: false, wp: [[0, 70.0, 36.0], [6, 72.0, 36.5], [12, 75.0, 36.0], [16, 78.0, 35.5], [18, 79.0, 35.5]] },
  // Team A also wears a 9 — deliberately, so id resolution against
  // kick.kicker has the duplicate-shirt case to chew on.
  { id: 9, gk: false, wp: [[0, 64.0, 30.0], [6, 66.0, 30.5], [12, 69.0, 31.5], [16, 72.0, 32.0], [18, 73.0, 32.0]] },
  { id: 11, gk: false, wp: [[0, 66.0, 47.0], [6, 68.0, 46.5], [12, 71.0, 45.5], [16, 74.0, 45.0], [18, 74.8, 44.8]] },
];

// Team B — Real Madrid, attacking the 105-end goal.
const TEAM_B = [
  { id: 1, gk: true, wp: [[0, 9.5, 33.5], [6, 10.0, 34.0], [12, 10.5, 34.0], [18, 11.0, 34.2]] },
  { id: 2, gk: false, wp: [[0, 60.0, 12.0], [6, 64.0, 13.0], [12, 69.0, 14.0], [16, 74.0, 15.0], [18, 76.0, 15.5]] },
  { id: 4, gk: false, wp: [[0, 54.0, 28.0], [6, 56.0, 28.5], [12, 58.5, 29.5], [18, 61.0, 30.0]] },
  { id: 5, gk: false, wp: [[0, 54.0, 41.0], [6, 56.0, 40.5], [12, 58.5, 40.0], [18, 61.0, 39.5]] },
  { id: 12, gk: false, wp: [[0, 58.0, 55.0], [6, 61.5, 54.0], [12, 66.0, 53.0], [18, 70.0, 52.0]] },
  { id: 14, gk: false, wp: [[0, 64.0, 33.0], [6, 66.5, 32.0], [12, 69.5, 31.5], [18, 72.5, 31.5]] },
  { id: 8, gk: false, wp: [[0, 68.0, 25.5], [2.0, 71.5, 25.8], [3.4, 74.0, 26.0], [5.4, 78.0, 27.0], [8, 79.5, 27.8], [12, 81.5, 29.0], [16, 84.0, 30.0], [18, 85.0, 30.5]] },
  { id: 10, gk: false, wp: [[0, 66.0, 38.0], [2.0, 71.0, 37.0], [4, 73.0, 35.5], [7, 76.0, 33.5], [10.8, 80.0, 31.0], [12.4, 82.0, 33.0], [14.5, 85.5, 33.5], [16, 87.5, 33.5], [18, 88.5, 34.0]] },
  { id: 7, gk: false, wp: [[0, 74.0, 14.0], [3, 78.0, 14.5], [6.8, 83.0, 16.0], [9.6, 87.0, 18.0], [12, 89.5, 16.5], [15, 93.0, 15.0], [18, 95.5, 15.5]] },
  { id: 9, gk: false, wp: [[0, 76.0, 42.0], [4, 78.0, 40.0], [8, 80.5, 38.0], [11, 82.5, 37.0], [12.4, 83.8, 36.6], [14.2, 91.0, 35.0], [16.0, 94.2, 32.5], [16.8, 95.6, 32.4], [18, 96.6, 32.8]] },
  { id: 11, gk: false, wp: [[0, 74.0, 50.0], [6, 78.0, 49.0], [12, 84.0, 48.0], [16, 88.0, 46.5], [18, 89.5, 46.0]] },
];

/** Cubic Hermite through [t, x, y] waypoints, tangents from neighbours. */
function sampleTrack(wp, t) {
  if (t <= wp[0][0]) return [wp[0][1], wp[0][2]];
  const last = wp[wp.length - 1];
  if (t >= last[0]) return [last[1], last[2]];
  let k = 0;
  while (k < wp.length - 2 && t > wp[k + 1][0]) k++;
  const [t0, x0, y0] = wp[k];
  const [t1, x1, y1] = wp[k + 1];
  const h = t1 - t0;
  const u = (t - t0) / h;
  const tan = (i) => {
    const a = wp[Math.max(0, i - 1)], b = wp[Math.min(wp.length - 1, i + 1)];
    const dt = b[0] - a[0] || 1;
    return [(b[1] - a[1]) / dt, (b[2] - a[2]) / dt];
  };
  const m0 = tan(k), m1 = tan(k + 1);
  const u2 = u * u, u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
  return [
    h00 * x0 + h10 * h * m0[0] + h01 * x1 + h11 * h * m1[0],
    h00 * y0 + h10 * h * m0[1] + h01 * y1 + h11 * h * m1[1],
  ];
}

// Per-player sway: two slow seeded sinusoids, amplitude ~0.1 m. Enough to
// break the rails, small enough that every reception still lands in reach.
function makeSway() {
  const ax = 0.06 + rnd() * 0.07, ay = 0.06 + rnd() * 0.07;
  const fx = 0.18 + rnd() * 0.2, fy = 0.18 + rnd() * 0.2;
  const px = rnd() * Math.PI * 2, py = rnd() * Math.PI * 2;
  return (t) => [ax * Math.sin(2 * Math.PI * fx * t + px),
                 ay * Math.sin(2 * Math.PI * fy * t + py)];
}

// Sample all 22 tracks at every frame.
const squads = [];
for (const [team, list] of [['A', TEAM_A], ['B', TEAM_B]]) {
  for (const spec of list) {
    const sway = makeSway();
    const pos = [];
    for (let i = 0; i < NF; i++) {
      const t = i * DT;
      const p = sampleTrack(spec.wp, t);
      const s = sway(t);
      pos.push([p[0] + s[0], p[1] + s[1]]);
    }
    squads.push({ id: spec.id, team, gk: spec.gk, pos });
  }
}

const playerAt = (team, id) => squads.find((q) => q.team === team && q.id === id);

// -------------------------------------------------------------------- ball
//
// A script of legs. Dribbles ride the carrier's track (ball a touch ahead of
// the feet); passes roll in a straight line decelerating at BALL.roll — the
// exact turf law stepBall applies — with v0 chosen to arrive on schedule; the
// shot is integrated with stepBall itself.

const LEGS = [
  { type: 'dribble', t0: 0.0, t1: 2.0, id: 10 },
  { type: 'pass', t0: 2.0, t1: 3.4, toId: 8 },
  { type: 'dribble', t0: 3.4, t1: 5.4, id: 8 },
  { type: 'pass', t0: 5.4, t1: 6.8, toId: 7 },
  { type: 'dribble', t0: 6.8, t1: 9.6, id: 7 },
  { type: 'pass', t0: 9.6, t1: 10.8, toId: 10 },
  { type: 'dribble', t0: 10.8, t1: 12.4, id: 10 },
  { type: 'pass', t0: 12.4, t1: 14.2, toId: 9 },     // the through ball
  { type: 'dribble', t0: 14.2, t1: 16.0, id: 9 },
];

/** Ball at a carrier's feet: 0.35 m ahead along the direction of travel. */
function dribbleBall(q, i) {
  const p = q.pos[i];
  const a = q.pos[Math.max(0, i - 1)], b = q.pos[Math.min(NF - 1, i + 1)];
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const d = Math.hypot(dx, dy);
  const ux = d > 1e-6 ? dx / d : 1, uy = d > 1e-6 ? dy / d : 0;
  return [p[0] + ux * 0.35, p[1] + uy * 0.35, BALL.radius];
}

const ball = new Array(NF).fill(null);

// dribble legs first — they define every pass's endpoints
for (const leg of LEGS) {
  if (leg.type !== 'dribble') continue;
  const q = playerAt('B', leg.id);
  const i0 = Math.round(leg.t0 * FPS), i1 = Math.round(leg.t1 * FPS);
  for (let i = i0; i <= i1 && i < NF; i++) ball[i] = dribbleBall(q, i);
}

// pass legs: straight roll, linear deceleration at BALL.roll (turf stepBall)
for (const leg of LEGS) {
  if (leg.type !== 'pass') continue;
  const i0 = Math.round(leg.t0 * FPS), i1 = Math.round(leg.t1 * FPS);
  const from = ball[i0], to = ball[i1];      // both set by dribble legs
  const T = leg.t1 - leg.t0;
  const dx = to[0] - from[0], dy = to[1] - from[1];
  const d = Math.hypot(dx, dy);
  const ux = dx / d, uy = dy / d;
  const v0 = d / T + (BALL.roll * T) / 2;    // arrives at exactly T
  if (v0 - BALL.roll * T < 0) throw new Error(`pass leg at ${leg.t0}s dies short`);
  for (let i = i0 + 1; i < i1; i++) {
    const tau = i * DT - leg.t0;
    const s = v0 * tau - (BALL.roll * tau * tau) / 2;
    ball[i] = [from[0] + ux * s, from[1] + uy * s, BALL.radius];
  }
}

// the shot — kernel stepBall, elevation solved by bisection to the corner
{
  const from = ball[KICK_FRAME];             // set by the last dribble leg
  const dx = CORNER[0] - from[0], dy = CORNER[1] - from[1];
  const dxy = Math.hypot(dx, dy);
  const ux = dx / dxy, uy = dy / dxy;

  const zAtGoal = (el) => {
    const p = [from[0], from[1], from[2]];
    const v = [KICK_SPEED * Math.cos(el) * ux, KICK_SPEED * Math.cos(el) * uy,
               KICK_SPEED * Math.sin(el)];
    let prev = p.slice();
    for (let t = 0; t < 1.5; t += 0.002) {
      stepBall(p, v, 0, 0.002);
      if (prev[0] < GOAL.x && p[0] >= GOAL.x) {
        const f = (GOAL.x - prev[0]) / (p[0] - prev[0] || 1e-9);
        return prev[2] + f * (p[2] - prev[2]);
      }
      prev = p.slice();
    }
    return -1;                               // never reached the line
  };

  let lo = 0.02, hi = 0.55;
  for (let k = 0; k < 48; k++) {
    const mid = (lo + hi) / 2;
    if (zAtGoal(mid) < CORNER[2]) lo = mid; else hi = mid;
  }
  const el = (lo + hi) / 2;

  // integrate at fine dt, sample at frame times, catch the ball in the net
  const p = [from[0], from[1], from[2]];
  const v = [KICK_SPEED * Math.cos(el) * ux, KICK_SPEED * Math.cos(el) * uy,
             KICK_SPEED * Math.sin(el)];
  let netted = null;                         // [tNet, y, z]
  let t = KICK_FRAME * DT;
  let next = KICK_FRAME + 1;
  const NET_X = GOAL.x + 0.85;
  while (next < NF) {
    stepBall(p, v, 0, 0.002);
    t += 0.002;
    if (!netted && p[0] >= NET_X) netted = [t, p[1], p[2]];
    if (t >= next * DT - 1e-9) {
      ball[next] = netted
        ? [NET_X, netted[1],
           Math.max(BALL.radius, netted[2] * Math.exp(-6 * (next * DT - netted[0])))]
        : [p[0], p[1], Math.max(BALL.radius, p[2])];
      next++;
    }
  }
}

// the deliberate gap: a short occlusion, left as the honest null it would be
for (let i = BALL_GAP[0]; i <= BALL_GAP[1]; i++) ball[i] = null;

// -------------------------------------------------------------- velocities

const r3 = (x) => Math.round(x * 1000) / 1000;
const r4 = (x) => Math.round(x * 10000) / 10000;

/** Central finite differences over the sampled track (one-sided at the ends). */
function velocities(pos) {
  const v = [];
  for (let i = 0; i < NF; i++) {
    const a = pos[Math.max(0, i - 1)], b = pos[Math.min(NF - 1, i + 1)];
    const span = (Math.min(NF - 1, i + 1) - Math.max(0, i - 1)) * DT;
    v.push([(b[0] - a[0]) / span, (b[1] - a[1]) / span]);
  }
  return v;
}
for (const q of squads) q.vel = velocities(q.pos);

// ------------------------------------------------------------------ frames

const frames = [];
for (let i = 0; i < NF; i++) {
  frames.push({
    t: r4(i * DT),
    ball: ball[i] ? ball[i].map(r3) : null,
    players: squads.map((q) => ({
      id: q.id, team: q.team, gk: q.gk,
      p: q.pos[i].map(r3), v: q.vel[i].map(r3),
      pose: null,
    })),
  });
}

// ------------------------------------------------------------------ output

// Video-clock window: second-half kickoff at 3072.0 s of 2_720p.mkv; the
// event clock reads 2 - 85:12 → 3072 + (85:12 − 45:00) = 5484.0 s, which is
// t = 16.0 s into this window. t0/t1 are chosen so that arithmetic holds.
const moment = {
  id: 'demo-h2-8512',
  source: { half: 2, kickoffS: 3072.0, t0: 5468.0, t1: 5486.0, fps: FPS, video: '2_720p.mkv' },
  event: { label: 'Goal', team: 'away', gameTime: '2 - 85:12' },
  pitch: { length: 105, width: 68 },
  attack: { team: 'B', goal: GOAL },
  teams: {
    A: { name: 'Barcelona', kit: '#A50044' },
    B: { name: 'Real Madrid', kit: '#EFE4CB' },
  },
  frames,
  poses: [],
  kick: { frame: KICK_FRAME, kicker: 9, speedEst: KICK_SPEED },
  provenance: {
    positions: 'modelled',
    velocities: 'derived',
    ball: 'modelled',
    poses: 'none',
    notes: [
      'FIXTURE — synthetic stand-in written by tools/make_demo_moment.mjs (seeded, deterministic)',
      'player tracks are invented plausible geometry, not measurements of the broadcast',
      'ground passes follow the kernel turf law (linear deceleration at BALL.roll); the shot is integrated with kernel stepBall, elevation solved to the far top corner',
      'velocities are central finite differences of the positions, as the pipeline will produce them',
      `frames ${BALL_GAP[0]}–${BALL_GAP[1]} carry a deliberate ball gap: the viewer must show it, not paper over it`,
      'the real pipeline replaces this file with identical schema; provenance then reads measured/derived',
    ],
  },
};

const match = {
  fixture: true,
  generated: 'tools/make_demo_moment.mjs',
  match: {
    name: 'Barcelona 1–2 Real Madrid',
    competition: 'La Liga · El Clásico',
    date: '2016-04-02',
    venue: 'Camp Nou',
  },
  teams: moment.teams,
  moments: [{
    id: moment.id,
    file: `moments/${moment.id}.json`,
    event: moment.event,
    kicker: moment.kick.kicker,
    kickerTeam: moment.attack.team,
    frames: NF,
    durationS: DUR,
    provenance: {
      positions: moment.provenance.positions,
      velocities: moment.provenance.velocities,
      ball: moment.provenance.ball,
      poses: moment.provenance.poses,
    },
  }],
};

mkdirSync(join(STORE, 'moments'), { recursive: true });
writeFileSync(join(STORE, 'match.json'), JSON.stringify(match, null, 1) + '\n');
writeFileSync(join(STORE, 'moments', `${moment.id}.json`), JSON.stringify(moment) + '\n');

const kb = (JSON.stringify(moment).length / 1024).toFixed(0);
console.log(`store/match.json + store/moments/${moment.id}.json written`
  + ` (${NF} frames, ${squads.length} players, ${kb} KB, fixture)`);
