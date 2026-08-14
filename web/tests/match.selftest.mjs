// tests/match.selftest.mjs — the match viewer's logic and the store's
// contract, held to account in node before a browser ever loads them.
//
// Three layers: (1) the fixture in store/ validates against the moment
// contract of docs/ARCHITECTURE.md and is internally consistent (velocities
// really are finite differences, the shot really crosses the goal mouth);
// (2) the pure replay logic — carrier pick, frozen-state ctx, interpolation,
// taken-kick geometry — behaves; (3) the frozen kick frame actually feeds
// geodesic/kickField end to end. Plus a syntax pass over every file this
// part of the repo owns.
//
// Run: node web/tests/match.selftest.mjs
// (regenerates the fixture via tools/make_demo_moment.mjs if store/ is empty)

import { readFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { validateMoment, validateMatchIndex } from '../src/match/schema.js';
import {
  pickCarrier, resolveKicker, fieldCtxFor, facingOf, interpState,
  actualKickDir, azElDeg, arcDeg, gapFrames, KICK_WINDOW_S,
} from '../src/match/replay.js';
import { icosphere } from '../src/geodesic/icosphere.js';
import { kickField } from '../src/geodesic/kickfield.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');

let n = 0, failed = 0;
const ok = (cond, msg) => {
  n++;
  if (!cond) { failed++; console.error('  FAIL:', msg); }
};
const near = (a, b, tol, msg) => ok(Math.abs(a - b) <= tol,
  `${msg} (got ${a}, want ${b} ±${tol})`);

// ------------------------------------------------------------ the fixture
const matchPath = join(ROOT, 'store', 'match.json');
const momentPath = join(ROOT, 'store', 'moments', 'demo-h2-8512.json');
if (!existsSync(matchPath) || !existsSync(momentPath)) {
  console.log('  store/ empty — running tools/make_demo_moment.mjs');
  execFileSync(process.execPath, [join(ROOT, 'tools', 'make_demo_moment.mjs')],
    { stdio: 'inherit' });
}
const index = JSON.parse(readFileSync(matchPath, 'utf8'));
const m = JSON.parse(readFileSync(momentPath, 'utf8'));

// ------------------------------------------------------- index contract
{
  const errs = validateMatchIndex(index);
  ok(errs.length === 0, `match.json validates (${errs.join('; ')})`);
  ok(index.fixture === true, 'match.json says fixture — it must, until the pipeline lands');
  ok(index.moments.length >= 1 && index.moments[0].id === 'demo-h2-8512',
    'the demo moment is indexed');
  ok(index.moments[0].file === 'moments/demo-h2-8512.json', 'index points at the file');
}

// ------------------------------------------------------ moment contract
{
  const errs = validateMoment(m);
  ok(errs.length === 0, `moment validates:\n    ${errs.join('\n    ')}`);
  ok(m.id === 'demo-h2-8512', 'id matches the filename');
  ok(m.frames.length === 226, `18 s at 12.5 fps is 226 frames, got ${m.frames.length}`);
  near(m.source.fps, 12.5, 1e-9, 'fps is 12.5');
  near(m.source.t1 - m.source.t0, 18, 1e-9, 'window is 18 s');
  near(m.frames[0].t, 0, 1e-9, 'first frame at t = 0');
  near(m.frames[225].t, 18, 1e-3, 'last frame at t = 18');
  ok(m.poses.length === 0, 'fixture ships no poses');
  ok(m.kick.frame === 200 && m.kick.kicker === 9, 'kick at frame 200 by 9');
  ok(m.attack.team === 'B' && m.attack.goal.x === 105, 'team B attacks the 105 end');
  ok(m.provenance.ball === 'modelled', 'ball is modelled and says so');
  ok((m.provenance.notes || []).some((s) => s.includes('FIXTURE')),
    'provenance notes declare the fixture');
}

// ----------------------------------------------------- squad consistency
{
  let squads = true, gks = true, finite = true;
  for (const f of m.frames) {
    const a = f.players.filter((q) => q.team === 'A');
    const b = f.players.filter((q) => q.team === 'B');
    if (a.length !== 11 || b.length !== 11) squads = false;
    if (a.filter((q) => q.gk).length !== 1 || b.filter((q) => q.gk).length !== 1) gks = false;
    for (const q of f.players) {
      if (![...q.p, ...q.v].every(Number.isFinite)) finite = false;
    }
    if (f.ball && !f.ball.every(Number.isFinite)) finite = false;
  }
  ok(squads, '11 v 11 in every frame (10+10 outfield + 2 GKs)');
  ok(gks, 'exactly one GK per team in every frame');
  ok(finite, 'every number in every frame is finite');
  const dup = m.frames[0].players.filter((q) => q.id === 9);
  ok(dup.length === 2, 'both squads field a 9 — the duplicate-shirt case is real');
}

// -------------------------------------- velocities are finite differences
{
  const dt = 1 / m.source.fps;
  let worst = 0;
  for (const i of [30, 60, 120, 180, 210]) {
    const fa = m.frames[i - 1], fb = m.frames[i + 1], f = m.frames[i];
    for (let j = 0; j < f.players.length; j++) {
      const vx = (fb.players[j].p[0] - fa.players[j].p[0]) / (2 * dt);
      const vy = (fb.players[j].p[1] - fa.players[j].p[1]) / (2 * dt);
      worst = Math.max(worst,
        Math.abs(vx - f.players[j].v[0]), Math.abs(vy - f.players[j].v[1]));
    }
  }
  ok(worst < 0.03, `v is the central difference of p (worst residual ${worst.toFixed(4)} m/s)`);
}

// --------------------------------------------------- the kick, physically
{
  const f200 = m.frames[200];
  const ki = resolveKicker(f200, m.kick.kicker, m.attack.team);
  ok(ki >= 0 && f200.players[ki].team === 'B',
    'kick.kicker resolves to the TEAM B nine, not Barcelona\'s');
  const k = f200.players[ki];
  const d = Math.hypot(f200.ball[0] - k.p[0], f200.ball[1] - k.p[1]);
  ok(d < 0.9, `ball at the kicker's feet at the kick (${d.toFixed(2)} m)`);

  // the shot crosses the goal line inside the mouth, up in the corner
  let cross = null;
  for (let i = 200; i < 225 && !cross; i++) {
    const a = m.frames[i].ball, b = m.frames[i + 1].ball;
    if (!a || !b || a[0] >= 105 || b[0] < 105) continue;
    const u = (105 - a[0]) / (b[0] - a[0]);
    cross = [105, a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), i];
  }
  ok(cross !== null, 'the shot crosses x = 105');
  if (cross) {
    ok(Math.abs(cross[1] - 34) < 3.66 - 0.11, `crossing inside the posts (y ${cross[1].toFixed(2)})`);
    ok(cross[2] > 0 && cross[2] < 2.44 - 0.11, `crossing under the bar (z ${cross[2].toFixed(2)})`);
    ok(cross[2] > 1.6 && cross[1] > 34, 'and it is the far TOP corner');
    ok(cross[3] >= 200 && cross[3] <= 212, `crossing shortly after the kick (frame ${cross[3]})`);
  }
}

// ------------------------------------------------------------ gap frames
{
  const gaps = gapFrames(m);
  ok(gaps.size === 5, `exactly the deliberate gap is withheld (${gaps.size} frames)`);
  ok([118, 119, 120, 121, 122].every((i) => gaps.has(i)), 'gap frames are 118–122');
  ok(m.frames[118].ball === null && m.frames[122].ball === null, 'gap frames carry null ball');
}

// ---------------------------------------------------------- carrier pick
{
  const win = Math.floor(KICK_WINDOW_S * m.source.fps);   // 12: strictly inside ±1 s
  for (const fi of [200 - win, 200, 200 + win]) {
    const c = pickCarrier(m, fi);
    ok(c && c.player.id === 9 && c.player.team === 'B',
      `within ±1 s of the kick the sphere belongs to b 9 (frame ${fi})`);
  }
  const c100 = pickCarrier(m, 100);
  ok(c100 !== null, 'far from the kick a carrier is still found');
  if (c100) {
    const f = m.frames[100];
    let bi = -1, bd = Infinity;
    f.players.forEach((q, i) => {
      const d = Math.hypot(q.p[0] - f.ball[0], q.p[1] - f.ball[1]);
      if (d < bd) { bd = d; bi = i; }
    });
    ok(c100.index === bi, 'and it is the player nearest the ball');
  }
  ok(pickCarrier(m, 120) === null,
    'a null-ball frame outside the kick window has no carrier — no guess');
}

// ------------------------------------------------------- frozen-state ctx
{
  const c = pickCarrier(m, 200);
  const ctx = fieldCtxFor(m, 200, c);
  ok(ctx.players.length === 21, 'ctx holds the other 21 players');
  ok(ctx.players.filter((q) => q.gk).length === 2, 'both GKs are in the race');
  ok(ctx.players.every((q) => [...q.p, ...q.v, q.vmax, q.accel, q.reach, q.up]
    .every(Number.isFinite)), 'every runner number is finite');
  near(ctx.speed, 27.5, 1e-9, 'strike speed comes from kick.speedEst');
  ok(ctx.goal.x === 105 && ctx.kickerTeam === 'B', 'b 9 attacks the recorded goal');
  const b200 = m.frames[200].ball;
  near(ctx.from[0], b200[0], 1e-9, 'launch point is the ball, x');
  near(ctx.from[1], b200[1], 1e-9, 'launch point is the ball, y');
  const face = facingOf(c, ctx);
  near(Math.hypot(...face), 1, 1e-9, 'facing is a unit vector');
  ok(face[0] > 0, 'the nine faces up the pitch');

  // a defending-team carrier gets the mirrored goal, not an own-goal field
  const cDef = pickCarrier(m, 40);   // deep in B's circulation — nearest is B
  if (cDef && cDef.player.team === 'B') {
    // force the defending view: any A player as carrier
    const fA = m.frames[40].players.findIndex((q) => q.team === 'A');
    const ctxA = fieldCtxFor(m, 40, { index: fA, player: m.frames[40].players[fA] });
    ok(ctxA.goal.x === 0, "an A carrier attacks the mirrored goal, x = 0");
  }
}

// ---------------------------------------------------- the taken direction
{
  const dir = actualKickDir(m);
  ok(dir !== null, 'the taken kick has a readable direction');
  if (dir) {
    near(Math.hypot(...dir), 1, 1e-9, 'taken direction is unit');
    ok(dir[0] > 0.8, 'it points up the pitch');
    const { az, el } = azElDeg(dir);
    ok(az > 5 && az < 40, `azimuth leans to the far post (${az.toFixed(1)}°)`);
    ok(el > 3 && el < 30, `elevation climbs for the top corner (${el.toFixed(1)}°)`);
  }
  const a0 = azElDeg([1, 0, 0]);
  near(a0.az, 0, 1e-9, 'az of +x is 0');
  near(a0.el, 0, 1e-9, 'el of level is 0');
  near(azElDeg([0, 1, 0]).az, 90, 1e-9, 'az of +y is 90');
  near(arcDeg([1, 0, 0], [1, 0, 0]), 0, 1e-9, 'arc to itself is 0');
  near(arcDeg([1, 0, 0], [0, 0, 1]), 90, 1e-9, 'arc to orthogonal is 90');
}

// ---------------------------------------------------------- interpolation
{
  const st = interpState(m.frames, 100.5);
  const a = m.frames[100], b = m.frames[101];
  const q = st.players[0], qa = a.players[0], qb = b.players[0];
  near(q.p[0], (qa.p[0] + qb.p[0]) / 2, 1e-9, 'players lerp positions');
  near(st.t, (a.t + b.t) / 2, 1e-9, 'time lerps');
  near(st.ball[0], (a.ball[0] + b.ball[0]) / 2, 1e-9, 'ball lerps when both sides exist');
  ok(interpState(m.frames, 117.6).ball === null,
    'a gap does not interpolate away — ball stays null at the edge');
  ok(interpState(m.frames, 120.3).ball === null, 'and inside the gap');
}

// --------------------------------- the frozen kick frame feeds kickField
{
  const S2 = icosphere(2);          // coarse grid keeps the selftest quick
  const c = pickCarrier(m, 200);
  const ctx = fieldCtxFor(m, 200, c);
  const field = kickField(S2, ctx);
  ok(field.best !== null, 'the frozen state yields a best direction');
  ok(field.best.value > 0.2 && field.best.value <= 1,
    `and it is worth something (${field.best?.value.toFixed(2)})`);
  let shots = 0, shotFwd = false;
  for (let i = 0; i < S2.nV; i++) {
    if (field.outcome[i] === 2 && field.score[i] > 0.15) {
      shots++;
      if (S2.verts[i][0] > 0.5) shotFwd = true;
    }
  }
  ok(shots > 0, 'the sphere sees the shot the striker saw');
  ok(shotFwd, 'and the shot lobe points at the goal');
  const dir = actualKickDir(m);
  const sep = arcDeg(dir, field.best.dir);
  ok(Number.isFinite(sep) && sep >= 0 && sep <= 180,
    `taken-vs-wanted separation is a real angle (${sep.toFixed(1)}°)`);
}

// -------------------------------------------------------------- syntax
{
  const files = [
    'web/src/match/moments.js',
    'web/src/match/replay.js',
    'web/src/match/schema.js',
    'tools/make_demo_moment.mjs',
    'web/tests/match.selftest.mjs',
  ];
  for (const f of files) {
    let pass = true;
    try {
      execFileSync(process.execPath, ['--check', join(ROOT, f)], { stdio: 'pipe' });
    } catch (e) {
      pass = false;
      console.error(String(e.stderr || e));
    }
    ok(pass, `node --check ${f}`);
  }
}

console.log(failed
  ? `match selftest: ${failed} of ${n} checks FAILED`
  : `match selftest: ${n} checks green`);
process.exit(failed ? 1 : 0);
