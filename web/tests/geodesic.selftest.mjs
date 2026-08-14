// tests/geodesic.selftest.mjs — the geometry, held to account before it is
// ever drawn. Run: node web/tests/geodesic.selftest.mjs
import { icosphere, slerp, greatArc, angleBetween, isoContours,
         kappaFromSigma, vmfWeights, vmfIntegrate, dot3 }
  from '../src/geodesic/icosphere.js';
import { kickField, timeToPoint, solveLead, RACE }
  from '../src/geodesic/kickfield.js';
import { solveLaunch } from '../src/kernel/aiming.js';

let n = 0, failed = 0;
const ok = (cond, msg) => {
  n++;
  if (!cond) { failed++; console.error('  FAIL:', msg); }
};
const near = (a, b, tol, msg) => ok(Math.abs(a - b) <= tol,
  `${msg} (got ${a}, want ${b} ±${tol})`);

// ---------------------------------------------------------------- icosphere
{
  const s = icosphere(3);
  ok(s.nV === 642, `subdiv 3 has 642 verts, got ${s.nV}`);
  ok(s.nF === 1280, `subdiv 3 has 1280 faces, got ${s.nF}`);
  const E = (s.nF * 3) / 2;
  ok(s.nV - E + s.nF === 2, 'Euler characteristic is 2');
  let unit = true;
  for (const v of s.verts) {
    if (Math.abs(Math.hypot(v[0], v[1], v[2]) - 1) > 1e-9) unit = false;
  }
  ok(unit, 'all vertices are unit vectors');
  let area = 0;
  for (const a of s.areas) area += a;
  near(area, 4 * Math.PI, 0.12, 'vertex areas sum to ~4π');
}

// -------------------------------------------------------------------- arcs
{
  const a = [1, 0, 0], b = [0, 1, 0];
  const m = slerp(a, b, 0.5);
  near(Math.hypot(m[0], m[1], m[2]), 1, 1e-9, 'slerp stays on the sphere');
  near(m[0], Math.SQRT1_2, 1e-9, 'slerp midpoint is the 45° point');
  const arc = greatArc(a, b, 10);
  ok(arc.length === 11, 'greatArc returns n+1 points');
  near(angleBetween(a, b), Math.PI / 2, 1e-9, 'angleBetween right angle');
}

// ---------------------------------------------------------------- contours
{
  const s = icosphere(3);
  const z = s.verts.map((v) => v[2]);
  const lines = isoContours(s, z, 0.5);
  ok(lines.length === 1, `z=0.5 latitude is one loop, got ${lines.length}`);
  const L = lines[0];
  ok(L.length > 20, 'contour has real resolution');
  const closed = Math.hypot(L[0][0] - L[L.length - 1][0],
                            L[0][1] - L[L.length - 1][1],
                            L[0][2] - L[L.length - 1][2]) < 1e-9;
  ok(closed, 'contour loop closes');
  let perim = 0, maxZerr = 0;
  for (let i = 1; i < L.length; i++) {
    perim += Math.hypot(L[i][0] - L[i - 1][0], L[i][1] - L[i - 1][1],
                        L[i][2] - L[i - 1][2]);
    maxZerr = Math.max(maxZerr, Math.abs(L[i][2] - 0.5));
  }
  near(perim, 2 * Math.PI * Math.sqrt(1 - 0.25), 0.15,
    'latitude circumference');
  ok(maxZerr < 0.03, `contour rides the level set (z err ${maxZerr})`);
}

// --------------------------------------------------------------------- vMF
{
  const s = icosphere(3);
  const mu = [0, 0, 1];
  const w = vmfWeights(s, mu, kappaFromSigma(0.12));
  const ones = new Float32Array(s.nV).fill(1);
  near(vmfIntegrate(s, ones, w), 1, 1e-6, 'vMF integrates to 1');
  // a tight kick distribution sees the field value at its mean
  const f = s.verts.map((v) => v[2]);           // varies over the sphere
  const tight = vmfWeights(s, mu, kappaFromSigma(0.02));
  near(vmfIntegrate(s, f, tight), 1, 0.01, 'κ→∞ recovers f(μ)');
  // a wide one is pulled toward the sphere average (0 for f = z)
  const wide = vmfWeights(s, mu, kappaFromSigma(0.9));
  ok(vmfIntegrate(s, f, wide) < 0.75, 'wide dispersion shrinks the value');
}

// ------------------------------------------------------------- timeToPoint
{
  const still = { p: [0, 0], v: [0, 0], vmax: 7, accel: 4, reach: 0.9 };
  const t10 = timeToPoint(still, 10, 0);
  near(t10, 2.525, 0.05, 'stationary 10 m closes in ~2.5 s');
  ok(timeToPoint(still, 20, 0) > t10, 'farther is later');
  const toward = { ...still, v: [6, 0] };
  const away = { ...still, v: [-6, 0] };
  ok(timeToPoint(toward, 10, 0) < t10, 'running toward helps');
  ok(timeToPoint(away, 10, 0) > t10, 'running away costs');
  ok(timeToPoint(still, 0.5, 0) === RACE.tau * 0 + 0.35,
    'inside control radius costs only the reaction');
}

// --------------------------------------------------------- field: open goal
const GOAL = { x: 52.5, y: 34, halfWidth: 3.66, height: 2.44 };
const S2 = icosphere(2);          // coarse grid keeps the selftest quick
const S3 = icosphere(3);          // fine grid where angular detail matters
{
  const f = kickField(S2, {
    from: [40.5, 34], players: [], kickerTeam: 'A',
    speed: 26, goal: GOAL, mode: 'shot',
  });
  ok(f.best && f.best.outcome === 2, 'open goal: best is a shot');
  ok(f.best.value > 0.85, `open goal is nearly certain (${f.best?.value})`);
  ok(f.best.dir[0] > 0.85, 'the shot points at the goal');
}

// ------------------------------------------------- field: keeper in the way
{
  const keeper = { id: 0, team: 'B', p: [52.0, 34], v: [0, 0],
                   vmax: 6.5, accel: 5, reach: 1.4, up: 2.4, gk: true };
  const f = kickField(S3, {
    from: [40.5, 34], players: [keeper], kickerTeam: 'A',
    speed: 26, goal: GOAL, mode: 'shot',
  });
  ok(f.best && f.best.outcome === 2, 'keeper up: still a shot to take');
  ok(Math.abs(f.best.dir[1]) > 0.10,
    `keeper in the middle pushes the ideal to a corner (y ${f.best?.dir[1]})`);
  // straight at the keeper must be worth less than the ideal
  let straightIdx = -1, bestDot = -2;
  S3.verts.forEach((v, i) => {
    const d = dot3(v, [1, 0, 0]);
    if (d > bestDot) { bestDot = d; straightIdx = i; }
  });
  ok(f.score[straightIdx] < f.best.value - 0.2,
    'straight at the keeper is the worse ball');
}

// ---------------------------------------------------- field: lead the runner
{
  const mate = { id: 7, team: 'A', p: [32, 30], v: [0, 6],
                 vmax: 8, accel: 4.5, reach: 0.9 };
  const f = kickField(S2, {
    from: [20, 30], players: [mate], kickerTeam: 'A',
    speed: 18, mode: 'pass',
  });
  ok(f.best && f.best.outcome === 1, 'a runner can be found');
  ok(f.best.receiver && f.best.receiver.id === 7, 'and it is the runner');
  ok(f.best.dir[1] > 0.04,
    `the ideal ball leads the run (y ${f.best?.dir[1]})`);
}

// ------------------------------------------------- field: backwards is real
{
  const back = { id: 3, team: 'A', p: [10, 30], v: [0, 0],
                 vmax: 7, accel: 4, reach: 0.9 };
  const f = kickField(S2, {
    from: [20, 30], players: [back], kickerTeam: 'A',
    speed: 14, mode: 'pass',
  });
  ok(f.best && f.best.dir[0] < -0.5, 'the sphere sees the man behind');
}

// ------------------------------------------- field: an opponent in the lane
{
  const mate = { id: 7, team: 'A', p: [36, 30], v: [0, 0],
                 vmax: 7.5, accel: 4.5, reach: 0.9 };
  const wall = { id: 20, team: 'B', p: [28, 30], v: [0, 0],
                 vmax: 7.5, accel: 4.5, reach: 0.9 };
  const open = kickField(S2, {
    from: [20, 30], players: [mate], kickerTeam: 'A', speed: 18, mode: 'pass',
  });
  const blocked = kickField(S2, {
    from: [20, 30], players: [mate, wall], kickerTeam: 'A', speed: 18, mode: 'pass',
  });
  // The DIRECT flat ball is what the wall takes away…
  let flatIdx = -1, bestDot = -2;
  S2.verts.forEach((v, i) => {
    const d = dot3(v, [0.995, 0, 0.1]);
    if (d > bestDot) { bestDot = d; flatIdx = i; }
  });
  ok(blocked.score[flatIdx] < open.score[flatIdx] - 0.25,
    `the direct lane dies (${open.score[flatIdx]} → ${blocked.score[flatIdx]})`);
  // …while the sphere still finds a route (over or around), at some cost.
  ok(blocked.best.value > 0.5, 'but the sphere still finds a ball to play');
  ok(blocked.best.value <= open.best.value + 1e-9,
    'a wall never makes the position better');
}

// ------------------------------------------------------------- solveLead
{
  const runner = { p: [40, 20], v: [0, 7], vmax: 8.5, accel: 4.5, reach: 0.9 };
  const lead = solveLead([20, 20], runner, 'driven', solveLaunch);
  ok(lead != null, 'solveLead converges');
  if (lead) {
    near(lead.target[1], 20 + 7 * lead.time, 0.8,
      'the target is where the runner will be');
    ok(lead.target[1] > 22, 'and it is well ahead of where they are');
  }
}

// ---------------------------------------------------------------- perf box
{
  const players = [];
  for (let i = 0; i < 21; i++) {
    players.push({ id: i, team: i < 10 ? 'A' : 'B',
                   p: [15 + (i * 7) % 40, 8 + (i * 11) % 52],
                   v: [((i % 3) - 1) * 3, ((i % 5) - 2) * 2],
                   vmax: 7.5, accel: 4.5, reach: 0.9 });
  }
  const t0 = performance.now();
  kickField(S3, { from: [35, 34], players, kickerTeam: 'A',
                  speed: 24, goal: GOAL, mode: 'auto' });
  const ms = performance.now() - t0;
  ok(ms < 400, `full-squad field at subdiv 3 in ${ms.toFixed(0)} ms (< 400)`);
}

console.log(failed
  ? `geodesic selftest: ${failed} of ${n} checks FAILED`
  : `geodesic selftest: ${n} checks green`);
process.exit(failed ? 1 : 0);
