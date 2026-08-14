// tests/lab.selftest.mjs — the sandbox's pure half, held to account.
// Run: node web/tests/lab.selftest.mjs
//
// Covers lab/squads.js (slider ↔ sim mapping, squad construction, carrier
// pick, the frozen kick-field snapshot, the lead point, the receipt) and one
// headless integration pass: the sandbox squads fielded by the real kernel
// engine, and the real geodesic kick field computed from a live state through
// buildKickSnapshot. No DOM, no three.js, no Rapier.

import {
  ATTRS, attrGet, attrSet, accuracyToSigma, sigmaToAccuracy,
  SIGMA_MIN, SIGMA_MAX, makeSquads, SEVEN, pickCarrier, buildKickSnapshot,
  facingOf, passLeadPoint, receiptFor, noticeFor, labelOf, KICK, fmtClock,
  clamp, wrapPi, deg,
} from '../src/lab/squads.js';
import { Match } from '../src/kernel/engine.js';
import { LAWS } from '../src/kernel/rules.js';
import { icosphere } from '../src/geodesic/icosphere.js';
import { kickField } from '../src/geodesic/kickfield.js';

let n = 0, failed = 0;
const ok = (cond, msg) => {
  n++;
  if (!cond) { failed++; console.error('  FAIL:', msg); }
};
const near = (a, b, tol, msg) => ok(Math.abs(a - b) <= tol,
  `${msg} (got ${a}, want ${b} ±${tol})`);

// ------------------------------------------------------------ attr mapping
{
  near(accuracyToSigma(1), SIGMA_MIN, 1e-12, 'accuracy 1 → tightest sigma');
  near(accuracyToSigma(0), SIGMA_MAX, 1e-12, 'accuracy 0 → loosest sigma');
  for (const acc of [0, 0.17, 0.5, 0.83, 1]) {
    near(sigmaToAccuracy(accuracyToSigma(acc)), acc, 1e-12,
      `accuracy ↔ sigma round-trips at ${acc}`);
  }
  ok(accuracyToSigma(4) === SIGMA_MIN, 'accuracy over-range clamps');
  ok(accuracyToSigma(-2) === SIGMA_MAX, 'accuracy under-range clamps');

  const sim = { aim_sigma: 0.075, v_max: 7, a_max: 4, d_max: 5 };
  for (const spec of ATTRS) {
    const mid = (spec.min + spec.max) / 2;
    const got = attrSet(sim, spec.key, mid);
    near(got, mid, 1e-9, `attrSet returns what stuck for ${spec.key}`);
    near(attrGet(sim, spec.key), mid, 1e-9, `attrGet round-trips ${spec.key}`);
    ok(attrSet(sim, spec.key, spec.max + 99) === spec.max,
      `${spec.key} clamps at max`);
    ok(attrSet(sim, spec.key, spec.min - 99) === spec.min,
      `${spec.key} clamps at min`);
  }
  attrSet(sim, 'accuracy', 0.7);
  near(sim.aim_sigma, accuracyToSigma(0.7), 1e-12,
    'accuracy writes through to aim_sigma');
  ok(attrSet(sim, 'accuracy', 'not a number') === null, 'NaN input is refused');
  ok(attrSet(sim, 'no_such_attr', 1) === null, 'unknown key is refused');
}

// ------------------------------------------------------------------ squads
{
  const squads = makeSquads();
  ok(squads.a.length === 7 && squads.b.length === 7, '7 a side');
  const ids = [...squads.a, ...squads.b].map((p) => p.id);
  ok(new Set(ids).size === 14, 'ids are unique across both sides');
  ok(SEVEN.filter((p) => p === 'GK').length === 1, 'exactly one keeper slot');
  for (const p of [...squads.a, ...squads.b]) {
    for (const k of ['v_max', 'a_max', 'd_max', 'endurance', 'pass_acc',
                     'pass_range', 'control', 'vision', 'agility',
                     'press_resist', 'aim_sigma', 'loft_share', 'curve',
                     'receive']) {
      ok(Number.isFinite(p.sim[k]), `${p.id}.sim.${k} is a finite number`);
    }
    ok(p.sim.aim_sigma >= SIGMA_MIN && p.sim.aim_sigma <= SIGMA_MAX,
      `${p.id} aim_sigma inside the slider range`);
    ok(p.sim.v_max >= 4 && p.sim.v_max <= 9.5, `${p.id} v_max inside range`);
  }
  // an edit to a profile survives — this is what makes restart keep the tune
  const squads2 = makeSquads();
  attrSet(squads2.a[3].sim, 'v_max', 9.0);
  attrSet(squads2.a[3].sim, 'accuracy', 0.95);
  const m = new Match({ squads: squads2, seed: 3, rules: { periodLength: 60 } });
  const a4 = m.state.players.find((q) => q.id === 'A4');
  ok(a4 && Math.abs(a4.sim.v_max - 9.0) < 1e-9, 'profile edit reaches the agent');
  ok(a4 && Math.abs(a4.sim.aim_sigma - accuracyToSigma(0.95)) < 1e-9,
    'accuracy edit reaches the agent as aim_sigma');
}

// ------------------------------------------------------------ carrier pick
{
  const mk = (id, side, x, y, extra = {}) => ({
    id, side, label: id, position: 'MF', p: [x, y], v: [0, 0],
    sim: { v_max: 7, a_max: 4 }, ...extra,
  });
  const state = {
    pitch: [105, 68],
    attackDir: { a: 1, b: -1 },
    ball: { p: [50, 34, 0.11], v: [0, 0, 0], ownerId: null },
    players: [mk('P1', 'a', 40, 34), mk('P2', 'a', 49, 34), mk('P3', 'b', 60, 34)],
  };
  const nearest = pickCarrier(state);
  ok(nearest && nearest.agent.id === 'P2' && nearest.held === false,
    'no owner → nearest to the ball, flagged not held');
  state.ball.ownerId = 'P3';
  const held = pickCarrier(state);
  ok(held && held.agent.id === 'P3' && held.held === true,
    'owner wins the pick and is flagged held');
  state.players[2]._onPitch = false;      // sent off: the owner is gone
  const fallback = pickCarrier(state);
  ok(fallback && fallback.agent.id === 'P2',
    'an off-pitch owner falls back to nearest');
  ok(pickCarrier({ players: [], ball: { p: [0, 0, 0] } }) === null,
    'no players → null, and the sphere draws nothing');
}

// -------------------------------------------------------------- snapshot
{
  const mk = (id, side, pos, x, y, vx = 0, vy = 0) => ({
    id, side, label: id, position: pos, p: [x, y], v: [vx, vy],
    sim: { v_max: 7.5, a_max: 4.5 },
  });
  const state = {
    pitch: [105, 68],
    attackDir: { a: 1, b: -1 },
    ball: { p: [52, 30, 0.11], v: [0, 0, 0], ownerId: 'A1' },
    players: [
      mk('A1', 'a', 'MF', 52, 30, 1, 0),
      mk('A2', 'a', 'FW', 70, 30, 2, 1),
      mk('B1', 'b', 'GK', 101, 34),
      mk('B2', 'b', 'DF', 80, 30, -1, 0),
    ],
  };
  const carrier = pickCarrier(state).agent;
  const snap = buildKickSnapshot(state, carrier, 27);
  ok(snap.players.length === 3, 'carrier is excluded from the runners');
  ok(!snap.players.some((q) => q.id === 'A1'), 'and it is the carrier');
  const b1 = snap.players.find((q) => q.id === 'B1');
  const a2 = snap.players.find((q) => q.id === 'A2');
  ok(b1.team === 'B' && a2.team === 'A', 'sides map to team letters');
  ok(b1.gk === true && b1.up === 2.6, 'keeper gets the keeper envelope');
  ok(a2.gk === false && a2.up === 2.3, 'outfielders get the outfield one');
  ok(a2.reach === 0.9, 'reach is the architecture 0.9');
  near(a2.vmax, 7.5, 1e-9, 'vmax comes from sim.v_max');
  near(a2.accel, 4.5, 1e-9, 'accel comes from sim.a_max');
  ok(snap.kickerTeam === 'A', 'kicker team letter');
  near(snap.speed, 27, 1e-9, 'kick speed passes through');
  ok(snap.mode === 'auto', 'mode auto');
  near(snap.from[0], 52, 1e-9, 'field is launched from the ball');
  ok(snap.goal.x === 105 && snap.goal.y === 34, 'side a attacks x = L');
  near(snap.goal.halfWidth, LAWS.goalWidth / 2, 1e-12, 'goal half-width is the Law');
  near(snap.goal.height, LAWS.goalHeight, 1e-12, 'goal height is the Law');
  // clamping
  ok(buildKickSnapshot(state, carrier, 1).speed === KICK.min, 'speed clamps low');
  ok(buildKickSnapshot(state, carrier, 99).speed === KICK.max, 'speed clamps high');
  // the other side attacks the other goal
  state.ball.ownerId = 'B2';
  const snapB = buildKickSnapshot(state, pickCarrier(state).agent, 20);
  ok(snapB.goal.x === 0, 'side b attacks x = 0');
  ok(snapB.kickerTeam === 'B', 'kicker team flips');
}

// ------------------------------------------------------- facing + lead
{
  const still = { v: [0.1, 0] };
  const f1 = facingOf(still, 1);
  ok(f1[0] === 1 && f1[1] === 0 && f1[2] === 0, 'still carrier faces attack +x');
  const f2 = facingOf(still, -1);
  ok(f2[0] === -1, 'still carrier faces attack −x');
  const run = { v: [3, 4] };
  const f3 = facingOf(run, 1);
  near(f3[0], 0.6, 1e-9, 'moving carrier faces velocity (x)');
  near(f3[1], 0.8, 1e-9, 'moving carrier faces velocity (y)');
  near(Math.hypot(...f3), 1, 1e-9, 'facing is unit length');

  // the engine's own lead: eta = clamp(d/14, 0.15, 1.6), aim = p + v·eta·0.75
  const lead = passLeadPoint([50, 34], { p: [60, 34], v: [2, 0] });
  near(lead[0], 60 + 2 * (10 / 14) * 0.75, 1e-9, 'lead point x matches the engine');
  near(lead[1], 34, 1e-9, 'lead point y matches the engine');
  const short = passLeadPoint([50, 34], { p: [51, 34], v: [4, 0] });
  near(short[0], 51 + 4 * 0.15 * 0.75, 1e-9, 'eta clamps at 0.15 close in');
}

// ---------------------------------------------------------------- receipt
{
  const sim = { v_max: 7, a_max: 4 };
  const state = {
    t: 10, pitch: [105, 68], attackDir: { a: 1, b: -1 },
    ball: { p: [50, 34, 0.11], v: [10, 0, 0], ownerId: null },
    players: [
      { id: 'A1', side: 'a', label: 'A1', position: 'MF', p: [50, 34], v: [0, 0], sim },
      { id: 'A2', side: 'a', label: 'A2', position: 'FW', p: [60, 34], v: [0, 0], sim },
    ],
  };
  ok(labelOf(state, 'A2') === 'A2', 'labelOf finds the player');
  ok(labelOf(state, null) === null, 'labelOf of nothing is null');

  // a pass struck exactly along the lead line draws 0.0° wide
  const evPass = { t: 10, type: 'pass', side: 'a', playerId: 'A1',
                   targetId: 'A2', at: [50, 34],
                   detail: { sigma: 0.08, p: 0.62 } };
  const r1 = receiptFor(evPass, state);
  ok(typeof r1 === 'string', 'pass receipt is a line');
  ok(r1.includes('a1'), 'kicker named, lowercase');
  ok(r1.includes('→ a2'), 'receiver named');
  ok(r1.includes('drew 0.0° wide'), `dead-straight pass draws 0.0° (${r1})`);
  ok(r1.includes('σ 4.6°'), `sigma quoted in degrees (${r1})`);
  ok(r1.includes('p(keep) 0.62'), 'the probability the engine spent is quoted');

  // a pass dragged ten degrees reads as ten degrees
  const state10 = { ...state,
    ball: { p: [50, 34, 0.11],
            v: [10 * Math.cos(10 / deg(1)), 10 * Math.sin(10 / deg(1)), 0],
            ownerId: null } };
  const r2 = receiptFor(evPass, state10);
  ok(r2.includes('drew 10.0° wide'), `10° draw reads as 10.0° (${r2})`);

  // a restart kind still receipts, with the kind spelled out
  const evCorner = { ...evPass, type: 'corner' };
  ok(receiptFor(evCorner, state).includes('corner →'), 'restart kinds receipt too');

  // a shot with no fresh plan is judged against the goal centre, honestly
  const evShot = { t: 10, type: 'shot', side: 'a', playerId: 'A1',
                   at: [90, 34], detail: { xg: 0.21, sigma: 0.2 } };
  const stShot = { ...state,
    ball: { p: [90, 34, 0.11], v: [20, 2, 3], ownerId: null } };
  const r3 = receiptFor(evShot, stShot);
  ok(r3.includes('off centre'), 'plan-less shot says it judged the centre');
  near(Number(r3.match(/drew ([\d.]+)°/)[1]), deg(Math.atan2(2, 20)), 0.06,
    `shot draw angle is the ball's real azimuth error (${r3})`);
  ok(r3.includes('p(goal) 0.21'), 'xg quoted as p(goal)');

  // a shot with the engine's own plan on the state quotes intended vs ideal
  const stAim = { ...stShot,
    aim: { playerId: 'A1', t: 9.9, sigma: { az: 0.1 },
           field: { centre: 0, best: { az: 0.10 } }, aim: { az: 0.03 } } };
  const r4 = receiptFor(evShot, stAim);
  ok(r4.includes('aimed 4.0° right of ideal'),
    `aim offset vs ideal, side by attack direction (${r4})`);
  ok(/drew [\d.]+° wide/.test(r4), 'and the sampled draw is quoted');
  // same offset for the side attacking −x reads as left
  const stAimB = { ...stAim, attackDir: { a: -1, b: 1 } };
  ok(receiptFor(evShot, stAimB).includes('left of ideal'),
    'the left/right convention flips with the attack direction');

  // non-kick events are not receipts…
  ok(receiptFor({ type: 'tackle', playerId: 'A1' }, state) === null,
    'a tackle is not a kick receipt');
  // …but the notable ones carry a law line
  ok(noticeFor({ type: 'goal', playerId: 'A1', detail: { score: '1-0' } }, state)
    .includes('law 10'), 'goal notice cites law 10');
  ok(noticeFor({ type: 'offside', playerId: 'A2', detail: {} }, state)
    .includes('law 11'), 'offside notice cites law 11');
  ok(noticeFor({ type: 'pass_complete', playerId: 'A1' }, state) === null,
    'routine events stay quiet');
}

// -------------------------------------------------- engine integration
{
  // The sandbox squads must be fielded by the real engine without a single
  // invented default, and the real kick field must compute from a live state
  // through the same snapshot the view uses.
  const squads = makeSquads();
  const m = new Match({ squads, seed: 7, rules: { periodLength: 90 } });
  ok(m.state.players.length === 14, 'engine fields 7v7');
  ok(!squads.a.some((p) => p.sim._technique_defaulted),
    'no technique key was defaulted — the squads state everything');
  const gkA = m.state.players.filter((q) => q.side === 'a' && q.position === 'GK');
  ok(gkA.length === 1, 'side a fields exactly one keeper');

  for (let i = 0; i < 60 * 30; i++) m.step(1 / 60);   // 30 s of match
  const evs = m.drainEvents();
  ok(evs.some((e) => e.type === 'kick_off'), 'the match kicked off');
  const s = m.state;
  near(s.t, 30, 0.2, 'clock advanced 30 s');
  ok(Number.isFinite(s.ball.p[0]) && Number.isFinite(s.ball.p[1]),
    'ball position is finite');
  ok(s.ball.p[0] > -4 && s.ball.p[0] < 109 && s.ball.p[1] > -4 && s.ball.p[1] < 72,
    'ball is on or near the pitch');
  near(s.stats.a.possession + s.stats.b.possession, 100, 0.5,
    'possession sums to 100');

  const pick = pickCarrier(s);
  ok(pick != null, 'a live state always yields a carrier');
  const snap = buildKickSnapshot(s, pick.agent, KICK.def);
  ok(snap.players.length === 13, 'live snapshot excludes only the carrier');
  const grid = icosphere(3);
  const field = kickField(grid, snap);
  ok(field.score.length === 642, 'kick field scores every icosphere vertex');
  let finite = true;
  for (let i = 0; i < field.score.length; i++) {
    if (!Number.isFinite(field.score[i])) finite = false;
  }
  ok(finite, 'every vertex score is finite');
  if (field.best) {
    near(Math.hypot(...field.best.dir), 1, 1e-6, 'ideal vector is unit length');
    ok(field.best.value > 0 && field.best.value <= 1, 'ideal value is a probability');
  }

  // receipts built from the live run: step until a pass event lands, then
  // build the line on that same step, as the view does
  const m2 = new Match({ squads: makeSquads(), seed: 11,
                         rules: { periodLength: 120 } });
  let line = null;
  for (let i = 0; i < 60 * 60 && !line; i++) {
    m2.step(1 / 60);
    for (const ev of m2.drainEvents()) {
      const r = receiptFor(ev, m2.state);
      if (r && ev.type === 'pass') { line = r; break; }
    }
  }
  ok(line != null, 'a live pass produced a receipt inside a minute');
  ok(line && /drew [\d.]+° wide · σ [\d.]+°/.test(line),
    `live receipt carries the draw and the sigma (${line})`);
}

// ------------------------------------------------------------------ misc
{
  ok(fmtClock(0) === '00:00' && fmtClock(185) === '03:05', 'clock formats');
  ok(clamp(5, 0, 3) === 3 && clamp(-1, 0, 3) === 0, 'clamp');
  near(wrapPi(3 * Math.PI), Math.PI, 1e-9, 'wrapPi');
  near(deg(Math.PI), 180, 1e-9, 'deg');
  ok(KICK.min === 12 && KICK.max === 34, 'kick slider spans 12..34');
}

console.log(`lab.selftest: ${n - failed}/${n} checks passed`);
if (failed) process.exit(1);
