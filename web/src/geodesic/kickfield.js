// geodesic/kickfield.js — every direction a player can kick, scored.
//
// kernel/aiming.js owns HOW A BALL FLIES (its integrator is the family's
// single source of ballistic truth) and how a rectangular az/el patch facing
// the goal is scored. This module asks the wider question the Decision Lab is
// built around: over the ENTIRE sphere of launch directions — forwards,
// square, backwards — who gets to the ball first, and what is it worth?
//
// The model is a race. A kicked ball is a path through time; every player on
// the pitch is a runner with a reaction delay, a current velocity, an
// acceleration limit and a top speed. For each direction on the icosphere the
// ball's path is traced with the kernel integrator and each player's
// time-to-point is compared against the ball's own clock. The first runner
// whose margin turns positive claims the ball. A pass's sweet spot is the
// lobe of directions where the intended receiver wins that race with the
// widest margin — which is exactly "aim where the man will be, not where he
// is": a runner's future positions win races that his present position
// loses, so the velocity lead is not bolted on, it falls out of the race.
//
// Units and frame follow the kernel: metres, seconds, radians; pitch x 0..L,
// y 0..W, z up.

import { BALL, traceFlight, beatsBlocker } from '../kernel/aiming.js';

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const sig = (x, tau) => 1 / (1 + Math.exp(-x / tau));

// The same reaction delay the kernel charges (aiming.js REACTION_S), restated
// here because this module replaces the linear reachable-distance model with
// an acceleration-aware one and must not double-charge it.
export const REACTION_S = 0.35;

export const RACE = {
  tau: 0.22,          // s — softness of a race margin turned into probability
  catchHeight: 1.8,   // m — above this a passing ball cannot be taken
  dt: 0.03,           // s — path sampling step
  maxT: 3.4,          // s — how far into the future a kick is followed
  minSpeed: 0.6,      // m/s — below this the ball has arrived wherever it is
};

/**
 * How long player q needs to reach point [x, y].
 *
 * Reaction first (drifting on current velocity — nobody stops to think),
 * then a straight run: initial speed is the component of the current
 * velocity toward the target (a runner heading the wrong way starts from
 * worse than zero, floored at 0 — turning is folded into the reaction),
 * accelerating at `accel` to `vmax`. Control radius `reach` is subtracted
 * from the distance: arriving within a leg's length is arriving.
 *
 * @param {{p:number[], v?:number[], vmax?:number, accel?:number, reach?:number}} q
 */
export function timeToPoint(q, x, y) {
  const vx = q.v ? q.v[0] : 0;
  const vy = q.v ? q.v[1] : 0;
  const px = q.p[0] + vx * REACTION_S;
  const py = q.p[1] + vy * REACTION_S;
  let dx = x - px;
  let dy = y - py;
  let d = Math.hypot(dx, dy) - (q.reach ?? 0.9);
  if (d <= 0) return REACTION_S;
  const vmax = q.vmax ?? q.speed ?? 5.5;
  const a = q.accel ?? 4.0;
  const ux = dx / (d + (q.reach ?? 0.9));
  const uy = dy / (d + (q.reach ?? 0.9));
  const v0 = Math.max(0, vx * ux + vy * uy);
  const tA = Math.max(0, (vmax - v0) / a);        // time spent accelerating
  const dA = v0 * tA + 0.5 * a * tA * tA;         // distance that covers
  const run = d <= dA
    ? (Math.sqrt(v0 * v0 + 2 * a * d) - v0) / a
    : tA + (d - dA) / vmax;
  return REACTION_S + run;
}

/** Where a runner on current velocity will be at time t (drift model). */
export const driftAt = (q, t) => [q.p[0] + (q.v ? q.v[0] : 0) * t,
                                  q.p[1] + (q.v ? q.v[1] : 0) * t];

// ---------------------------------------------------------------------------
// the field

/**
 * Score every vertex direction of an icosphere for one kicker in one frozen
 * game state.
 *
 * @param {object} sphere  icosphere() result
 * @param {object} ctx
 * @param {number[]} ctx.from            ball position [x, y]
 * @param {object[]} ctx.players        everyone except the kicker:
 *        {id, team, p:[x,y], v:[vx,vy], vmax, accel, reach, up, gk}
 * @param {string} ctx.kickerTeam       'A' | 'B'
 * @param {number} ctx.speed            strike speed m/s
 * @param {number} [ctx.aLat]           lateral curve m/s²
 * @param {object} [ctx.goal]           {x, y, halfWidth, height} being attacked
 * @param {'auto'|'shot'|'pass'} [ctx.mode]
 * @param {*} [ctx.receiverId]          restrict pass scoring to one receiver
 * @returns {object} field — per-vertex arrays plus the ideal vector
 */
export function kickField(sphere, ctx) {
  const { verts, nV } = sphere;
  const mode = ctx.mode || 'auto';
  const speed = Math.min(ctx.speed ?? 24, BALL.maxKick);
  const aLat = ctx.aLat || 0;
  const players = ctx.players || [];
  const mates = players.filter((q) => q.team === ctx.kickerTeam);
  const opps = players.filter((q) => q.team !== ctx.kickerTeam);
  const goal = ctx.goal || null;
  const tau = ctx.tau ?? RACE.tau;

  const score = new Float32Array(nV);       // value of kicking here, 0..1
  const outcome = new Int8Array(nV);        // 0 none, 1 pass, 2 shot
  const receiver = new Int16Array(nV).fill(-1);   // index into ctx.players
  const claimant = new Int16Array(nV).fill(-1);   // first to any touch
  const claimT = new Float32Array(nV);      // when that touch happens
  const shotClear = new Float32Array(nV).fill(NaN);

  const sgn = goal ? (Math.sign(goal.x - ctx.from[0]) || 1) : 1;
  const half = goal ? goal.halfWidth - BALL.radius : 0;
  const top = goal ? goal.height - BALL.radius : 0;

  // Scratch shared across evaluations: samples of one traced path.
  const sx = [], sy = [], sz = [], st = [];

  // Score ONE direction. Used for every icosphere vertex, and then again to
  // refine the ideal vector below the grid's resolution — at 25 m the goal
  // mouth subtends ~8°, the same as a subdiv-3 edge, and an argmax snapped to
  // the nearest vertex would miss the corner it is pointing at.
  const evalDir = (d) => {
    const v0 = [d[0] * speed, d[1] * speed, d[2] * speed];

    // -- trace the path once, collect samples and the goal-line crossing
    sx.length = sy.length = sz.length = st.length = 0;
    let crossed = 0, crossT = Infinity;
    let prevX = ctx.from[0], prevY = ctx.from[1], prevZ = BALL.radius;
    traceFlight([ctx.from[0], ctx.from[1], BALL.radius], v0, aLat, {
      dt: RACE.dt,
      maxT: RACE.maxT,
      onStep: (p, v, t) => {
        sx.push(p[0]); sy.push(p[1]); sz.push(p[2]); st.push(t);
        if (goal && !crossed && (p[0] - goal.x) * sgn >= 0 && (prevX - goal.x) * sgn < 0) {
          const f = (goal.x - prevX) / ((p[0] - prevX) || 1e-6);
          const yAt = prevY + f * (p[1] - prevY);
          const zAt = prevZ + f * (p[2] - prevZ);
          if (Math.abs(yAt - goal.y) <= half && zAt >= 0 && zAt <= top) {
            crossed = 1; crossT = t;
          }
        }
        prevX = p[0]; prevY = p[1]; prevZ = p[2];
        return Math.hypot(v[0], v[1], v[2]) > RACE.minSpeed;
      },
    });
    const nS = st.length;
    if (!nS) return { score: 0, outcome: 0, receiverIdx: -1, claimIdx: -1, claimTime: 0 };

    // -- the race: every player's best margin along the path, and the first
    //    positive one in ball-time order (the claim).
    let claimIdx = -1, claimTime = Infinity, claimMargin = -Infinity;
    // per-player best margin over samples BEFORE the claim resolution is done
    // per receiver below; here we take the whole path for the claim itself.
    const bestMargin = new Float32Array(players.length).fill(-Infinity);
    const bestAt = new Float32Array(players.length).fill(Infinity);
    for (let s = 0; s < nS; s++) {
      const bx = sx[s], by = sy[s], bz = sz[s], t = st[s];
      if (t > crossT) break;                    // a scored ball is gone
      for (let qi = 0; qi < players.length; qi++) {
        const q = players[qi];
        if (bz > (q.up ?? 2.3)) continue;
        if (bz > RACE.catchHeight && !q.gk) continue;
        const m = t - timeToPoint(q, bx, by);
        if (m > bestMargin[qi]) { bestMargin[qi] = m; bestAt[qi] = t; }
        if (m >= 0 && t < claimTime) { claimTime = t; claimIdx = qi; }
      }
    }
    // (claim recorded by the caller)

    // -- shot value
    let shotP = 0;
    if (goal && crossed && mode !== 'pass') {
      // Clearance in TIME, converted to the kernel's metre-flavoured
      // beatsBlocker by an effective closing speed: a defender who is 0.2 s
      // late is about a metre short at a sprint.
      let worst = Infinity;
      for (let qi = 0; qi < players.length; qi++) {
        const q = players[qi];
        if (q.team === ctx.kickerTeam) continue;
        if (bestMargin[qi] === -Infinity) continue;   // never entered the race
        const metres = -bestMargin[qi] * (q.vmax ?? 5.5);
        if (metres < worst) worst = metres;
      }
      shotP = beatsBlocker(worst === Infinity ? 9 : worst);
    }

    // -- pass value: the intended receiver must win the race at some sample,
    //    and every opponent's chance of a touch before that sample is charged
    //    against it.
    let passP = 0, passRx = -1;
    if (mode !== 'shot') {
      for (let qi = 0; qi < players.length; qi++) {
        const q = players[qi];
        if (q.team !== ctx.kickerTeam) continue;
        if (ctx.receiverId != null && q.id !== ctx.receiverId) continue;
        if (bestMargin[qi] <= -1.5) continue;     // never in the race
        const tCatch = bestAt[qi];
        let keep = 1;
        for (let oi = 0; oi < players.length; oi++) {
          const o = players[oi];
          if (o.team === ctx.kickerTeam) continue;
          if (bestAt[oi] <= tCatch) keep *= 1 - sig(bestMargin[oi], tau);
        }
        const p = sig(bestMargin[qi], tau) * keep;
        if (p > passP) { passP = p; passRx = qi; }
      }
    }

    if (shotP >= passP && shotP > 0.01) {
      return { score: shotP, outcome: 2, receiverIdx: -1, claimIdx, claimTime, shotP };
    }
    if (passP > 0.01) {
      return { score: passP, outcome: 1, receiverIdx: passRx, claimIdx, claimTime };
    }
    return { score: 0, outcome: 0, receiverIdx: -1, claimIdx, claimTime };
  };

  // -- the grid
  for (let vi = 0; vi < nV; vi++) {
    const r = evalDir(verts[vi]);
    score[vi] = r.score; outcome[vi] = r.outcome; receiver[vi] = r.receiverIdx;
    claimant[vi] = r.claimIdx; claimT[vi] = r.claimTime;
    if (r.outcome === 2) shotClear[vi] = r.score;
  }

  // -- the ideal vector, polished below the grid
  let bestIdx = -1, bestVal = 0;
  for (let vi = 0; vi < nV; vi++) {
    if (score[vi] > bestVal) { bestVal = score[vi]; bestIdx = vi; }
  }
  let best = null;
  if (bestIdx >= 0) {
    let dir = verts[bestIdx].slice();
    let val = bestVal;
    let out = { outcome: outcome[bestIdx], receiverIdx: receiver[bestIdx] };
    // Two rounds of tangent-plane search at half and an eighth of the vertex
    // spacing: enough to land in a goal corner the grid straddles.
    const spacing = Math.sqrt((4 * Math.PI) / nV) * 1.1;
    for (const h of [spacing / 2, spacing / 8]) {
      // tangent basis at dir
      const up = Math.abs(dir[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      let u = [dir[1] * up[2] - dir[2] * up[1],
               dir[2] * up[0] - dir[0] * up[2],
               dir[0] * up[1] - dir[1] * up[0]];
      const ul = Math.hypot(u[0], u[1], u[2]);
      u = [u[0] / ul, u[1] / ul, u[2] / ul];
      const w = [dir[1] * u[2] - dir[2] * u[1],
                 dir[2] * u[0] - dir[0] * u[2],
                 dir[0] * u[1] - dir[1] * u[0]];
      for (let a = -2; a <= 2; a++) {
        for (let b = -2; b <= 2; b++) {
          if (!a && !b) continue;
          const c = [dir[0] + (a * u[0] + b * w[0]) * h,
                     dir[1] + (a * u[1] + b * w[1]) * h,
                     dir[2] + (a * u[2] + b * w[2]) * h];
          const cl = Math.hypot(c[0], c[1], c[2]);
          const cd = [c[0] / cl, c[1] / cl, c[2] / cl];
          const r = evalDir(cd);
          if (r.score > val) { val = r.score; dir = cd; out = r; }
        }
      }
    }
    best = { index: bestIdx, dir, value: val, outcome: out.outcome,
             receiver: out.receiverIdx >= 0 ? players[out.receiverIdx] : null };
  }

  return {
    sphere, speed, aLat, mode,
    score, outcome, receiver, claimant, claimT, shotClear,
    best,
  };
}

// ---------------------------------------------------------------------------
// the explicit lead
//
// The field already leads the runner implicitly. This solves the textbook
// version for the aim marker and the narrative: iterate flight time against
// the receiver's drifted position until they agree — "the ball and the man
// arrive at the same place at the same time".

/**
 * @param {number[]} from ball [x, y]
 * @param {object} receiver {p, v, vmax, accel, reach}
 * @param {'ground'|'driven'|'lofted'} technique
 * @param {function} solveLaunch kernel solver (passed in to keep this pure)
 * @returns {{target: number[], sol: object, time: number} | null}
 */
export function solveLead(from, receiver, technique, solveLaunch) {
  let T = Math.hypot(receiver.p[0] - from[0], receiver.p[1] - from[1]) / 18 + 0.3;
  let sol = null, target = null;
  for (let i = 0; i < 8; i++) {
    target = driftAt(receiver, T);
    sol = solveLaunch(from, target, technique);
    if (!sol) return null;
    const T2 = sol.time;
    if (Math.abs(T2 - T) < 0.02) break;
    T = T + (T2 - T) * 0.7;
  }
  return sol ? { target, sol, time: T } : null;
}
