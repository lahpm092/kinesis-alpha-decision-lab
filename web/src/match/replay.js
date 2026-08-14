// match/replay.js — the frozen-state logic of the moment viewer, kept pure.
//
// Everything the 3D view decides ABOUT a moment — who carries the ball, what
// frozen state the kick field sees, how frames interpolate, what the taken
// kick's direction actually was — lives here with no DOM and no three.js, so
// tests/match.selftest.mjs can hold it to account in node against the same
// store/ files the browser loads.
//
// Units and frame follow the kernel: metres, seconds; pitch x 0..L, y 0..W,
// z up. Directions are unit vectors in that frame.

/** The sphere belongs to the recorded kicker within ±1 s of the kick. */
export const KICK_WINDOW_S = 1.0;

// Runner ceilings for real-match players. The broadcast gives positions and
// velocities but not athletic attributes, so the race runs on one honest
// population prior rather than an invented per-player rating; the same
// numbers the geodesic selftests exercise.
export const RUNNER = {
  outfield: { vmax: 7.5, accel: 4.5, reach: 0.9, up: 2.3 },
  gk: { vmax: 6.5, accel: 5.0, reach: 1.4, up: 2.4 },
};

/** Fallback strike speed when the pipeline could not estimate one. */
export const DEFAULT_KICK_SPEED = 26;

const norm3 = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-9 ? [v[0] / l, v[1] / l, v[2] / l] : null;
};

/**
 * Resolve kick.kicker to an index in frame.players. Shirt numbers repeat
 * across teams (both Clásico squads field a 9), so the attacking team wins
 * the tie; a bare id match is the fallback.
 * @returns {number} index into frame.players, or -1
 */
export function resolveKicker(frame, kickerId, attackTeam) {
  let byId = -1;
  for (let i = 0; i < frame.players.length; i++) {
    const q = frame.players[i];
    if (q.id !== kickerId) continue;
    if (q.team === attackTeam) return i;
    if (byId < 0) byId = i;
  }
  return byId;
}

/**
 * Who carries the ball at frame `fi`: the recorded kicker within ±1 s of
 * kick.frame, else the player nearest the ball — either team, because the
 * sphere is honest about turnovers. A frame with a null ball outside the
 * kick window has no carrier: no ball, no sphere, no guess.
 * @returns {{index: number, player: object} | null}
 */
export function pickCarrier(moment, fi) {
  const frame = moment.frames[fi];
  if (!frame || !Array.isArray(frame.players) || !frame.players.length) return null;
  const fps = moment.source?.fps || 12.5;

  if (moment.kick && Math.abs(fi - moment.kick.frame) <= KICK_WINDOW_S * fps) {
    const i = resolveKicker(frame, moment.kick.kicker, moment.attack?.team);
    if (i >= 0) return { index: i, player: frame.players[i] };
  }

  if (!frame.ball) return null;
  let best = -1, bestD = Infinity;
  for (let i = 0; i < frame.players.length; i++) {
    const q = frame.players[i];
    const d = Math.hypot(q.p[0] - frame.ball[0], q.p[1] - frame.ball[1]);
    if (d < bestD) { bestD = d; best = i; }
  }
  return best >= 0 ? { index: best, player: frame.players[best] } : null;
}

/**
 * The frozen state handed to geodesic/kickField for one frame and carrier:
 * every OTHER player from the frame with their measured v and the population
 * runner ceilings, launch point at the ball (carrier's feet when the ball is
 * withheld), speed from kick.speedEst or the default, and the goal the
 * carrier's team attacks — moment.attack's goal, mirrored across the pitch
 * when the carrier turns out to be defending it.
 * @returns {object} ctx for kickField, plus `fromZ` for the sphere's height
 */
export function fieldCtxFor(moment, fi, carrier) {
  const frame = moment.frames[fi];
  const players = [];
  for (let i = 0; i < frame.players.length; i++) {
    if (i === carrier.index) continue;
    const q = frame.players[i];
    const r = q.gk ? RUNNER.gk : RUNNER.outfield;
    players.push({
      id: q.id, team: q.team, p: [q.p[0], q.p[1]], v: [q.v[0], q.v[1]],
      vmax: r.vmax, accel: r.accel, reach: r.reach, up: r.up, gk: !!q.gk,
    });
  }
  const g = moment.attack.goal;
  const mirrored = carrier.player.team !== moment.attack.team;
  const goal = mirrored
    ? { x: moment.pitch.length - g.x, y: g.y, halfWidth: g.halfWidth, height: g.height }
    : { x: g.x, y: g.y, halfWidth: g.halfWidth, height: g.height };
  return {
    from: frame.ball ? [frame.ball[0], frame.ball[1]]
                     : [carrier.player.p[0], carrier.player.p[1]],
    fromZ: frame.ball ? frame.ball[2] : 0.11,
    players,
    kickerTeam: carrier.player.team,
    speed: moment.kick?.speedEst ?? DEFAULT_KICK_SPEED,
    goal,
    mode: 'auto',
  };
}

/** The carrier's facing: their velocity, or square at the goal if planted. */
export function facingOf(carrier, ctx) {
  const v = carrier.player.v;
  const s = Math.hypot(v[0], v[1]);
  if (s > 0.3) return [v[0] / s, v[1] / s, 0];
  return norm3([ctx.goal.x - ctx.from[0], ctx.goal.y - ctx.from[1], 0]) || [1, 0, 0];
}

/**
 * Interpolated scene state at float frame `f`. Players lerp p and v between
 * the bracketing frames (matched by team + id). The ball lerps only when
 * BOTH sides have one — a gap does not interpolate away, it stays a gap.
 * @returns {{t: number, ball: number[]|null, players: object[]}}
 */
export function interpState(frames, f) {
  const n = frames.length;
  const fi = Math.max(0, Math.min(n - 1, f));
  const i0 = Math.floor(fi);
  const i1 = Math.min(n - 1, i0 + 1);
  const a = frames[i0], b = frames[i1];
  const u = fi - i0;
  if (u < 1e-6 || i0 === i1) {
    return { t: a.t, ball: a.ball ? a.ball.slice() : null,
             players: a.players.map((q) => ({ ...q, p: q.p.slice(), v: q.v.slice() })) };
  }
  const bByKey = new Map();
  for (const q of b.players) bByKey.set(`${q.team}:${q.id}`, q);
  const players = a.players.map((q) => {
    const q2 = bByKey.get(`${q.team}:${q.id}`);
    if (!q2) return { ...q, p: q.p.slice(), v: q.v.slice() };
    return {
      ...q,
      p: [q.p[0] + (q2.p[0] - q.p[0]) * u, q.p[1] + (q2.p[1] - q.p[1]) * u],
      v: [q.v[0] + (q2.v[0] - q.v[0]) * u, q.v[1] + (q2.v[1] - q.v[1]) * u],
    };
  });
  const ball = a.ball && b.ball
    ? [0, 1, 2].map((k) => a.ball[k] + (b.ball[k] - a.ball[k]) * u)
    : null;
  return { t: a.t + (b.t - a.t) * u, ball, players };
}

/**
 * The kick that was taken: the ball's actual launch direction at kick.frame,
 * read from the first following frame where the ball has moved at least
 * `minStep` metres. Null when the ball is withheld around the kick — the
 * comparison line then shows an em dash, not a guess.
 * @returns {number[]|null} unit [x, y, z]
 */
export function actualKickDir(moment, minStep = 0.5) {
  const k = moment.kick?.frame;
  if (k == null) return null;
  const b0 = moment.frames[k]?.ball;
  if (!b0) return null;
  for (let j = k + 1; j < Math.min(moment.frames.length, k + 9); j++) {
    const b = moment.frames[j]?.ball;
    if (!b) continue;
    const d = [b[0] - b0[0], b[1] - b0[1], b[2] - b0[2]];
    if (Math.hypot(d[0], d[1], d[2]) >= minStep) return norm3(d);
  }
  return null;
}

/** Direction → azimuth/elevation in degrees, pitch frame (az 0 = +x). */
export function azElDeg(dir) {
  return {
    az: (Math.atan2(dir[1], dir[0]) * 180) / Math.PI,
    el: (Math.asin(Math.max(-1, Math.min(1, dir[2]))) * 180) / Math.PI,
  };
}

/** Great-arc angle between two unit vectors, degrees. */
export function arcDeg(a, b) {
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return (Math.acos(Math.max(-1, Math.min(1, d))) * 180) / Math.PI;
}

/**
 * Frames the record is honest about not having: a null ball, no players, or
 * a hole in the frame clock. The rail draws these as withheld ticks.
 * @returns {Set<number>} frame indices
 */
export function gapFrames(moment) {
  const gaps = new Set();
  const fps = moment.source?.fps || 12.5;
  const frames = moment.frames;
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f.ball) gaps.add(i);
    if (!Array.isArray(f.players) || f.players.length === 0) gaps.add(i);
    if (i > 0 && f.t - frames[i - 1].t > 1.6 / fps) gaps.add(i);
  }
  return gaps;
}
