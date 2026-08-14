// lab/squads.js — the pure half of the sandbox.
//
// Everything in this file runs in node with no DOM, no three.js and no Rapier,
// which is what lets web/tests/lab.selftest.mjs hold it to account. It owns:
//
//   · the sandbox squads (invented ceilings, stated as such — the sandbox is
//     the one place in the family where a sim block is authored, not measured);
//   · the slider ↔ sim mapping (accuracy is the interesting one: it maps
//     INVERSELY onto the kernel's aim_sigma, 0.03..0.22 rad);
//   · the frozen-snapshot builder that turns a live engine state into the
//     player list geodesic/kickfield.js races over;
//   · carrier pick (possession first, else nearest to the ball);
//   · the receipt: an engine kick event turned into one honest mono line —
//     intended vs sampled direction, and the probability the kicker spent.
//
// Units follow the kernel: metres, seconds, radians; pitch x 0..L, y 0..W.

import { LAWS } from '../kernel/rules.js';
import { BALL } from '../kernel/aiming.js';

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export const wrapPi = (a) => {
  let r = a;
  while (r > Math.PI) r -= 2 * Math.PI;
  while (r < -Math.PI) r += 2 * Math.PI;
  return r;
};
export const deg = (r) => (r * 180) / Math.PI;

// ---------------------------------------------------------------------------
// sliders ↔ sim
//
// Four knobs per piece. Three write straight into the engine's measured-key
// slots (v_max, a_max, d_max); accuracy writes into aim_sigma through an
// inverse linear map, so the slider reads the way a reader expects — right is
// better — while the kernel keeps its dispersion in radians.

export const SIGMA_MIN = 0.03;   // rad — a pro's foot
export const SIGMA_MAX = 0.22;   // rad — pub league

export const accuracyToSigma = (acc) =>
  SIGMA_MAX - clamp(acc, 0, 1) * (SIGMA_MAX - SIGMA_MIN);
export const sigmaToAccuracy = (sigma) =>
  clamp((SIGMA_MAX - sigma) / (SIGMA_MAX - SIGMA_MIN), 0, 1);

export const ATTRS = [
  { key: 'accuracy', label: 'accuracy',     min: 0,  max: 1,   step: 0.01, unit: '',     places: 2 },
  { key: 'v_max',    label: 'max speed',    min: 4,  max: 9.5, step: 0.05, unit: 'm/s',  places: 2 },
  { key: 'a_max',    label: 'acceleration', min: 2,  max: 8,   step: 0.05, unit: 'm/s²', places: 2 },
  { key: 'd_max',    label: 'deceleration', min: 3,  max: 10,  step: 0.05, unit: 'm/s²', places: 2 },
];

export function attrGet(sim, key) {
  if (key === 'accuracy') return sigmaToAccuracy(sim.aim_sigma ?? 0.075);
  return sim[key];
}

/** Clamp to the slider's range, write into the sim block, return what stuck. */
export function attrSet(sim, key, value) {
  const spec = ATTRS.find((a) => a.key === key);
  if (!spec) return null;
  const v = clamp(Number(value), spec.min, spec.max);
  if (!Number.isFinite(v)) return null;
  if (key === 'accuracy') sim.aim_sigma = accuracyToSigma(v);
  else sim[key] = v;
  return v;
}

// ---------------------------------------------------------------------------
// squads
//
// 7 a side, which the engine's slot allocator fields as keeper, two centre
// backs, a pivot, a striker and two full-back slots (its SLOTS priorities
// 0..6); giving each side GK/DF/DF/MF/MF/FW/FW lets affinity put a knight and
// a queen in the wide slots instead of four identical rooks. Every number
// below is an authored sandbox ceiling, not a measurement, and the view says
// so on the panel. All sim keys the engine's assertSim demands are present,
// technique block included, so nothing is silently defaulted.

const BASE_SIM = {
  GK: { v_max: 6.4, a_max: 3.6, d_max: 5.2, endurance: 0.70, pass_acc: 0.74,
        pass_range: 26, control: 0.60, vision: 0.50, agility: 0.62,
        press_resist: 0.50, aim_sigma: 0.085, loft_share: 0.50, curve: 0.20,
        receive: 0.68 },
  DF: { v_max: 7.0, a_max: 4.2, d_max: 5.6, endurance: 0.68, pass_acc: 0.78,
        pass_range: 22, control: 0.58, vision: 0.52, agility: 0.50,
        press_resist: 0.58, aim_sigma: 0.085, loft_share: 0.45, curve: 0.30,
        receive: 0.62 },
  MF: { v_max: 7.4, a_max: 4.6, d_max: 5.8, endurance: 0.72, pass_acc: 0.84,
        pass_range: 20, control: 0.68, vision: 0.74, agility: 0.62,
        press_resist: 0.56, aim_sigma: 0.065, loft_share: 0.38, curve: 0.45,
        receive: 0.70 },
  FW: { v_max: 8.2, a_max: 5.2, d_max: 6.2, endurance: 0.64, pass_acc: 0.80,
        pass_range: 17, control: 0.72, vision: 0.60, agility: 0.70,
        press_resist: 0.52, aim_sigma: 0.060, loft_share: 0.35, curve: 0.50,
        receive: 0.72 },
};

export const SEVEN = ['GK', 'DF', 'DF', 'MF', 'MF', 'FW', 'FW'];

// Deterministic per-slot variation so the two wingers are not clones; small
// enough that every ceiling stays inside its slider range.
const TWEAK = [0, 0.10, -0.08, 0.14, -0.12, 0.06, -0.05];
const r2 = (v) => Math.round(v * 100) / 100;

export function makeSquads() {
  const side = (s) => SEVEN.map((pos, i) => ({
    id: `${s}${i + 1}`,
    label: `${s}${i + 1}`,
    position: pos,
    sim: {
      ...BASE_SIM[pos],
      v_max: r2(BASE_SIM[pos].v_max + TWEAK[i]),
      a_max: r2(BASE_SIM[pos].a_max + TWEAK[i] * 0.5),
    },
  }));
  return { a: side('A'), b: side('B') };
}

// ---------------------------------------------------------------------------
// carrier pick + snapshot
//
// The sphere is drawn for the piece the kick would come from: the possessor
// when the engine says somebody has it, otherwise whoever is nearest the ball
// (which during a restart is normally the taker walking to the spot).

export function pickCarrier(state) {
  const ps = (state && state.players) || [];
  if (!ps.length) return null;
  const ownerId = state.ball ? state.ball.ownerId : null;
  if (ownerId != null) {
    const a = ps.find((q) => q.id === ownerId && q._onPitch !== false);
    if (a) return { agent: a, held: true };
  }
  let best = null;
  let bd = Infinity;
  for (const q of ps) {
    if (q._onPitch === false) continue;
    const d = Math.hypot(q.p[0] - state.ball.p[0], q.p[1] - state.ball.p[1]);
    if (d < bd) { bd = d; best = q; }
  }
  return best ? { agent: best, held: false } : null;
}

/** The kick-speed slider's range. Capped at the kernel's own maxKick so the
 *  sphere can never be computed at a speed no boot delivers. */
export const KICK = { min: 12, max: Math.min(34, BALL.maxKick), def: 24 };

/**
 * Freeze one engine state into the ctx geodesic/kickfield.js wants: every
 * player except the carrier as a runner {id, team, p, v, vmax, accel, reach,
 * up, gk}, the kicker's team letter, the goal they attack, mode 'auto'.
 */
export function buildKickSnapshot(state, carrier, kickSpeed = KICK.def) {
  const [L, W] = state.pitch || [105, 68];
  const dir = ((state.attackDir || { a: 1, b: -1 })[carrier.side]) || 1;
  const players = [];
  for (const q of state.players) {
    if (q.id === carrier.id || q._onPitch === false) continue;
    players.push({
      id: q.id,
      team: q.side === 'a' ? 'A' : 'B',
      p: [q.p[0], q.p[1]],
      v: [q.v[0], q.v[1]],
      vmax: q.sim.v_max,
      accel: q.sim.a_max,
      reach: 0.9,
      up: q.position === 'GK' ? 2.6 : 2.3,
      gk: q.position === 'GK',
    });
  }
  return {
    from: [state.ball.p[0], state.ball.p[1]],
    players,
    kickerTeam: carrier.side === 'a' ? 'A' : 'B',
    speed: clamp(kickSpeed, KICK.min, KICK.max),
    goal: { x: dir > 0 ? L : 0, y: W / 2,
            halfWidth: LAWS.goalWidth / 2, height: LAWS.goalHeight },
    mode: 'auto',
  };
}

/** The sphere's facing arc: the carrier's direction of travel, or the attack
 *  direction when they are standing still. Unit vector in the pitch frame. */
export function facingOf(agent, dir = 1) {
  const vx = agent.v ? agent.v[0] : 0;
  const vy = agent.v ? agent.v[1] : 0;
  const s = Math.hypot(vx, vy);
  if (s > 0.6) return [vx / s, vy / s, 0];
  return [dir >= 0 ? 1 : -1, 0, 0];
}

// ---------------------------------------------------------------------------
// the receipt
//
// When an AI piece kicks, the engine has already drawn once from the piece's
// own dispersion (engine.js adds rng.gauss()·sigma to the solved azimuth).
// The event does not carry the draw, but the ball's velocity does: the line
// below reconstructs intended vs sampled from what the engine wrote into the
// state on the very step of the kick. The lead-point formula is the engine's
// own (_passOptions: eta = clamp(d/14, 0.15, 1.6), aim = p + v·eta·0.75), so
// "wide of the lead" is measured against the point the engine aimed at.

export function passLeadPoint(from, q) {
  const d = Math.hypot(q.p[0] - from[0], q.p[1] - from[1]);
  const eta = clamp(d / 14, 0.15, 1.6);
  return [q.p[0] + (q.v ? q.v[0] : 0) * eta * 0.75,
          q.p[1] + (q.v ? q.v[1] : 0) * eta * 0.75];
}

export function labelOf(state, id) {
  if (id == null) return null;
  const a = (state.players || []).find((q) => q.id === id);
  return a ? (a.label || a.id) : String(id);
}

const PASS_KINDS = new Set(['pass', 'kick_off', 'throw_in', 'corner',
                            'goal_kick', 'free_kick']);
const lc = (s) => (s == null ? '—' : String(s).toLowerCase());

/**
 * One mono line for a kick the engine just resolved, or null when the event
 * is not a kick. Call it on the same step the event was drained, while the
 * ball's velocity is still (within one 1/60 step of) the launch vector.
 */
export function receiptFor(ev, state) {
  if (!ev || !state || !state.ball) return null;
  const d = ev.detail || {};
  const v = state.ball.v;
  const vAz = Math.atan2(v[1], v[0]);
  const dir = ((state.attackDir || { a: 1, b: -1 })[ev.side]) || 1;

  if (ev.type === 'shot') {
    const who = lc(labelOf(state, ev.playerId));
    const pG = d.xg != null ? ` · p(goal) ${Number(d.xg).toFixed(2)}` : '';
    const aim = state.aim;
    const fresh = aim && aim.playerId === ev.playerId && aim.field &&
                  aim.field.best && aim.aim &&
                  (state.t - (aim.t ?? -99)) < 2.5;
    if (fresh) {
      // Intended vs ideal, then intended vs sampled. Azimuth grows toward +y;
      // for a shooter attacking +x that is their left, attacking −x their
      // right — hence the sign flip by attack direction.
      const off = (aim.aim.az ?? 0) - (aim.field.best.az ?? 0);
      const offDeg = Math.abs(deg(off));
      const aimed = offDeg < 0.05
        ? 'aimed at ideal'
        : `aimed ${offDeg.toFixed(1)}° ${off * dir > 0 ? 'left' : 'right'} of ideal`;
      const drew = wrapPi(vAz - ((aim.field.centre ?? 0) + (aim.aim.az ?? 0)));
      return `${who} · shot · ${aimed} · drew ${Math.abs(deg(drew)).toFixed(1)}° wide${pG}`;
    }
    // No fresh plan on the state (free kick, penalty): judge against the
    // centre of the goal mouth instead, and say so.
    const [L, W] = state.pitch || [105, 68];
    const at = ev.at || state.ball.p;
    const want = Math.atan2(W / 2 - at[1], (dir > 0 ? L : 0) - at[0]);
    const drew = wrapPi(vAz - want);
    const sig = d.sigma != null ? ` · σ ${deg(d.sigma).toFixed(1)}°` : '';
    return `${who} · shot · drew ${Math.abs(deg(drew)).toFixed(1)}° off centre${sig}${pG}`;
  }

  if (PASS_KINDS.has(ev.type) && ev.targetId && d.sigma != null) {
    const q = (state.players || []).find((p) => p.id === ev.targetId);
    const from = ev.at || state.ball.p;
    const lead = q ? passLeadPoint(from, q) : null;
    const want = lead
      ? Math.atan2(lead[1] - from[1], lead[0] - from[0])
      : vAz;
    const drew = wrapPi(vAz - want);
    const who = lc(labelOf(state, ev.playerId));
    const to = lc(labelOf(state, ev.targetId));
    const kind = ev.type === 'pass' ? 'pass' : ev.type.replace(/_/g, ' ');
    const pk = d.p != null ? ` · p(keep) ${Number(d.p).toFixed(2)}` : '';
    return `${who} · ${kind} → ${to} · drew ${Math.abs(deg(drew)).toFixed(1)}° wide`
         + ` · σ ${deg(d.sigma).toFixed(1)}°${pk}`;
  }

  return null;
}

/** The law lines the receipt slot also carries — the events worth a HUD beat
 *  that are not kicks. Null for everything else. */
export function noticeFor(ev, state) {
  if (!ev) return null;
  const d = ev.detail || {};
  const who = lc(labelOf(state, ev.playerId));
  switch (ev.type) {
    case 'goal':
      return `law 10 · goal — ${who}${d.score ? ` · ${d.score}` : ''}`;
    case 'offside':
      return `law 11 · offside — ${who}`;
    case 'save':
      return `save — ${who}${d.blocked ? ' (block)' : ''}`;
    case 'foul':
      return `law 12 · foul — ${who}${d.penalty ? ' · penalty' : ''}`;
    case 'card':
      return `law 12 · ${d.card === 'r' ? 'red card' : 'yellow card'} — ${who}`;
    case 'penalty':
      return `law 14 · penalty — ${who}`;
    case 'reception_failed':
      return d.p != null
        ? `first touch — ${who} lost it · p was ${Number(d.p).toFixed(2)}`
        : `first touch — ${who} lost it`;
    case 'period_end':
      return `law 7 · ${d.full_time ? 'full time' : d.abandoned ? 'abandoned' : 'half time'}`
           + `${d.score ? ` · ${d.score}` : ''}`;
    default:
      return null;
  }
}

export const fmtClock = (t) => {
  const s = Math.max(0, Math.floor(t));
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
};
