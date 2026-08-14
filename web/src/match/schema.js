// match/schema.js — the moment contract of docs/ARCHITECTURE.md, enforced.
//
// The viewer never renders a file it has not validated: a moment that fails
// here is shown as a list of reasons, not as a half-drawn scene. The same
// checks run in tests/match.selftest.mjs against whatever store/ holds —
// fixture today, pipeline output later — which is the point: one contract,
// one validator, two callers. Pure data code: no DOM, no three.js.

const MAX_ERRORS = 40;

const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const isStr = (x) => typeof x === 'string' && x.length > 0;
const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const isVec = (x, n) => Array.isArray(x) && x.length === n && x.every(isNum);

export const PROVENANCE_VALUES = ['measured', 'derived', 'modelled', 'none'];

/**
 * Validate one moment file against the contract.
 * @param {object} m parsed store/moments/<id>.json
 * @returns {string[]} human-readable errors; empty means the file is sound
 */
export function validateMoment(m) {
  const errs = [];
  const bad = (msg) => { if (errs.length < MAX_ERRORS) errs.push(msg); };

  if (!isObj(m)) return ['moment is not an object'];
  if (!isStr(m.id)) bad('id: missing or not a string');

  // source
  if (!isObj(m.source)) bad('source: missing');
  else {
    const s = m.source;
    if (!Number.isInteger(s.half) || s.half < 1 || s.half > 2) bad('source.half: not 1|2');
    for (const k of ['kickoffS', 't0', 't1', 'fps']) {
      if (!isNum(s[k])) bad(`source.${k}: not a finite number`);
    }
    if (isNum(s.t0) && isNum(s.t1) && s.t1 <= s.t0) bad('source: t1 <= t0');
    if (isNum(s.fps) && s.fps <= 0) bad('source.fps: not positive');
    if (!isStr(s.video)) bad('source.video: missing');
  }

  // event
  if (!isObj(m.event)) bad('event: missing');
  else {
    for (const k of ['label', 'team', 'gameTime']) {
      if (!isStr(m.event[k])) bad(`event.${k}: missing or not a string`);
    }
  }

  // pitch
  if (!isObj(m.pitch) || !isNum(m.pitch.length) || !isNum(m.pitch.width)
      || m.pitch.length <= 0 || m.pitch.width <= 0) {
    bad('pitch: needs positive length and width');
  }

  // attack
  if (!isObj(m.attack)) bad('attack: missing');
  else {
    if (m.attack.team !== 'A' && m.attack.team !== 'B') bad("attack.team: not 'A'|'B'");
    const g = m.attack.goal;
    if (!isObj(g)) bad('attack.goal: missing');
    else {
      for (const k of ['x', 'y', 'halfWidth', 'height']) {
        if (!isNum(g[k])) bad(`attack.goal.${k}: not a finite number`);
      }
      if (isNum(g.halfWidth) && g.halfWidth <= 0) bad('attack.goal.halfWidth: not positive');
      if (isNum(g.height) && g.height <= 0) bad('attack.goal.height: not positive');
    }
  }

  // teams
  if (!isObj(m.teams)) bad('teams: missing');
  else {
    for (const t of ['A', 'B']) {
      if (!isObj(m.teams[t])) bad(`teams.${t}: missing`);
      else {
        if (!isStr(m.teams[t].name)) bad(`teams.${t}.name: missing`);
        if (!isStr(m.teams[t].kit)) bad(`teams.${t}.kit: missing`);
      }
    }
  }

  // frames
  if (!Array.isArray(m.frames) || m.frames.length === 0) bad('frames: missing or empty');
  else {
    let prevT = -Infinity;
    for (let i = 0; i < m.frames.length && errs.length < MAX_ERRORS; i++) {
      const f = m.frames[i];
      if (!isObj(f)) { bad(`frames[${i}]: not an object`); continue; }
      if (!isNum(f.t)) bad(`frames[${i}].t: not a finite number`);
      else {
        if (f.t <= prevT) bad(`frames[${i}].t: not strictly increasing`);
        prevT = f.t;
      }
      if (f.ball !== null && !isVec(f.ball, 3)) {
        bad(`frames[${i}].ball: not null and not [x,y,z] finite`);
      }
      if (!Array.isArray(f.players)) { bad(`frames[${i}].players: not an array`); continue; }
      for (let j = 0; j < f.players.length && errs.length < MAX_ERRORS; j++) {
        const q = f.players[j];
        const at = `frames[${i}].players[${j}]`;
        if (!isObj(q)) { bad(`${at}: not an object`); continue; }
        if (!isNum(q.id)) bad(`${at}.id: not a number`);
        if (q.team !== 'A' && q.team !== 'B') bad(`${at}.team: not 'A'|'B'`);
        if (typeof q.gk !== 'boolean') bad(`${at}.gk: not a boolean`);
        if (!isVec(q.p, 2)) bad(`${at}.p: not [x,y] finite`);
        if (!isVec(q.v, 2)) bad(`${at}.v: not [vx,vy] finite`);
        if (q.pose !== null && !Number.isInteger(q.pose)) bad(`${at}.pose: not null|int`);
      }
    }
  }

  // poses — optional content, mandatory shape
  if (!Array.isArray(m.poses)) bad('poses: not an array');
  else {
    for (let i = 0; i < m.poses.length && errs.length < MAX_ERRORS; i++) {
      const p = m.poses[i];
      const at = `poses[${i}]`;
      if (!isObj(p)) { bad(`${at}: not an object`); continue; }
      if (!isNum(p.player)) bad(`${at}.player: not a number`);
      if (!isNum(p.t0)) bad(`${at}.t0: not a finite number`);
      if (!isNum(p.fps) || p.fps <= 0) bad(`${at}.fps: not positive`);
      if (!Array.isArray(p.joints) || p.joints.length === 0) {
        bad(`${at}.joints: missing or empty`);
      } else {
        const first = p.joints[0];
        if (!Array.isArray(first)) bad(`${at}.joints[0]: not an array`);
        else if (!first.every((j) => isVec(j, 3))) bad(`${at}.joints[0]: joints are not [x,y,z] finite`);
        const nJ = Array.isArray(first) ? first.length : 0;
        for (let k = 1; k < p.joints.length; k++) {
          if (!Array.isArray(p.joints[k]) || p.joints[k].length !== nJ) {
            bad(`${at}.joints[${k}]: joint count differs from frame 0`);
            break;
          }
        }
      }
    }
  }

  // kick
  if (!isObj(m.kick)) bad('kick: missing');
  else {
    if (!Number.isInteger(m.kick.frame)) bad('kick.frame: not an integer');
    else if (Array.isArray(m.frames)
        && (m.kick.frame < 0 || m.kick.frame >= m.frames.length)) {
      bad('kick.frame: outside frames');
    }
    if (!isNum(m.kick.kicker)) bad('kick.kicker: not a number');
    if (m.kick.speedEst != null && (!isNum(m.kick.speedEst) || m.kick.speedEst <= 0)) {
      bad('kick.speedEst: present but not a positive number');
    }
  }

  // provenance — every field carries its source, honestly
  if (!isObj(m.provenance)) bad('provenance: missing');
  else {
    for (const k of ['positions', 'velocities', 'ball', 'poses']) {
      if (!PROVENANCE_VALUES.includes(m.provenance[k])) {
        bad(`provenance.${k}: not one of ${PROVENANCE_VALUES.join('|')}`);
      }
    }
    if (m.provenance.notes != null
        && !(Array.isArray(m.provenance.notes) && m.provenance.notes.every(isStr))) {
      bad('provenance.notes: present but not string[]');
    }
  }

  if (errs.length >= MAX_ERRORS) errs.push('… further errors withheld');
  return errs;
}

/**
 * Validate store/match.json — the light index the moments hang off.
 * @returns {string[]} errors; empty means sound
 */
export function validateMatchIndex(j) {
  const errs = [];
  if (!isObj(j)) return ['match.json is not an object'];
  if (!isObj(j.match) || !isStr(j.match.name)) errs.push('match.name: missing');
  if (!Array.isArray(j.moments)) errs.push('moments: not an array');
  else {
    j.moments.forEach((r, i) => {
      if (!isObj(r) || !isStr(r.id)) errs.push(`moments[${i}].id: missing`);
      if (isObj(r) && !isObj(r.event)) errs.push(`moments[${i}].event: missing`);
    });
  }
  return errs;
}
