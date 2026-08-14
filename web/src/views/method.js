// views/method.js — METHOD: what this lab measures, how, and what it refuses.
// Static prose + ledgers drawn from docs/THEORY.md, ARCHITECTURE.md and
// PROVENANCE.md. No canvas, no loops — dispose only removes the DOM.

import { el, frag } from '../core/ui.js';

const sect = (title, meta) =>
  el('div', 'section-head', el('div', 't', title), meta ? el('div', 'm', meta) : null);

const kv = (k, v, why) =>
  el('div', 'kv', el('span', '', k), el('b', '', v), why ? el('span', 'why', why) : null);

const chip = (label, kind) => el('span', `chip chip--${kind}`, label);

export async function render(mountEl, _ctx) {
  const root = el('div', 'method');

  // ------------------------------------------------------------- header
  root.append(
    el('div', 'kicker', 'the geometry of the kick'),
    el('h1', 'h-title', 'One sphere of directions, scored by a race.'),
    el('p', 'h-sub',
      'Every question here reduces to one object: the unit sphere of directions ',
      'a kicker can strike. The lab colors that sphere by what happens if you kick there — ',
      'a race between the ball and twenty-one runners — and the sweet spot is a region ',
      'of the coloring, bounded by geodesics. One match, one geometry, one honest ledger.'),
  );

  // ------------------------------------------------------------- race model
  root.append(
    sect('the race model', 'score = min margin over every runner'),
    el('div', 'grid grid-2',
      el('section', 'panel',
        el('div', 'panel-h', el('span', '', 'shot on goal'), chip('corridor', 'dim')),
        el('p', 'prose',
          'A trajectory must cross the goal plane inside the mouth — frame hits count as misses. ',
          'Its score combines two margins over the whole flight corridor.'),
        el('div', 'rule'),
        kv('keeper margin', 'maximize', 'crossing point vs the keeper’s reachable dive set at crossing time'),
        kv('corridor separation', 'minimum over defenders', 'closest approach to each time-expanded opponent'),
        el('p', 'prose',
          'Defenders are scored where they can be, not where they stand: each one moves toward the ',
          'corridor at full speed from kick time. A defender 2 m from the path with 0.3 s to react is ',
          'worse than one 4 m away with 1.2 s. The corridor is only as safe as its tightest defender.'),
      ),
      el('section', 'panel',
        el('div', 'panel-h', el('span', '', 'pass to a teammate'), chip('intercept', 'dim')),
        el('p', 'prose',
          'The receiver is not where they are — they are where they will be. For a candidate receiver ',
          'the aim solves the intercept problem: find the flight time at which the ball’s arrival point ',
          'matches a point the runner can reach, leading them by the curved trajectory’s time of flight, ',
          'not by straight-line distance.'),
        el('div', 'rule'),
        kv('feasibility', 'receiver reaches arrival', 'accel / decel bounded run to the landing point'),
        kv('risk', 'opponent time margins', 'each opponent races the ball to every point of its path'),
        kv('named target', 'closest to landing zone', 'an opponent arriving first shows up as risk, not as silence'),
      ),
    ),
  );

  // ------------------------------------------------------------- instrument
  root.append(
    sect('the icosphere instrument', 'the low-poly sphere is the quadrature grid'),
    el('div', 'grid grid-3',
      el('section', 'panel',
        el('div', 'panel-h', el('span', '', 'grid')),
        kv('working grid', 'icosphere(3)'),
        kv('vertices', '642', 'one scored direction each'),
        kv('faces', '1280', 'face areas are the quadrature weights'),
        kv('ideal vector', 'argmax f', 'sub-grid refined before display'),
        el('p', 'prose',
          'The transparent low-poly sphere is not a rendering choice. Its vertices sample the scalar ',
          'field f : S² → [0,1], and its face areas weight every integral taken on it.'),
      ),
      el('section', 'panel',
        el('div', 'panel-h', el('span', '', 'geodesics')),
        kv('sweet spot', '{ f ≥ α·max f }', 'a superlevel set of the score'),
        kv('its boundary', 'closed geodesic contour', 'drawn as a bone polyline on the sphere'),
        kv('the turn', 'great-circle arc', 'from the player’s facing to the ideal vector'),
        el('p', 'prose',
          'The ring is the boundary of what is good enough; the arc is the turn the kicker must ',
          'make to reach the best of it.'),
      ),
      el('section', 'panel',
        el('div', 'panel-h', el('span', '', 'vmf accuracy'), chip('the halo', 'accent')),
        kv('a kick is', 'a distribution', 'von Mises–Fisher, centred on the aim'),
        kv('κ from accuracy', 'kernel aim_sigma', 'κ → ∞ pro · κ small pub league'),
        kv('success probability', 'vMF-weighted integral', 'of the outcome field, on the same grid'),
        el('p', 'prose',
          'A player with finite accuracy does not kick a point. The glowing halo is the distribution ',
          'their foot draws from — and in the sandbox the AI pieces sample that same distribution ',
          'when they kick. What you see is what they do.'),
      ),
    ),
  );

  // ------------------------------------------------------------- ball flight
  root.append(
    sect('ball flight', 'one implementation of ballistic truth'),
    el('section', 'panel',
      el('div', 'panel-h', el('span', '', 'kernel/aiming.js — vendored, never re-derived'), chip('kernel', 'dim')),
      el('p', 'prose',
        'The flight model is not re-derived here. It is vendored from kinesis-alpha, whose constants ',
        'were fitted against 23 measured flights from real footage — a stronger warrant than quoting ',
        'wind-tunnel drag curves, though the literature (Goff & Carré; Bray & Kerwin; Asai’s drag-crisis ',
        'data) brackets the same numbers. One implementation serves the real-match analysis and the ',
        'sandbox live, so the two can never disagree.'),
      el('div', 'grid grid-4',
        frag(
          el('div', '', kv('drag stand-in', '≈8 m/s² at 25 m/s', 'post-drag-crisis size-5 ball')),
          el('div', '', kv('magnus bridge', 'k = 1.1·10⁻³', 'lateral accel per rad of spin')),
          el('div', '', kv('bounce', 'e = 0.34', 'grass grab 0.58 · roll 2.9 m/s²')),
          el('div', '', kv('selftest', '134 checks', 'run in ./dlab selftest')),
        ),
      ),
    ),
  );

  // ------------------------------------------------------------- provenance ledger
  root.append(
    sect('measured · derived · modelled', 'every number carries its source'),
    el('div', 'grid grid-2',
      el('section', 'panel',
        el('div', 'panel-h', el('span', '', 'the ledger')),
        el('div', 'kv', el('span', '', 'poses'), chip('measured', 'measured'),
          el('span', 'why', 'SAM 3D Body (MHR-70) on the kick window')),
        el('div', 'kv', el('span', '', 'positions'), chip('derived', 'derived'),
          el('span', 'why', 'masks → tracks → homography → pitch metres')),
        el('div', 'kv', el('span', '', 'velocities'), chip('derived', 'derived'),
          el('span', 'why', 'Savitzky–Golay smoothed differences')),
        el('div', 'kv', el('span', '', 'ball, when SAM 3 sees it'), chip('measured', 'measured'),
          el('span', 'why', 'video text-prompt “ball” on the window')),
        el('div', 'kv', el('span', '', 'ball, when it cannot'), chip('modelled', 'modelled'),
          el('span', 'why', 'kick event + kernel flight fit — and labelled so')),
        el('div', 'kv', el('span', '', 'kick sphere, scores, halos'), chip('derived', 'derived'),
          el('span', 'why', 'computed from the above by the kernel race')),
      ),
      el('section', 'panel panel--accent',
        el('div', 'panel-h', el('span', '', 'what the lab refuses to invent')),
        el('p', 'prose',
          'A frame without a calibrated homography or a credible track ships as a gap, and the viewer ',
          'shows the gap. The ball is marked modelled whenever SAM 3 could not see it, and the sphere ',
          'says so. A null renders as an em dash — never NaN, never a guessed zero.'),
        el('div', 'rule'),
        kv('missing frame', '—', 'a gap stays a gap'),
        kv('invisible ball', 'modelled, labelled', 'never silently interpolated as truth'),
        kv('broadcast footage', 'not redistributed', 'only derived geometry and sub-second webp strips ship'),
      ),
    ),
  );

  // ------------------------------------------------------------- pipeline
  const stageCols = 'grid-template-columns: 44px minmax(0, 1fr) minmax(0, 2.2fr);';
  const stage = (n, name, what) => {
    const row = el('div', 'tr', el('b', '', n), el('span', '', name), el('span', 'd', what));
    row.style.cssText = stageCols;
    return row;
  };
  root.append(
    sect('the perception pipeline', 'sam 3 + sam 3d body → frozen game states'),
    el('section', 'panel',
      el('div', 'panel-h',
        el('span', '', 'pipeline/NN_*.py — restartable, per half / per moment'),
        el('span', 'chiprow', chip('mac studio · m3 ultra', 'dim'), chip('mps bfloat16', 'dim'))),
      stage('00', 'fetch', 'SoccerNet labels + match video (private research use)'),
      stage('01', 'windows', 'Labels-v2 action spotting → shot / goal windows, ±9 s'),
      stage('02', 'frames', 'ffmpeg at 12.5 fps into local work/ — never committed'),
      stage('03', 'boxes + tracks', 'provided Mask R-CNN boxes, else RetinaNet + greedy-IoU tracker'),
      stage('04', 'calibration', 'per-frame homography → foot points in pitch metres; camera cuts trimmed'),
      stage('05', 'sam 3 masks', 'box-prompted tracking, kit-color team split, webp overlay strips'),
      stage('06', 'sam 3d body', 'MHR-70 poses for the kicker and nearest bodies over the kick window'),
      stage('07', 'ball', 'SAM 3 text-prompt “ball”; invisible spans modelled from the kernel flight fit'),
      stage('08', 'export', 'moment JSONs + match.json into store/ — all the web app ever reads'),
    ),
  );

  // ------------------------------------------------------------- kernel provenance
  const vendCols = 'grid-template-columns: minmax(0, 1fr) minmax(0, 2.6fr);';
  const vend = (file, role) => {
    const row = el('div', 'tr', el('span', 'name', file), el('span', 'd', role));
    row.style.cssText = vendCols;
    return row;
  };
  root.append(
    sect('kernel provenance', 'vendored 2026-08-14 · zero local edits'),
    el('section', 'panel',
      el('div', 'panel-h',
        el('span', '', 'src/kernel/ — from kinesis-alpha web/src/sim'),
        chip('one ballistic truth', 'accent')),
      el('p', 'prose',
        'The family rule: ballistic truth lives in one place. Two integrators that disagree are two ',
        'different games, so this repo vendors the kernel verbatim. Any future edit must be recorded ',
        'in PROVENANCE.md and considered for upstreaming instead.'),
      vend('aiming.js', 'ball model, launch solver, scoring patch, dispersion'),
      vend('rules.js', 'the Laws of the Game, pitch dimensions'),
      vend('engine.js', 'deterministic match engine — 1/60 fixed step, seeded PRNG'),
      vend('physics.js', 'Rapier world: ball, kinematic players, goal frames'),
      vend('net.js', 'soft goal net — 22×8 lattice, 386 nodes, 1470 springs'),
      vend('pieces.js', 'the chess-piece player meshes — GK king, DF rook, MF knight/bishop, FW queen'),
      vend('pitch.js', 'FIFA pitch markings as 12 cm ribbons'),
      vend('aimviz.js', 'the original az/el scoring patch visual, kept as reference'),
      vend('selftest.js', 'the engine’s own 134 checks — run in ./dlab selftest'),
      vend('core/theme.js', 'the family palette bridged into three.js'),
    ),
  );

  mountEl.appendChild(root);
  return () => { root.remove(); };
}
