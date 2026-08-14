# Provenance — what is vendored, what is new

The family rule: ballistic truth lives in ONE place. `kinesis-alpha`
(github.com/lahpm092/kinesis-alpha) owns the ball model, the Laws, the match
engine and the soft net; this repo VENDORS those modules verbatim rather
than re-deriving them, because two integrators that disagree are two
different games.

Vendored from kinesis-alpha `web/src/sim/` and `web/src/core/`
(copied 2026-08-14, source commit: see kinesis-alpha main):

| file | role | local edits |
|---|---|---|
| kernel/aiming.js  | ball model, launch solver, scoring patch, dispersion | none |
| kernel/rules.js   | Laws of the Game, pitch dimensions | none |
| kernel/engine.js  | deterministic match engine (1/60, seeded PRNG) | none |
| kernel/physics.js | Rapier world: ball, kinematic players, goal frames | none |
| kernel/net.js     | soft goal net — 22×8 lattice, 386 nodes, 1470 springs | none |
| kernel/pieces.js  | chess-piece player meshes | none |
| kernel/pitch.js   | FIFA pitch markings as 12 cm ribbons | none |
| kernel/aimviz.js  | the original az/el scoring patch visual (reference) | none |
| kernel/selftest.js| the engine's own 134 checks — run in `dlab selftest` | none |
| core/theme.js     | the family palette bridged into three.js | none |

Any future edit to a vendored file MUST be recorded in this table with the
reason, and considered for upstreaming to kinesis-alpha instead.

New in this repo (the decision layer): `src/geodesic/` (icosphere
instrument, race-scored kick field, vMF), `src/spherevis/`, `src/match/`,
`src/lab/`, `pipeline/`, and the docs. The physics choice was re-examined
against jolt-physics 1.1.0 (native soft-body cloth, evaluated 2026-08-14)
and the family's Rapier spring-lattice net was kept: it is genuinely soft,
measured (0.28 m bulge on a 27 m/s shot, settles in 0.92 s), already
coupled to the engine's single-ball handover, and one physics engine fewer.

Data provenance: SoccerNet labels (action spotting, Mask R-CNN boxes,
camera calibration) are the official free distribution. Match video is
obtained for private research; the official route is the SoccerNet NDA
(https://forms.gle/HH7xhMEVgd3Zcy3i7). No footage or frames are committed
or redistributed — only derived geometry, each field tagged
measured / derived / modelled exactly as the family does.
