# KINESIS ALPHA · Decision Lab — architecture

The third member of the KINESIS ALPHA family. The performance lab prices the
player; the simulator plays the match; **the decision lab measures the kick
that was not taken**. One broadcast match (El Clásico, 2016-04-02,
Barcelona 1–2 Real Madrid) is read by SAM 3 + SAM 3D Body into frozen game
states, and every state is interrogated by one geometry: the sphere of
directions a kicker can strike, scored by a race between the ball and
twenty-one runners.

Same visual language as the family (coal / bone / amber darkroom, serif
numerals against tracked mono labels, 1 px rules, zero radius, honest
provenance everywhere), different question.

## Layout

    pipeline/    python — reads the match (video → tracks → pitch coords → poses)
    web/         Vite + three.js + Rapier app (the lab itself)
      src/kernel/    VENDORED from kinesis-alpha web/src/sim — see PROVENANCE.md.
                     Ballistic truth (aiming.js), Laws (rules.js), match engine
                     (engine.js), Rapier world + soft net (physics.js, net.js),
                     chess pieces (pieces.js), pitch ribbons (pitch.js).
                     NEVER edited except recorded in PROVENANCE.md.
      src/geodesic/  NEW — the icosphere instrument (icosphere.js) and the
                     race-scored kick field (kickfield.js). Pure math, no DOM.
      src/spherevis/ NEW — three.js rendering of a kick field on a low-poly
                     transparent sphere: score faces, geodesic sweet-spot
                     rings, ideal-vector marker, vMF accuracy halo.
      src/match/     NEW — loads store/ moments, replays them in 3D.
      src/lab/       NEW — the sandbox: engine + pieces + net + placement
                     editor + attribute sliders.
      src/core/      theme.js (vendored), ui/format helpers.
    store/       committed derived artifacts (JSON geometry; small webp media)
    data/        NOT committed: match video + labels (see .gitignore)
    work/        NOT committed: intermediates
    docs/        THEORY.md (the math), PROVENANCE.md, RESULTS.md

## Contracts

### The kick field (src/geodesic/kickfield.js — already written, selftested)

```js
kickField(sphere, {
  from: [x, y], players: [{id, team:'A'|'B', p:[x,y], v:[vx,vy],
                           vmax, accel, reach, up, gk}],
  kickerTeam: 'A', speed, aLat?, goal?: {x, y, halfWidth, height},
  mode?: 'auto'|'shot'|'pass', receiverId?,
}) → {
  score: Float32Array(nV),        // 0..1 per icosphere vertex
  outcome: Int8Array(nV),         // 0 nothing, 1 pass, 2 shot
  receiver: Int16Array(nV),       // index into players, -1 if none
  claimant: Int16Array(nV),       // who touches the ball first
  best: {dir:[x,y,z], value, outcome, receiver} | null,   // sub-grid refined
}
```

`icosphere(3)` (642 verts / 1280 faces) is the working grid; its `areas` are
quadrature weights; `isoContours(sphere, field.score, level)` returns closed
geodesic polylines; `vmfWeights/vmfIntegrate` turn a player's `aimSigma`
(kernel) into a success probability. The engine consumes the same field the
sphere displays.

### The sphere visual (src/spherevis/spherevis.js)

```js
createKickSphere({radius = 2.6, subdiv = 3}) → {
  group,                          // THREE.Group, centred on the kicker
  update(field, {facing?, sigma?, level? = 0.7}),   // recolor + rebuild rings
  dispose(),
}
```

Rendering rules (family law): faces colored by score on the amber ramp
`rgba(255,180,84, 0.05 + 0.55·score)` — pass lobes amber, shot lobes shift
to sienna `#C25E32`; additive blending, depthWrite off, both sides;
`level`-set geodesic ring as a bone-white polyline; ideal vector = amber
line + small octahedron tip; facing→ideal great arc dashed bone; vMF halo =
second, slightly larger sphere colored by `vmfWeights` around the current
aim, opacity ≤ 0.20. Nulls draw nothing — no field, no sphere.

### The moment file (store/moments/<id>.json)

One decisive window of the real match, pitch frame (x 0..105, y 0..68,
attacked goal recorded per moment):

```json
{ "id": "h2-8512-goal-away",
  "source": {"half": 2, "kickoffS": 3072.0, "t0": 5090.0, "t1": 5108.0,
             "fps": 12.5, "video": "2_720p.mkv"},
  "event": {"label": "Goal", "team": "away", "gameTime": "2 - 85:12"},
  "pitch": {"length": 105, "width": 68},
  "attack": {"team": "B", "goal": {"x": 105, "y": 34,
             "halfWidth": 3.66, "height": 2.44}},
  "teams": {"A": {"name": "Barcelona", "kit": "#A50044"},
            "B": {"name": "Real Madrid", "kit": "#EFE4CB"}},
  "frames": [{"t": 0.0, "ball": [x, y, z] | null,
              "players": [{"id": 3, "team": "A", "gk": false,
                           "p": [x, y], "v": [vx, vy], "pose": null | int}]}],
  "poses":  [{"player": 3, "t0": 4.2, "fps": 12.5,
              "joints": [[[x,y,z]...70 per frame] ...]}],
  "kick":   {"frame": 55, "kicker": 9, "speedEst": 27.5},
  "provenance": {"positions": "derived", "velocities": "derived",
                 "ball": "modelled", "poses": "measured",
                 "notes": ["..."]}}
```

`store/match.json` indexes the moments with labels/thumbnails. The web app
NEVER needs the video; everything it draws comes from store/.

### Pipeline stages (pipeline/NN_*.py, restartable, --half/--moment args)

00 fetch (written) · 01 windows: Labels-v2.json → shot/goal windows ±9 s ·
02 frames: ffmpeg 12.5 fps JPEG into work/ · 03 boxes+tracks: provided
Mask R-CNN boxes where per-frame, else RetinaNet (torchvision) + the
perf-lab greedy-IoU tracker · 04 calib: field_calib_ccbv.json → per-frame
homography → foot points to pitch metres, Savitzky-Golay smoothing,
velocities; camera cuts detected and windows trimmed to the main camera ·
05 sam3 masks: per-frame box-prompted Sam3TrackerModel (bfloat16 MPS,
identity = prompted box) → kit-color team split (Barcelona dark red-blue vs
Madrid white) + webp overlay strips for the viewer · 06 sam3d: SAM 3D Body
(MHR-70) on the kicker & nearest bodies over the kick window · 07 ball:
SAM 3 video text-prompt "ball" on the window; where invisible, modelled
from the kick event + kernel flight fit and LABELLED modelled ·
08 export: moment JSONs + match.json.

Heavy stages run on `luis@mac-studio` (M3 Ultra, 96 GB, models in
~/kinesis/models, venv in ~/kinesis/venv); the mini orchestrates over ssh
(key `~/.ssh/id_ed25519_mac_studio_simulations`).

### The sandbox (src/lab/)

kernel/engine.js runs the Laws with SimPlayer ceilings; pieces are the
family's chess set (GK king, DF rook, MF knight/bishop, FW queen). The lab
adds: a PLACEMENT editor (pause → drag pieces, per-piece sliders for
accuracy → aim_sigma, vmax, accel, decel), the live kick sphere on the ball
carrier (recomputed ≤ 5 Hz, kernel-identical arithmetic), and the honest
twist: when an AI piece kicks, it SAMPLES its own vMF — the halo you see is
the distribution it draws from. Net = kernel net.js soft lattice (386
nodes, 1470 springs) in Rapier; a goal both bulges and counts.

## Serving

`web/` is a standard Vite app (`pnpm dev` → 5174). `./dlab` mirrors the
family launchers: `dlab dev`, `dlab build`, `dlab selftest`, `dlab fetch`,
`dlab pipeline <stage>`. Store JSONs are static assets under `web/public/store`
(symlinked from store/ so pipeline output appears without copying).

## What this repo refuses to do

No invented positions: a frame without a calibrated homography or a
credible track ships as a gap, and the viewer shows the gap. The ball is
`modelled` whenever SAM 3 could not see it, and the sphere says so. Nothing
from the broadcast footage is redistributed: video and frames stay local;
only derived geometry and sub-second webp overlay strips are committed.
