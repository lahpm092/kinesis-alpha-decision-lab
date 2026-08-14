# The geometry of the kick — theory notes

Every question this repo answers reduces to one object: the **kick-angle
sphere** — the unit sphere of directions in which a player can strike the
ball. A kick is a point on that sphere (direction) plus a speed and a spin.
The lab colors the sphere by *what happens if you kick there*, and the
"sweet spot" is a region of that coloring, bounded by geodesics.

## 1. Ball flight

The flight model is NOT re-derived here: `kernel/aiming.js`, vendored from
kinesis-alpha, is the family's single source of ballistic truth — gravity,
an air-drag stand-in whose constant was fitted so a 25 m/s shot decelerates
at ~8 m/s² (what ½ρC_dAv² gives a size-5 ball post-drag-crisis), a lateral
Magnus acceleration bridged to real spin by k = 1.1·10⁻³ N/(rad·m/s²·s⁻¹),
a bounce (e = 0.34, grass grab 0.58) and a roll (2.9 m/s²). Its constants
were fitted against 23 measured flights from real footage
(kinesis-alpha `pipeline/stage06b_ballistics.py`), which is a stronger
warrant than quoting wind-tunnel Cd curves — though the quoted literature
(Goff & Carré 2009/2010; Bray & Kerwin 2003: Cd 0.25–0.30, Cl 0.23–0.29 for
spinning free kicks; Asai/Hong wind-tunnel drag-crisis data) brackets the
same numbers. One implementation serves the browser live and any offline
precompute, so the real-match analysis and the simulator can never
disagree; the kernel's own 134-check selftest pins it.

## 2. Scoring a direction

Fix the kicker at the ball, choose kick speed s and spin ω (player
attributes). Every direction d̂ on an **icosphere grid** (the low-poly
sphere is not a rendering choice — its vertices are the quadrature grid)
yields a trajectory T(d̂). Score it:

### Shot on goal
T must cross the goal plane inside the mouth (frame hits count as misses).
Score combines, over the whole flight corridor:

- **keeper margin**: distance between the ball's goal-plane crossing point
  and the keeper's *reachable set* at crossing time (keeper dive model:
  position + max dive reach as a function of time-to-cross) — maximize;
- **corridor separation**: for each opposing player, the closest approach
  between the ball's path and the player's *time-expanded* position (the
  player moves toward the corridor at their max speed from kick time; a
  defender 2 m from the path with 0.3 s to react is worse than one 4 m away
  with 1.2 s). The score takes the minimum such margin — the corridor is
  only as safe as its tightest defender.

### Pass to a teammate
The receiver is not where they are — they are where they will be. For
candidate receiver R with velocity **v_R** and accel/decel bounds, the aim
solves the **intercept problem**: find flight time t such that the ball's
arrival point matches a point R can reach at t (lead the runner; the
curved trajectory's *time of flight*, not straight-line distance, sets the
lead). Score = arrival feasibility for R minus interception risk: for each
opponent, the time margin between the ball reaching each point of its path
and that opponent reaching the same point at full sprint. The named target
is the **closest teammate to the ball's landing zone** — even if an
opponent would intersect first, the geometry is still computed and the
interception shows up as the risk term, exactly as specified.

## 3. Sweet spots, geodesics, probability

The scored sphere is a scalar field f: S² → [0,1] sampled at icosphere
vertices. On it:

- the **ideal vector** is argmax f;
- the **sweet spot** is the superlevel set {f ≥ α·max f}; its boundary is
  drawn as a closed **geodesic contour** on the sphere, and a great-circle
  **geodesic arc** connects the player's facing direction to the ideal
  vector (the turn they must make);
- a player with finite accuracy does not kick a point — they kick a
  **von Mises–Fisher distribution** centred on their aim, κ derived from
  the accuracy attribute (κ → ∞: pro; κ small: pub league). The
  **success probability** of an aimed kick is the vMF-weighted integral of
  the outcome field over the sphere — computed on the same icosphere grid,
  displayed as a glowing halo whose spread *is* the player's inaccuracy.

So: the transparent low-poly sphere is the domain, the geodesic ring is the
sweet spot boundary, the bright point is the ideal vector, and the halo is
what this particular player's foot can actually deliver of it.

## 4. Two sources, one geometry

- **Real match (SoccerNet)**: perception (SAM 3 masks → tracks → pitch
  homography → world positions + velocities; SAM 3D Body poses on key
  windows) feeds frozen game states into the same engine; the viewer
  replays the match with the sphere on the ball carrier.
- **Simulator (chess football)**: pieces with accuracy / max speed /
  accel / decel play under the Laws (kickoff, out of play → throw-in /
  corner / goal kick, offside, goals, halves); the same engine colors the
  sphere live, and the AI pieces *sample from their own vMF* when they
  kick — so what you see (distribution) is what they do (draw).
