# The geometry of the kick — theory notes

Every question this repo answers reduces to one object: the **kick-angle
sphere** — the unit sphere of directions in which a player can strike the
ball. A kick is a point on that sphere (direction) plus a speed and a spin.
The lab colors the sphere by *what happens if you kick there*, and the
"sweet spot" is a region of that coloring, bounded by geodesics.

## 1. Ball flight

State: position **p**, velocity **v**, angular velocity **ω** (rad/s).
Forces on a 0.43 kg, r = 0.11 m ball in air (ρ = 1.225 kg/m³, A = πr²):

- gravity: (0, −mg, 0)
- drag: F_d = −½ ρ C_d A |v| **v**, with C_d(|v|) crossing the drag crisis
  (~0.45 below ≈ 12 m/s, ~0.25 above; smooth blend)
- Magnus: F_m = ½ ρ C_l A |v|² (ω̂ × v̂), with C_l a function of the spin
  parameter S = r|ω| / |v| (empirical fit, Goff–Carré family)

Integrated with RK4 at 240 Hz. Spin decays slowly (τ ≈ 10 s); bounces use a
restitution + friction model (sim only). One implementation in TypeScript
serves both the browser (live) and the precompute CLI (node) so the
real-match analysis and the simulator can never disagree; golden trajectory
tests pin the numbers.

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
