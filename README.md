# KINESIS ALPHA · Decision Lab

The geometry of the kick. One real match — El Clásico, 2016-04-02,
**Barcelona 1–2 Real Madrid** — read by SAM 3 and SAM 3D Body into frozen
game states, and every state interrogated by one instrument: the **sphere of
directions** a player can strike the ball, scored by a race between the ball
and twenty-one runners.

This is the third member of the KINESIS ALPHA family. The
[performance lab](https://github.com/lahpm092/kinesis-alpha-performance-lab)
prices the player; the [simulator](https://github.com/lahpm092/kinesis-alpha)
plays the match; the decision lab measures **the kick that was not taken**.

![sandbox](docs/img/sandbox.png)

## The idea

A kicked ball is a path through time. Every player on the pitch is a runner
with a reaction delay, a current velocity, an acceleration limit and a top
speed. For each direction on a low-poly sphere around the ball carrier —
forwards, square, backwards, lofted, driven — the ball's flight is traced
through the family's measured ballistic model and each runner's
time-to-point is raced against the ball's own clock:

- a **shot** scores by the corridor's tightest defender margin and the
  keeper's reach at the crossing instant — "maximum separation from the
  players in the trajectory, maximum distance from the goalkeeper" made
  arithmetic;
- a **pass** scores where the intended receiver wins the race with the
  widest margin — so a runner is led automatically: their future positions
  win races their present position loses, and the ideal ball aims where
  they will be when it lands;
- the **sweet spot** is the superlevel set of that score, bounded by a
  geodesic ring on the sphere; the **ideal vector** is its refined argmax;
- a player's accuracy is a **von Mises–Fisher distribution** on the same
  sphere (κ from measured aim dispersion), so the probability a *particular
  foot* converts the sweet spot is an integral the icosphere computes — and
  in the sandbox, AI pieces *sample from their own halo* when they kick,
  then print the receipt.

## See it

```bash
git clone https://github.com/lahpm092/kinesis-alpha-decision-lab
cd kinesis-alpha-decision-lab/web && pnpm install
pnpm dev --host 127.0.0.1        # → http://127.0.0.1:5174
```

Three views:

| view | what it is |
|---|---|
| **Moments** | decisive windows of the real match replayed in 3D — chess pieces on the darkroom pitch, the sphere on the ball carrier, and the verdict: *the kick that was taken* vs *the kick the sphere wanted* |
| **Sandbox** | chess pieces playing under the Laws (kernel engine: offside, restarts, soft-lattice nets in Rapier). Setup mode: drag pieces, tune accuracy / top speed / acceleration / deceleration per piece; the sphere and its halo update live |
| **Method** | the race model, the instrument, and the honesty ledger — what is measured, derived, modelled, and refused |

`./dlab selftest` runs the whole battery (kernel 134 checks + geodesic +
sphere + lab + match suites).

## The pipeline

`pipeline/` reads the broadcast match: action labels select windows around
every shot; frames are tracked (RetinaNet + greedy IoU), calibrated to
pitch metres (per-frame camera calibration), segmented (SAM 3, box-prompted
— mask *k* is prompted box *k*), given 3D bodies (SAM 3D Body, MHR-70), and
exported as frozen game states the web app scores live. Heavy stages run on
an M3 Ultra Mac Studio over ssh; see `pipeline/README.md`.

Video is obtained for private research (the official route is the
[SoccerNet NDA](https://forms.gle/HH7xhMEVgd3Zcy3i7)); nothing from the
footage is committed or redistributed — only derived geometry, every field
tagged measured / derived / modelled. A gap stays a gap: frames without a
credible calibration or track ship as gaps and the viewer shows them.

## Kernel provenance

Ballistics, Laws, engine, physics, nets and pieces are **vendored verbatim**
from kinesis-alpha (`web/src/kernel/`, see `docs/PROVENANCE.md`) — the
family keeps one integrator so its games can never disagree. What is new
here is the instrument: `src/geodesic/` (icosphere quadrature, the race
field, vMF), `src/spherevis/`, the moment viewer, the sandbox, and the
pipeline.
