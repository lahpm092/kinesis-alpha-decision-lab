# Decision Lab perception pipeline

Reads one broadcast match (El Clásico 2016-04-02) into frozen game states:
video → windows → frames → tracks → pitch metres → masks/teams → poses →
ball → `store/moments/*.json`. Every stage is standalone, idempotent
(skip-if-output-exists, `--force` to redo), and restartable per moment
(`--moment <id>`, repeatable).

## Stages

| stage | runs on | in → out | needs |
|---|---|---|---|
| `00_fetch_match.py` | mini | SoccerNet labels + video → `data/soccernet/…` | `.venv` (SoccerNet, huggingface_hub) |
| `01_windows.py` | mini | `Labels-v2.json` → `work/windows.json` (Goal/Shots/Penalty ± 9 s, merged) | stdlib |
| `02_frames.py` | mini | video → `work/frames/<id>/f%04d.jpg` + `meta.json` (12.5 fps, `-q:v 2`) | ffmpeg |
| `03_track.py` | mini (or studio) | frames → `work/tracks/<id>.json` (RetinaNet if torch present, else the SoccerNet Mask R-CNN boxes; greedy-IoU tracker) | numpy; torch optional |
| `04_calib.py` | mini | `{half}_field_calib_ccbv.json` + tracks → `work/world/<id>.json`, `work/calib/<id>.json` (pitch metres, velocities, camera-cut gaps) | numpy |
| `05_sam3_masks.py` | **studio** | frames+tracks → `work/teams/<id>.json` + `work/media/<id>/*.webp` (SAM 3 masks, kit-colour team split, portrait, silhouette strips) | torch/MPS, transformers, cv2 |
| `06_sam3d.py` | **studio** | frames+tracks(+ball) → `work/poses/<id>.json` (SAM 3D Body, 3 protagonists, middle 6 s, drop-don't-guess gates) | torch/MPS, sam-3d-body |
| `07_ball.py` | **studio** | frames → `work/ball/<id>.json` (SAM 3 video 'ball', 48-frame chunks, IoU-stitched) | torch/MPS, transformers |
| `08_export.py` | mini | everything → `store/moments/<id>.json`, `store/media/<id>/`, `store/match.json` (flight fit, attack goal, honest provenance) | numpy |
| `09_pull.py` | mini | `--push` inputs up / pull `{teams,poses,ball,media}` back / `--export` | rsync, ssh key |

Shared constants (`REPO`, `DATA`, `GAME`, …) live in `pipeline/common.py`.
Studio stages have **no repo dependency**: they take `--root` (default `.`)
and expect `work/` and `models/` under it.

## On the mini (orchestrator)

```sh
PY=pipeline/.venv/bin/python          # needs: pip install numpy
$PY pipeline/00_fetch_match.py --res 720p
$PY pipeline/01_windows.py            # prints the window table
$PY pipeline/02_frames.py
$PY pipeline/03_track.py              # falls back to maskrcnn boxes w/o torch
$PY pipeline/04_calib.py              # probes the ccbv format, fails loudly
$PY pipeline/09_pull.py --push        # frames/tracks/windows + 05-07 → studio
# … run the studio stages (below) …
$PY pipeline/09_pull.py --export      # teams/poses/ball/media back, then 08
```

## On the studio (luis@mac-studio, M3 Ultra)

```sh
ssh -i ~/.ssh/id_ed25519_mac_studio_simulations luis@mac-studio
cd ~/kinesis                          # models/{sam3-hf,sam-3d-body,-src}
./venv/bin/python 05_sam3_masks.py
./venv/bin/python 06_sam3d.py         # --tids 3,7,12 to override the pick
./venv/bin/python 07_ball.py
```

(The three scripts land in `~/kinesis/` via `09_pull.py --push`.)

## Honesty invariants

- Frames without a calibrated homography or through a camera cut export as
  gaps (empty players, null ball) — never interpolated.
- The ball is `derived` only where SAM 3 saw it and the homography grounds
  it; the 1.2 s after the kick is a fitted kernel flight and is labelled
  `modelled`; anything else is null.
- Pose frames failing the conf/bone-length/jump gates are dropped, not
  guessed (null joints, `ok: false` upstream).
- The pitch +x convention (Real Madrid's half-2 attacking goal) is an
  assumption recorded in every output; 08 re-derives each moment's attacked
  goal from the ball trajectory when it can, and says which method it used.
- No broadcast frames leave `work/`; only mask cutouts/silhouettes (webp)
  and derived geometry reach `store/`.
