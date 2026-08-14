#!/usr/bin/env python3
"""Ground the tracks: camera calibration -> pitch metres -> velocities.

Reads data/.../{half}_field_calib_ccbv.json — whose EXACT format is not
documented — with a tolerant parser:

  * a probe prints the first entry's observed structure before anything else;
  * per-frame 3x3 homographies are accepted (flat 9 or 3x3, any of the keys
    homography/h/H/homography_matrix, direction and world frame discovered by
    testing which hypothesis projects the pitch template into the image);
  * CCBV/sn-calibration camera parameter dicts are accepted (pan_degrees,
    tilt_degrees, roll_degrees, position_meters, x/y_focal_length,
    principal_point — the SoccerNet camera convention: world origin at pitch
    centre, x along the 105 m length, y along the 68 m width, z up for the
    ground plane; R = Rz(roll)·Rx(tilt)·Rz(pan) as in sn-calibration's
    Camera class, projection u ~ K·R·(X − C)). ASSUMPTION documented here:
    if the file's numbers do not fit either shape the stage FAILS LOUDLY,
    printing the observed structure — it never silently produces garbage.

Pitch frame convention (stored in every output): x in [0, 105], y in [0, 68],
origin at a corner, derived from the calibration's centred frame by
x = x_c + 52.5, y = y_c + 34. +x is DECLARED to be the goal Real Madrid
attacks in half 2; that is an assumption about the raw calibration axes until
checked against footage — --flip-x / --flip-y mirror the world if the check
fails, and 08_export.py additionally derives each moment's attacked goal from
the ball's own kick trajectory.

Per window frame (12.5 fps -> 25 fps calib index): image->pitch homography,
each track's foot point ((x1+x2)/2, y2) projected to metres, positions
smoothed (moving average, window 5), velocities by central differences.
Camera cuts (image-centre pitch point jumping > --cut-jump m/frame, calib
confidence below --min-conf, or a missing/degenerate entry) mark the frame
gap: true — the viewer shows the gap, nothing is invented.

Outputs:
    work/world/<id>.json  {fps, orientation, frames: [{t, gap,
                           players: [{tid, p:[x,y], v:[vx,vy]|null}]}]}
    work/calib/<id>.json  per-frame Hp2i (pitch->image), P (3x4, full camera
                          when available — 08 needs it for the ball flight),
                          conf, gap — 08_export.py consumes this.

Usage:
    pipeline/.venv/bin/python pipeline/04_calib.py [--moment ID ...]
        [--calib-fps 25] [--min-conf 0.5] [--cut-jump 12] [--flip-x]
        [--flip-y] [--force]
"""
import argparse
import json
import sys

from common import (WORK, FPS, PITCH_LENGTH, PITCH_WIDTH, calib_file,
                    half_video, load_json, save_json, summarize)

try:
    import numpy as np
except ImportError:
    sys.exit("numpy is required: pipeline/.venv/bin/pip install numpy")

SMOOTH_WIN = 5
MARGIN_M = 8.0        # foot points beyond pitch+margin are dropped
DT = 1.0 / FPS

# pitch template test points, corner frame (metres)
TEMPLATE = np.array([
    [52.5, 34], [0, 0], [105, 0], [0, 68], [105, 68],
    [11, 34], [94, 34], [52.5, 0], [52.5, 68],
    [0, 34 - 20.16], [0, 34 + 20.16], [105, 34 - 20.16], [105, 34 + 20.16],
], dtype=float)

SHIFT = np.array([[1, 0, -52.5], [0, 1, -34.0], [0, 0, 1]], dtype=float)


# ------------------------------------------------------------ calib loading

def find_collection(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        keys = list(obj)
        if keys and all(k.split(".")[0].lstrip("0").isdigit() or
                        k.split(".")[0] == "0" for k in keys[:50]):
            return obj
        best = None
        for v in obj.values():
            if isinstance(v, (list, dict)) and len(v) > 100:
                if best is None or len(v) > len(best):
                    best = v
        if best is not None:
            return find_collection(best)
    return None


def probe(half, data, coll):
    print(f"  calib probe ({half}_field_calib_ccbv.json) — "
          f"first entry structure:")
    if isinstance(coll, list) and coll:
        print(summarize(coll[0]))
    elif isinstance(coll, dict) and coll:
        k = next(iter(coll))
        print(f"  [key {k!r}]")
        print(summarize(coll[k]))
    else:
        print(summarize(data))


def entry_conf(entry):
    if isinstance(entry, list):
        entry = entry[0] if entry else None
    if isinstance(entry, dict):
        for k in ("confidence", "conf", "score"):
            v = entry.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        cam = entry.get("camera") or entry.get("parameters")
        if isinstance(cam, dict):
            return entry_conf(cam)
    return None


def camera_dict(entry):
    """Find an sn-calibration-style camera parameter dict inside the entry."""
    if not isinstance(entry, dict):
        return None
    if "pan_degrees" in entry and "position_meters" in entry:
        return entry
    for k in ("camera", "parameters", "calibration", "cam_params"):
        v = entry.get(k)
        if isinstance(v, dict) and "pan_degrees" in v:
            return v
    return None


def camera_to_KRC(cam):
    """sn-calibration convention (see module docstring)."""
    xf = float(cam.get("x_focal_length", cam.get("xfocal_length", 0)))
    yf = float(cam.get("y_focal_length", cam.get("yfocal_length", xf)))
    cx, cy = map(float, cam.get("principal_point", [0, 0]))
    K = np.array([[xf, 0, cx], [0, yf, cy], [0, 0, 1]], dtype=float)
    pan = np.radians(float(cam["pan_degrees"]))
    tilt = np.radians(float(cam["tilt_degrees"]))
    roll = np.radians(float(cam.get("roll_degrees", 0.0)))
    sp, cp = np.sin(pan), np.cos(pan)
    st, ct = np.sin(tilt), np.cos(tilt)
    sr, cr = np.sin(roll), np.cos(roll)
    R = np.array([
        [-sp * sr * ct + cp * cr,  sp * cr + sr * cp * ct,  sr * st],
        [-sp * cr * ct - sr * cp, -sp * sr + cp * cr * ct,  cr * st],
        [sp * st,                 -st * cp,                  ct],
    ], dtype=float)
    C = np.array(cam["position_meters"], dtype=float)
    return K, R, C


def camera_to_HP(cam):
    """(H pitch-corner->image, P 3x4 corner-frame z-up) from camera params."""
    K, R, C = camera_to_KRC(cam)
    P_sn = K @ R @ np.hstack([np.eye(3), -C[:, None]])   # sn centred frame
    T = np.eye(4)
    T[0, 3], T[1, 3] = -52.5, -34.0                       # corner -> centred
    P = P_sn @ T
    H = P[:, [0, 1, 3]]                                    # ground z = 0
    return H, P


def entry_matrix(entry):
    """A raw 3x3 matrix hiding in the entry, or None."""
    # the real ccbv wraps each frame's dict in a single-element list
    if isinstance(entry, list):
        entry = entry[0] if entry else None
    m = entry
    if isinstance(entry, dict):
        for k in ("homography", "h", "H", "homography_matrix", "matrix"):
            if k in entry:
                m = entry[k]
                break
        else:
            return None
    a = np.array(m, dtype=float).ravel()
    if a.size != 9 or not np.all(np.isfinite(a)):
        return None
    return a.reshape(3, 3)


def plaus_score(H, w, h):
    """Fraction of pitch template points a corner->image H puts near frame."""
    pts = np.hstack([TEMPLATE, np.ones((len(TEMPLATE), 1))])
    q = (H @ pts.T).T
    if np.any(np.abs(q[:, 2]) < 1e-9):
        return 0.0, None
    uv = q[:, :2] / q[:, 2:3]
    if not np.all(np.isfinite(uv)):
        return 0.0, None
    inside = np.mean((uv[:, 0] > -w) & (uv[:, 0] < 2 * w) &
                     (uv[:, 1] > -h) & (uv[:, 1] < 2 * h))
    spread = uv.max(0) - uv.min(0)
    if spread[0] < 0.1 * w or spread[1] < 0.05 * h:
        return 0.0, None
    return float(inside), uv


def resolve_matrix_format(samples, w, h):
    """Which (invert?, world-frame, scale) hypothesis makes raw matrices
    behave like corner-pitch->image? Returns converter or None."""
    hypos = []
    for inv in (False, True):
        for frame in ("centred", "corner"):
            for norm in (False, True):
                hypos.append((inv, frame, norm))
    scores = {}
    for hy in hypos:
        inv, frame, norm = hy
        tot = 0.0
        for M in samples:
            Hc = np.linalg.inv(M) if inv else M
            if norm:
                Hc = np.diag([w, h, 1.0]).astype(float) @ Hc
            if frame == "centred":
                Hc = Hc @ SHIFT
            s, _ = plaus_score(Hc, w, h)
            tot += s
        scores[hy] = tot / max(1, len(samples))
    best = max(scores, key=scores.get)
    if scores[best] < 0.7:
        return None, scores
    inv, frame, norm = best

    def convert(M):
        Hc = np.linalg.inv(M) if inv else M
        if norm:
            Hc = np.diag([w, h, 1.0]).astype(float) @ Hc
        if frame == "centred":
            Hc = Hc @ SHIFT
        return Hc
    desc = (f"raw 3x3 treated as {'image->pitch' if inv else 'pitch->image'}"
            f", {frame} world frame, "
            f"{'normalized' if norm else 'pixel'} image coords "
            f"(hypothesis score {scores[best]:.2f})")
    return (convert, desc), scores


class CalibHalf:
    """Tolerant access to one half's calibration, indexed by 25 fps frame."""

    def __init__(self, half, path, calib_fps, w, h):
        self.half = half
        data = load_json(path)
        coll = find_collection(data)
        probe(half, data, coll)
        if not coll:
            sys.exit(f"FORMAT MISMATCH in {path.name}: no per-frame "
                     f"collection found. Observed structure:\n"
                     f"{summarize(data)}")
        self.dict_keyed = isinstance(coll, dict)
        if self.dict_keyed:
            self.lookup = {int(k.split(".")[0]): v for k, v in coll.items()}
            idx = sorted(self.lookup)
            self.base = idx[0]
            self.step = min((b - a for a, b in zip(idx, idx[1:])),
                            default=1) or 1
            self.n = len(idx)
            samples_raw = [self.lookup[i] for i in idx[:: max(1, len(idx) // 7)]]
        else:
            self.coll = coll
            self.n = len(coll)
            samples_raw = coll[:: max(1, len(coll) // 7)]

        # native rate: trust --calib-fps unless the video duration says no
        self.fps = calib_fps
        dur = None
        for res in ("720p", "224p"):
            v = half_video(half, res)
            if v.exists():
                from common import ffprobe_duration
                dur = ffprobe_duration(v)
                break
        if dur and not self.dict_keyed:
            implied = self.n / dur
            if abs(implied - calib_fps) / calib_fps > 0.10:
                print(f"  NOTE: {self.n} entries over {dur:.0f} s implies "
                      f"{implied:.2f} fps; using that instead of {calib_fps}")
                self.fps = implied
        print(f"  {self.n} calib entries, rate {self.fps:.2f} fps")

        # decide once how entries become (H, P, conf)
        sample = next((s for s in samples_raw if s is not None), None)
        if camera_dict(sample) is not None:
            self.mode = "camera"
            self.desc = ("sn-calibration camera parameters "
                         "(pan/tilt/roll, position_meters, focal lengths)")
            # sanity: the sample must project the pitch into the image
            Hs, _ = camera_to_HP(camera_dict(sample))
            s, _ = plaus_score(Hs, w, h)
            if s < 0.6:
                sys.exit(
                    f"CAMERA-PARAM SANITY FAILED for {path.name}: assumed "
                    f"sn-calibration convention projects the pitch template "
                    f"outside the image (score {s:.2f}). First entry:\n"
                    f"{summarize(sample)}")
        else:
            mats = [m for m in (entry_matrix(s) for s in samples_raw)
                    if m is not None]
            if not mats:
                sys.exit(
                    f"FORMAT MISMATCH in {path.name}: entries are neither "
                    f"camera-parameter dicts nor 3x3 homographies. First "
                    f"entry:\n{summarize(sample)}")
            got, scores = resolve_matrix_format(mats, w, h)
            if got is None:
                lines = "\n".join(f"    {k}: {v:.2f}"
                                  for k, v in sorted(scores.items(),
                                                     key=lambda kv: -kv[1]))
                sys.exit(
                    f"HOMOGRAPHY DIRECTION UNRESOLVED for {path.name}: no "
                    f"(invert, frame, scale) hypothesis projects the pitch "
                    f"template into the image. Scores:\n{lines}\n"
                    f"First entry:\n{summarize(sample)}")
            self.convert, self.desc = got
            self.mode = "matrix"
        print(f"  format: {self.desc}")

    def raw(self, vframe):
        if self.dict_keyed:
            k = self.base + round((vframe - self.base) / self.step) * self.step
            return self.lookup.get(int(k))
        i = round(vframe / 25.0 * self.fps)
        return self.coll[i] if 0 <= i < self.n else None

    def at(self, vframe):
        """(H corner-pitch->image, P 3x4 or None, conf or None) or None."""
        e = self.raw(vframe)
        if e is None:
            return None
        conf = entry_conf(e)
        if self.mode == "camera":
            cam = camera_dict(e)
            if cam is None:
                return None
            try:
                H, P = camera_to_HP(cam)
            except (KeyError, ValueError):
                return None
            return H, P, conf
        M = entry_matrix(e)
        if M is None:
            return None
        return self.convert(M), None, conf


# --------------------------------------------------------------- per window

def flip_matrices(flip_x, flip_y):
    """World-side flip: outputs are in the flipped frame, so H/P must first
    map flipped coords back to the raw calibration frame."""
    F3 = np.eye(3)
    F4 = np.eye(4)
    if flip_x:
        F3[0, 0], F3[0, 2] = -1, PITCH_LENGTH
        F4[0, 0], F4[0, 3] = -1, PITCH_LENGTH
    if flip_y:
        F3[1, 1], F3[1, 2] = -1, PITCH_WIDTH
        F4[1, 1], F4[1, 3] = -1, PITCH_WIDTH
    return F3, F4


def smooth_and_diff(samples):
    """samples: list of (f, x, y) with consecutive f. Returns
    {f: (p, v_or_None)} — moving average window 5, central differences."""
    fs = [s[0] for s in samples]
    P = np.array([[s[1], s[2]] for s in samples], dtype=float)
    n = len(P)
    S = np.empty_like(P)
    half_w = SMOOTH_WIN // 2
    for i in range(n):
        a, b = max(0, i - half_w), min(n, i + half_w + 1)
        S[i] = P[a:b].mean(axis=0)
    out = {}
    for i in range(n):
        if n == 1:
            v = None
        elif i == 0:
            v = (S[1] - S[0]) / DT
        elif i == n - 1:
            v = (S[-1] - S[-2]) / DT
        else:
            v = (S[i + 1] - S[i - 1]) / (2 * DT)
        out[fs[i]] = (S[i], None if v is None else v)
    return out


def run_window(win, calibs, args):
    wid = win["id"]
    world_path = WORK / "world" / f"{wid}.json"
    calib_path = WORK / "calib" / f"{wid}.json"
    print(f"{wid}:")
    if world_path.exists() and calib_path.exists() and not args.force:
        print("  world: exists, skip (--force to redo)")
        return True
    meta_p = WORK / "frames" / wid / "meta.json"
    tracks_p = WORK / "tracks" / f"{wid}.json"
    for p, stage in ((meta_p, "02_frames"), (tracks_p, "03_track")):
        if not p.exists():
            print(f"  MISSING {p} — run {stage}.py first")
            return False
    meta = load_json(meta_p)
    tracks = load_json(tracks_p)
    cal = calibs[win["half"]]
    F3, F4 = flip_matrices(args.flip_x, args.flip_y)
    w, h = meta["w"], meta["h"]
    centre = np.array([w / 2.0, h / 2.0, 1.0])

    boxes_by_f = {fr["f"]: (fr["boxes"], fr["ids"]) for fr in tracks["frames"]}
    n = meta["n"]
    per_frame = []          # (gap, Hp2i|None, P|None, conf)
    prev_pc = None
    for f in range(n):
        t = meta["t0"] + f / meta["fps"]
        got = cal.at(round(t * 25.0))
        gap, H, P, conf, pc = True, None, None, None, None
        if got is not None:
            H, P, conf = got
            H = H @ F3
            P = None if P is None else P @ F4
            try:
                Hinv = np.linalg.inv(H)
                q = Hinv @ centre
                if abs(q[2]) > 1e-9:
                    pc = q[:2] / q[2]
                    if np.all(np.isfinite(pc)) and np.all(np.abs(pc) < 500):
                        gap = False
            except np.linalg.LinAlgError:
                pass
            if conf is not None and conf < args.min_conf:
                gap = True
            if not gap and prev_pc is not None and \
                    np.linalg.norm(pc - prev_pc) > args.cut_jump:
                gap = True          # camera cut / hard pan discontinuity
        prev_pc = pc if pc is not None else prev_pc
        per_frame.append((gap, H, P, conf))

    # ------- foot points -> pitch, per tid
    raw = {}                        # tid -> list of (f, x, y)
    dropped = 0
    for f in range(n):
        gap, H, P, conf = per_frame[f]
        if gap:
            continue
        Hinv = np.linalg.inv(H)
        boxes, ids = boxes_by_f.get(f, ([], []))
        for box, tid in zip(boxes, ids):
            foot = np.array([(box[0] + box[2]) / 2.0, box[3], 1.0])
            q = Hinv @ foot
            if abs(q[2]) < 1e-9:
                continue
            x, y = q[:2] / q[2]
            if not (-MARGIN_M < x < PITCH_LENGTH + MARGIN_M and
                    -MARGIN_M < y < PITCH_WIDTH + MARGIN_M):
                dropped += 1
                continue
            raw.setdefault(tid, []).append((f, float(x), float(y)))

    # ------- smooth per contiguous run, velocities
    world = {f: [] for f in range(n)}
    for tid, samples in sorted(raw.items()):
        samples.sort()
        run = [samples[0]]
        runs = []
        for s in samples[1:]:
            if s[0] == run[-1][0] + 1:
                run.append(s)
            else:
                runs.append(run)
                run = [s]
        runs.append(run)
        for r in runs:
            for f, (p, v) in smooth_and_diff(r).items():
                world[f].append({
                    "tid": tid,
                    "p": [round(float(p[0]), 3), round(float(p[1]), 3)],
                    "v": None if v is None else
                        [round(float(v[0]), 3), round(float(v[1]), 3)],
                })

    n_gap = sum(1 for g, *_ in per_frame if g)
    orientation = {
        "convention": "x in [0,105], y in [0,68], origin corner; "
                      "x = calib_x + 52.5, y = calib_y + 34; +x is the goal "
                      "Real Madrid attacks in half 2 (ASSUMED from raw "
                      "calibration axes — 08 cross-checks via the kick "
                      "trajectory; --flip-x/--flip-y to correct)",
        "flipX": bool(args.flip_x), "flipY": bool(args.flip_y),
        "calibFormat": cal.desc,
    }
    save_json(world_path, {
        "id": wid, "fps": meta["fps"], "generated": "pipeline/04_calib.py",
        "orientation": orientation,
        "frames": [{"t": round(f / meta["fps"], 3),
                    "gap": per_frame[f][0],
                    "players": world[f]} for f in range(n)],
    }, compact=True)
    save_json(calib_path, {
        "id": wid, "w": w, "h": h, "fps": meta["fps"],
        "orientation": orientation,
        "frames": [{
            "f": f, "gap": g,
            "conf": None if c is None else round(c, 4),
            "Hp2i": None if H is None else
                [[round(float(v), 6) for v in row] for row in H],
            "P": None if P is None else
                [[round(float(v), 6) for v in row] for row in P],
        } for f, (g, H, P, c) in enumerate(per_frame)],
    }, compact=True)
    print(f"  {len(raw)} grounded tracks, {n_gap}/{n} gap frames, "
          f"{dropped} off-pitch foot points dropped")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment", action="append", default=[])
    ap.add_argument("--calib-fps", type=float, default=25.0,
                    help="native rate of the calib entries (default 25)")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--cut-jump", type=float, default=12.0,
                    help="metres the image-centre pitch point may move per "
                         "frame before it is called a cut")
    ap.add_argument("--flip-x", action="store_true")
    ap.add_argument("--flip-y", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from common import load_windows, select_windows
    windows = select_windows(load_windows(), args.moment)

    calibs = {}
    for half in sorted({w["half"] for w in windows}):
        meta_any = next((WORK / "frames" / w["id"] / "meta.json"
                         for w in windows if w["half"] == half
                         and (WORK / "frames" / w["id"] / "meta.json").exists()),
                        None)
        if meta_any is None:
            sys.exit(f"no extracted frames for half {half} — run 02 first")
        m = load_json(meta_any)
        print(f"half {half}:")
        calibs[half] = CalibHalf(half, calib_file(half), args.calib_fps,
                                 m["w"], m["h"])

    ok = sum(run_window(w, calibs, args) for w in windows)
    print(f"world: {ok}/{len(windows)} windows ready")
    return 0 if ok == len(windows) else 1


if __name__ == "__main__":
    sys.exit(main())
