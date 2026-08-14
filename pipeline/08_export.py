#!/usr/bin/env python3
"""Fuse everything into the committed store: moments + match index.

work/{windows,frames,tracks,world,teams,poses,ball,calib} ->
store/moments/<id>.json (EXACTLY the moment schema in docs/ARCHITECTURE.md)
+ store/media/<id>/ (webp cutouts/strips from 05) + store/match.json (the
real index, fixture: false — any fixture entries are left out).

Honesty rules, per field:
  * positions/velocities are `derived` (measured boxes through a measured
    calibration; smoothing and finite differences are derivation);
  * the ball is `derived` where a SAM 3 sighting is projected through the
    ground-plane homography (rolling ball, z = 0.11 m), `modelled` where the
    1.2 s after the kick is filled by fitting the kernel-style flight
    (projectile + linear drag 0.31 s^-1) to the image track — and null
    where neither is defensible;
  * poses are `measured` (SAM 3D Body, cleaned by dropping, never guessing);
  * the attacked goal is derived from the ball's own trajectory at the kick
    when possible, else from 04's declared orientation convention — the
    method used is recorded in provenance.notes, and the goal is stored
    explicitly per moment either way.

Team A = Barcelona (home), team B = Real Madrid (away); the tid -> A/B
mapping comes from work/teams (05's kit-colour split). Players whose track
never got a team are DROPPED from the export (counted in notes) — inventing
a kit colour would be inventing data.

Usage:
    pipeline/.venv/bin/python pipeline/08_export.py [--moment ID ...]
        [--force]
Idempotent: existing store/moments/<id>.json are kept unless --force;
store/match.json is rebuilt every run from the real moments present.
"""
import argparse
import shutil
import sys

from common import (REPO, WORK, STORE, FPS, PITCH_LENGTH, PITCH_WIDTH,
                    load_json, save_json, load_windows, select_windows)

try:
    import numpy as np
except ImportError:
    sys.exit("numpy is required: pipeline/.venv/bin/pip install numpy")

BALL_Z = 0.11               # kernel ball radius: a rolling ball's centre
DRAG_K = 0.31               # s^-1, kernel linear drag
GRAV = 9.81
FLIGHT_S = 1.2
FLIGHT_N = int(round(FLIGHT_S * FPS))     # 15 frames
FIT_MIN_OBS = 4
FIT_MAX_ERR = 25.0          # px at 1280 wide, scaled by actual width
GOAL = {"halfWidth": 3.66, "height": 2.44}
TEAMS = {"A": {"name": "Barcelona", "kit": "#A50044"},
         "B": {"name": "Real Madrid", "kit": "#EFE4CB"}}
MATCH = {"name": "Barcelona 1–2 Real Madrid",
         "competition": "La Liga · El Clásico",
         "date": "2016-04-02", "venue": "Camp Nou"}
DT = 1.0 / FPS


# ------------------------------------------------------------- ball helpers

def project_ground(Hp2i, u, v, P=None, z=BALL_Z):
    """Image pixel -> pitch metres via the ground-plane homography.

    A rolling ball's centre sits z m above the plane the homography maps, so
    its ray hits z = 0 slightly beyond the truth. When the full camera P is
    available (and its axis convention is z-up so the camera height is
    positive) the parallax is corrected exactly by shrinking the ground
    point toward the camera's footprint by (Cz − z)/Cz."""
    Hinv = np.linalg.inv(np.array(Hp2i, dtype=float))
    q = Hinv @ np.array([u, v, 1.0])
    if abs(q[2]) < 1e-9:
        return None
    x, y = q[:2] / q[2]
    if P is not None:
        try:
            M = np.array(P, dtype=float)
            C = -np.linalg.inv(M[:, :3]) @ M[:, 3]
            if 2.0 < C[2] < 200.0:
                s = (C[2] - z) / C[2]
                x = C[0] + (x - C[0]) * s
                y = C[1] + (y - C[1]) * s
        except np.linalg.LinAlgError:
            pass
    if not (-8 < x < PITCH_LENGTH + 8 and -8 < y < PITCH_WIDTH + 8):
        return None
    return float(x), float(y)


def flight_pos(p0, v0, t, k=DRAG_K):
    """Kernel-style flight: dv/dt = g − k·v (linear drag), analytic."""
    vt = np.array([0.0, 0.0, -GRAV / k])
    return p0 + vt * t + (v0 - vt) * (1.0 - np.exp(-k * t)) / k


def project_P(P, X):
    """(N,3) pitch-corner points -> (N,2) pixels through a 3x4 camera."""
    Xh = np.hstack([X, np.ones((len(X), 1))])
    q = (P @ Xh.T).T
    return q[:, :2] / q[:, 2:3]


def fit_flight(p0, obs, w):
    """Fit v0 of the drag flight to image observations.
    obs: list of (t_since_kick, u, v, P 3x4). Returns (v0, err) or None."""
    if len(obs) < FIT_MIN_OBS:
        return None
    ts = np.array([o[0] for o in obs])
    uv = np.array([[o[1], o[2]] for o in obs])
    Ps = [np.array(o[3], dtype=float) for o in obs]

    def mean_err(V0, zsign):
        # V0: (M,3). Returns (M,) mean pixel error over the observations.
        errs = np.zeros(len(V0))
        for i, t in enumerate(ts):
            X = flight_pos(p0[None, :], V0, t)          # (M,3)
            Xz = X.copy()
            Xz[:, 2] *= zsign
            pr = project_P(Ps[i], Xz)
            errs += np.linalg.norm(pr - uv[i], axis=1)
        return errs / len(ts)

    def residuals(v0, zsign):
        r = np.empty(2 * len(ts))
        for i, t in enumerate(ts):
            X = flight_pos(p0, v0, t).copy()
            X[2] *= zsign
            r[2 * i:2 * i + 2] = project_P(Ps[i], X[None])[0] - uv[i]
        return r

    def lm_refine(v0, zsign, iters=60):
        # Levenberg-Marquardt on the reprojection residuals — the error
        # valley is long and correlated (speed vs azimuth toward the
        # camera), so axis-aligned search stalls; LM does not.
        lam, cost = 1e-2, None
        r = residuals(v0, zsign)
        cost = float(r @ r)
        for _ in range(iters):
            J = np.empty((len(r), 3))
            for a in range(3):
                d = np.zeros(3)
                d[a] = 1e-3
                J[:, a] = (residuals(v0 + d, zsign) - r) / 1e-3
            g = J.T @ r
            for _ in range(8):
                try:
                    dv = -np.linalg.solve(J.T @ J + lam * np.eye(3), g)
                except np.linalg.LinAlgError:
                    return v0
                cand = v0 + dv
                rc = residuals(cand, zsign)
                cc = float(rc @ rc)
                if cc < cost:
                    v0, r, cost = cand, rc, cc
                    lam = max(lam / 3.0, 1e-7)
                    break
                lam *= 10.0
            else:
                break
            if np.linalg.norm(dv) < 1e-5:
                break
        return v0

    speeds = np.arange(6.0, 40.1, 2.0)
    azs = np.radians(np.arange(0.0, 360.0, 10.0))
    els = np.radians(np.arange(0.0, 48.1, 6.0))
    S, A, E = np.meshgrid(speeds, azs, els, indexing="ij")
    V0 = np.stack([(S * np.cos(E) * np.cos(A)).ravel(),
                   (S * np.cos(E) * np.sin(A)).ravel(),
                   (S * np.sin(E)).ravel()], axis=1)
    best = None
    # the calibration's vertical-axis sign is unconfirmed (see 04): try
    # both, refine both, keep whichever reprojects better
    for zsign in (1.0, -1.0):
        errs = mean_err(V0, zsign)
        v0 = lm_refine(V0[int(np.argmin(errs))].copy(), zsign)
        err = float(mean_err(v0[None, :], zsign)[0])
        if best is None or err < best[1]:
            best = (v0, err, zsign)
    v0, err, zsign = best
    if err > FIT_MAX_ERR * (w / 1280.0):
        return None
    return v0, err


def build_ball(meta, ball, calib, p0_fallback, kf):
    """Per-frame [x,y,z]|None, plus bookkeeping for kick/attack/provenance."""
    n = meta["n"]
    out = [None] * n
    n_seen = n_ground = 0
    cframes = calib["frames"] if calib else []
    Hs = {c["f"]: c["Hp2i"] for c in cframes if c.get("Hp2i") and not c["gap"]}
    Ps = {c["f"]: c["P"] for c in cframes if c.get("P") and not c["gap"]}
    xy = {}
    if ball:
        for fr in ball["frames"]:
            if fr["xy"] is not None:
                xy[fr["f"]] = fr["xy"]
                n_seen += 1
    # the ball AT the kick frame is still grounded (being struck); flight
    # modelling starts one frame later
    flight_range = set(range(kf + 1, min(n, kf + FLIGHT_N + 1)))
    for f, (u, v) in xy.items():
        if f in flight_range or f not in Hs:
            continue
        p = project_ground(Hs[f], u, v, Ps.get(f))
        if p:
            out[f] = [round(p[0], 3), round(p[1], 3), BALL_Z]
            n_ground += 1

    # launch point: last grounded ball just before the kick, else the
    # featured player's feet (portrait track), else no fit at all
    p0 = None
    for f in range(kf, max(-1, kf - 7), -1):
        if out[f] is not None:
            p0 = np.array([out[f][0], out[f][1], BALL_Z])
            break
    if p0 is None and p0_fallback is not None:
        p0 = np.array([p0_fallback[0], p0_fallback[1], BALL_Z])

    fit = None
    if p0 is not None:
        obs = [((f - kf) * DT, xy[f][0], xy[f][1], Ps[f])
               for f in sorted(flight_range) if f in xy and f in Ps]
        fit = fit_flight(p0, obs, meta["w"])
    n_flight = 0
    if fit is not None:
        v0, err = fit
        for f in flight_range:
            p = flight_pos(p0, v0, (f - kf) * DT)
            if p[2] < 0:
                break
            out[f] = [round(float(p[0]), 3), round(float(p[1]), 3),
                      round(float(p[2]), 3)]
            n_flight += 1
    return out, {"seen": n_seen, "ground": n_ground, "flight": n_flight,
                 "fit": None if fit is None else
                 {"v0": [round(float(x), 2) for x in fit[0]],
                  "errPx": round(fit[1], 1)},
                 "p0": None if p0 is None else [round(float(x), 2)
                                                for x in p0]}


# ----------------------------------------------------------------- assembly

def attack_direction(ball_frames, ball_info, kf, n):
    """+1 (toward x=105) / -1 / None from the ball's own kick trajectory."""
    if ball_info["fit"] is not None:
        vx = ball_info["fit"]["v0"][0]
        if abs(vx) > 1.0:
            return (1 if vx > 0 else -1), "flight fit v0"
    # grounded displacement over the second after the kick
    pts = [(f, ball_frames[f]) for f in range(kf, min(n, kf + 14))
           if ball_frames[f] is not None]
    if len(pts) >= 2:
        dx = pts[-1][1][0] - pts[0][1][0]
        if abs(dx) > 1.0:
            return (1 if dx > 0 else -1), "grounded ball displacement"
    return None, None


def export_moment(win, force):
    wid = win["id"]
    out_path = STORE / "moments" / f"{wid}.json"
    print(f"{wid}:")
    if out_path.exists() and not force:
        print("  moment: exists, skip (--force to redo)")
        return True

    meta_p = WORK / "frames" / wid / "meta.json"
    world_p = WORK / "world" / f"{wid}.json"
    teams_p = WORK / "teams" / f"{wid}.json"
    for p, stage in ((meta_p, "02 on the mini"), (world_p, "04 on the mini"),
                     (teams_p, "05 on the studio + 09_pull")):
        if not p.exists():
            print(f"  MISSING {p} — run {stage} first")
            return False
    meta = load_json(meta_p)
    world = load_json(world_p)
    teams = load_json(teams_p)
    poses_p = WORK / "poses" / f"{wid}.json"
    ball_p = WORK / "ball" / f"{wid}.json"
    calib_p = WORK / "calib" / f"{wid}.json"
    poses_in = load_json(poses_p) if poses_p.exists() else []
    ball_in = load_json(ball_p) if ball_p.exists() else None
    calib = load_json(calib_p) if calib_p.exists() else None
    if not poses_p.exists():
        print("  note: no poses yet (06/09 not run) — exporting without")
    if ball_in is None:
        print("  note: no ball track yet (07/09 not run) — ball will be null")

    notes = [world["orientation"]["convention"]] \
        if world.get("orientation") else []
    tid_team = teams.get("tids", {})
    kf = meta["kickFrame"]
    n = meta["n"]

    # ------- poses first, so frames can point into them
    poses_out, pose_index = [], {}
    for e in poses_in:
        pose_index[e["tid"]] = len(poses_out)
        poses_out.append({"player": e["tid"], "t0": e["t0"], "fps": e["fps"],
                          "joints": e["joints"]})

    # ------- frames
    dropped_no_team = set()
    null_v = 0
    frames_out = []
    for fr in world["frames"]:
        players = []
        for p in fr["players"]:
            info = tid_team.get(str(p["tid"]))
            if info is None:
                dropped_no_team.add(p["tid"])
                continue
            v = p["v"]
            if v is None:
                v = [0.0, 0.0]
                null_v += 1
            players.append({
                "id": p["tid"], "team": info["team"],
                "gk": bool(info.get("gk")),
                "p": p["p"], "v": v,
                "pose": pose_index.get(p["tid"]),
            })
        frames_out.append({"t": fr["t"], "gap": fr["gap"],
                           "ball": None, "players": players})

    # launch-point fallback for the flight fit: the portrait track's pitch
    # position at the kick frame (the featured body when the ball is unseen)
    p0_fallback = None
    ptid = teams.get("portrait_tid")
    kick_t = round(kf / FPS, 3)
    kick_fr = next((fr for fr in frames_out
                    if abs(fr["t"] - kick_t) < DT / 2), None)
    if ptid is not None and kick_fr:
        for q in kick_fr["players"]:
            if q["id"] == ptid:
                p0_fallback = q["p"]
                break

    # ------- ball + flight
    ball_frames, ball_info = build_ball(meta, ball_in, calib,
                                        p0_fallback, kf)
    for f, fr in enumerate(frames_out):
        fr["ball"] = ball_frames[f] if f < len(ball_frames) else None
    # The schema's frame is {t, ball, players}: gaps are expressed honestly
    # as empty player lists (04 projected nothing through a cut) with the
    # ball present only where the modelled flight covers them; the count
    # goes into provenance.notes.
    n_gap = sum(1 for fr in frames_out if fr.pop("gap", False))

    # ------- kick
    kicker = None
    ball_at_kick = ball_frames[kf] if kf < len(ball_frames) else None
    if kick_fr and kick_fr["players"]:
        if ball_at_kick is not None:
            bp = np.array(ball_at_kick[:2])
            kicker = min(kick_fr["players"],
                         key=lambda q: np.linalg.norm(np.array(q["p"]) - bp)
                         )["id"]
            kicker_how = "nearest track to the ball at the kick frame"
        elif teams.get("portrait_tid") is not None and \
                any(q["id"] == teams["portrait_tid"]
                    for q in kick_fr["players"]):
            kicker = teams["portrait_tid"]
            kicker_how = "largest box at the kick frame (no ball position)"
    if kicker is None:
        kicker_how = "undetermined — no ball and no usable kick-frame track"
    speed_est = None
    if ball_info["fit"] is not None:
        speed_est = round(float(np.linalg.norm(ball_info["fit"]["v0"])), 1)

    # ------- attack goal, derived from the ball or from the convention
    ev_team = "B" if win["team"] == "away" else "A"
    direction, how = attack_direction(ball_frames, ball_info, kf, n)
    if direction is None:
        # 04's declared convention: +x is the goal RM (B) attacks in half 2
        direction = 1 if (ev_team == "B") == (win["half"] == 2) else -1
        how = "orientation convention (UNVERIFIED assumption, see 04)"
    goal_x = PITCH_LENGTH if direction > 0 else 0.0
    attack = {"team": ev_team,
              "goal": {"x": goal_x, "y": PITCH_WIDTH / 2, **GOAL}}

    # ------- provenance, honest per field
    if ball_info["seen"] == 0:
        ball_prov = "none"
    elif ball_info["flight"] > ball_info["ground"] * 0.67:
        ball_prov = "modelled"
    else:
        ball_prov = "derived"
    notes += [
        f"calibration: {world['orientation']['calibFormat']}"
        if world.get("orientation") else "calibration format: see 04 output",
        f"{n_gap}/{n} frames are camera-cut/uncalibrated gaps "
        f"(empty players, null ball — nothing invented)",
        f"team split: kit colour 2-means in Lab (05); "
        f"{len(dropped_no_team)} track(s) without a team assignment dropped",
        f"velocities: central differences of MA(5)-smoothed positions; "
        f"{null_v} single-sample velocities exported as [0,0]",
        f"ball: {ball_info['seen']} SAM sightings, {ball_info['ground']} "
        f"projected grounded (z={BALL_Z}), {ball_info['flight']} modelled "
        f"flight frames"
        + (f" (fit err {ball_info['fit']['errPx']} px)"
           if ball_info["fit"] else " (flight fit not possible -> null)"),
        f"attack goal via {how}",
        f"kicker: {kicker_how}",
    ]
    if poses_out:
        notes.append("poses: SAM 3D Body (MHR-70), root-centred mm; null "
                     "joint frames were dropped by the conf/bone/jump gates")
    if any(v.get("gk") is None for v in tid_team.values()):
        notes.append("gk not separable from kit colours in 05 — all gk "
                     "flags false, none guessed")

    moment = {
        "id": wid,
        "source": {"half": win["half"], "kickoffS": win["kickoffS"],
                   "t0": meta["t0"],
                   "t1": round(meta["t0"] + (n - 1) / FPS, 3),
                   "fps": FPS, "video": f"{win['half']}_720p.mkv"},
        "event": {"label": win["label"], "team": win["team"],
                  "gameTime": win["gameTime"]},
        "pitch": {"length": PITCH_LENGTH, "width": PITCH_WIDTH},
        "attack": attack,
        "teams": TEAMS,
        "frames": frames_out,
        "poses": poses_out,
        "kick": {"frame": kf, "kicker": kicker, "speedEst": speed_est},
        "provenance": {
            "positions": "derived",
            "velocities": "derived",
            "ball": ball_prov,
            "poses": "measured" if poses_out else "none",
            "notes": notes,
        },
    }
    save_json(out_path, moment, compact=True)

    media_src = WORK / "media" / wid
    if media_src.exists():
        media_dst = STORE / "media" / wid
        media_dst.mkdir(parents=True, exist_ok=True)
        for f in media_src.glob("*.webp"):
            shutil.copy2(f, media_dst / f.name)
        print(f"  media: {len(list(media_src.glob('*.webp')))} webp -> "
              f"{media_dst.relative_to(REPO)}")
    print(f"  ball {ball_prov}, poses {len(poses_out)}, kicker {kicker}, "
          f"goal x={goal_x} ({how})")
    return True


def build_match_index(windows):
    moments = []
    for win in windows:
        p = STORE / "moments" / f"{win['id']}.json"
        if not p.exists():
            continue
        m = load_json(p)
        kicker = m["kick"]["kicker"]
        k_team = None
        if kicker is not None:
            for fr in m["frames"]:
                for q in fr["players"]:
                    if q["id"] == kicker:
                        k_team = q["team"]
                        break
                if k_team:
                    break
        entry = {
            "id": m["id"], "file": f"moments/{m['id']}.json",
            "event": m["event"], "kicker": kicker,
            "kickerTeam": k_team or m["attack"]["team"],
            "frames": len(m["frames"]),
            "durationS": round(m["source"]["t1"] - m["source"]["t0"], 3),
            "provenance": {k: m["provenance"][k]
                           for k in ("positions", "velocities", "ball",
                                     "poses")},
        }
        if (STORE / "media" / m["id"] / "portrait.webp").exists():
            entry["media"] = {"portrait": f"media/{m['id']}/portrait.webp"}
        moments.append(entry)
    save_json(STORE / "match.json", {
        "fixture": False,
        "generated": "pipeline/08_export.py",
        "game": load_json(WORK / "windows.json")["game"],
        "match": MATCH,
        "teams": TEAMS,
        "moments": moments,
    })
    print(f"match.json: {len(moments)} real moments indexed "
          f"(fixture entries left out)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment", action="append", default=[])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    all_windows = load_windows()
    windows = select_windows(all_windows, args.moment)
    ok = sum(export_moment(w, args.force) for w in windows)
    build_match_index(all_windows)
    print(f"export: {ok}/{len(windows)} moments in store/")
    return 0 if ok == len(windows) else 1


if __name__ == "__main__":
    sys.exit(main())
