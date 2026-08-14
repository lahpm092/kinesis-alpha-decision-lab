#!/usr/bin/env python3
"""Extract each window's frames: ffmpeg -> work/frames/<id>/f%04d.jpg.

Every window from work/windows.json becomes a directory of 12.5 fps JPEGs cut
from that half's broadcast file ({half}_720p.mkv by default, --res 224p to
fall back to the small mirror copy), plus a meta.json:

    {id, half, t0, fps: 12.5, n, w, h, kickFrame, tS}

t0 is the window start clamped to the video (so frame f sits at video time
t0 + f/12.5, f zero-based; file f%04d.jpg is frame f+1). kickFrame is the
frame index of the annotated event — downstream stages (05/06/08) treat it as
the kick. -ss goes BEFORE -i for fast seeking; -q:v 2 keeps JPEG quality
high enough for SAM.

Frames stay in work/ and are never committed (see .gitignore).

Usage:
    pipeline/.venv/bin/python pipeline/02_frames.py [--res 720p|224p]
        [--moment ID ...] [--force]
Idempotent: a window with an existing meta.json is skipped unless --force.
"""
import argparse
import subprocess
import sys

from common import (WORK, FPS, half_video, load_windows, select_windows,
                    save_json, should_skip, ffprobe_wh, ffprobe_duration)


def extract(win, res, force):
    wid = win["id"]
    out_dir = WORK / "frames" / wid
    meta_path = out_dir / "meta.json"
    print(f"{wid}:")
    if should_skip(meta_path, force, "frames"):
        return True

    video = half_video(win["half"], res)
    if not video.exists():
        print(f"  MISSING video {video}\n"
              f"  run pipeline/00_fetch_match.py --res {res} first")
        return False

    t0 = max(0.0, win["t0"])
    t1 = win["t1"]
    dur = ffprobe_duration(video)
    if dur is not None:
        t1 = min(t1, dur)
    if t1 - t0 < 2.0:
        print(f"  window [{win['t0']:.1f}, {win['t1']:.1f}] barely intersects "
              f"the video (duration {dur}) — skipping")
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("f*.jpg"):
        old.unlink()
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{t0:.3f}", "-i", str(video), "-t", f"{t1 - t0:.3f}",
           "-vf", f"fps={FPS}", "-q:v", "2", str(out_dir / "f%04d.jpg")]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"  ffmpeg failed (exit {r.returncode}): {' '.join(cmd)}")
        return False

    frames = sorted(out_dir.glob("f*.jpg"))
    if not frames:
        print("  ffmpeg produced no frames — check the video file")
        return False
    w, h = ffprobe_wh(frames[0])
    kick = round((win["tS"] - t0) * FPS)
    meta = {"id": wid, "half": win["half"], "t0": round(t0, 3), "fps": FPS,
            "n": len(frames), "w": w, "h": h,
            "kickFrame": max(0, min(len(frames) - 1, kick)),
            "tS": win["tS"], "res": res}
    save_json(meta_path, meta)
    print(f"  {len(frames)} frames @ {w}x{h}, kickFrame {meta['kickFrame']}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="720p", choices=["720p", "224p"],
                    help="which broadcast copy to cut (224p = fallback)")
    ap.add_argument("--moment", action="append", default=[],
                    help="only these window ids (repeatable)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    windows = select_windows(load_windows(), args.moment)
    ok = sum(extract(w, args.res, args.force) for w in windows)
    print(f"frames: {ok}/{len(windows)} windows ready")
    return 0 if ok == len(windows) else 1


if __name__ == "__main__":
    sys.exit(main())
