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
import shutil
import subprocess
import sys

from common import (WORK, FPS, half_video, load_windows, select_windows,
                    save_json, should_skip, ffprobe_wh, ffprobe_duration)


def cv2_extract(video, t0, t1, out_dir):
    """The no-ffmpeg lane (the Studio has no CLT): OpenCV seek + stride.

    The broadcast runs 25 fps; keeping every 2nd frame is exactly 12.5.
    Returns the number of frames written, or 0 on failure.
    """
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return 0
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(native / FPS))
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
    n = 0
    budget = int((t1 - t0) * native) + 2
    for i in range(budget):
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride:
            continue
        n += 1
        cv2.imwrite(str(out_dir / f"f{n:04d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    cap.release()
    return n


def cv2_wh(jpg):
    import cv2
    im = cv2.imread(str(jpg))
    return (im.shape[1], im.shape[0]) if im is not None else (None, None)


def cv2_duration(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    d = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()
    return d or None


def extract(win, res, force, engine="auto"):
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

    if engine == "auto":
        engine = "ffmpeg" if shutil.which("ffmpeg") else "cv2"

    t0 = max(0.0, win["t0"])
    t1 = win["t1"]
    dur = ffprobe_duration(video) if engine == "ffmpeg" else cv2_duration(video)
    if dur is not None:
        t1 = min(t1, dur)
    if t1 - t0 < 2.0:
        print(f"  window [{win['t0']:.1f}, {win['t1']:.1f}] barely intersects "
              f"the video (duration {dur}) — skipping")
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("f*.jpg"):
        old.unlink()
    if engine == "ffmpeg":
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{t0:.3f}", "-i", str(video), "-t", f"{t1 - t0:.3f}",
               "-vf", f"fps={FPS}", "-q:v", "2", str(out_dir / "f%04d.jpg")]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"  ffmpeg failed (exit {r.returncode}): {' '.join(cmd)}")
            return False
    else:
        n = cv2_extract(video, t0, t1, out_dir)
        if not n:
            print("  cv2 could not open or read the video")
            return False

    frames = sorted(out_dir.glob("f*.jpg"))
    if not frames:
        print("  no frames produced — check the video file")
        return False
    w, h = ffprobe_wh(frames[0]) if engine == "ffmpeg" else cv2_wh(frames[0])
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
    ap.add_argument("--engine", default="auto", choices=["auto", "ffmpeg", "cv2"],
                    help="cv2 = no-ffmpeg lane (the Studio)")
    args = ap.parse_args()

    windows = select_windows(load_windows(), args.moment)
    ok = sum(extract(w, args.res, args.force, args.engine) for w in windows)
    print(f"frames: {ok}/{len(windows)} windows ready")
    return 0 if ok == len(windows) else 1


if __name__ == "__main__":
    sys.exit(main())
