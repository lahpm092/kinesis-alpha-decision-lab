#!/usr/bin/env python3
"""Fetch the match the Decision Lab studies, and everything known about it.

One broadcast game, both halves:

    spain_laliga/2015-2016/2016-04-02 - 21-30 Barcelona 1 - 2 Real Madrid

El Clasico at Camp Nou. Three goals, a red card, an 85th-minute winner —
a match whose decisive moments are exactly the geometry this lab measures.

Two sources, used honestly:
  * LABELS come from the official SoccerNet distribution (no NDA needed —
    action spotting Labels-v2.json, per-frame Mask R-CNN player boxes, and
    per-frame camera calibration for both halves).
  * VIDEO (.mkv, 25 fps) is pulled from the public community mirror
    `tartotarto/soccernet-500-videos` on HuggingFace for private research
    use. The clean copy is the official one: fill the SoccerNet NDA at
    https://forms.gle/HH7xhMEVgd3Zcy3i7 and re-download with the password.
    Nothing from the footage is redistributed by this repo; the video and
    all frames stay out of git (see .gitignore) and only derived geometry
    (positions, poses, fields) is committed.

Usage:
    pipeline/.venv/bin/python pipeline/00_fetch_match.py [--res 224p|720p|both]
                                                         [--skip-video]
Idempotent: existing files are kept.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "soccernet"
GAME = "spain_laliga/2015-2016/2016-04-02 - 21-30 Barcelona 1 - 2 Real Madrid"
MIRROR = "tartotarto/soccernet-500-videos"
LABEL_FILES = [
    "Labels-v2.json",
    "1_player_boundingbox_maskrcnn.json",
    "2_player_boundingbox_maskrcnn.json",
    "1_field_calib_ccbv.json",
    "2_field_calib_ccbv.json",
]


def fetch_labels():
    from SoccerNet.Downloader import SoccerNetDownloader
    have = [f for f in LABEL_FILES if (DATA / GAME / f).exists()]
    want = [f for f in LABEL_FILES if f not in have]
    if not want:
        print("labels: all present")
        return
    print(f"labels: fetching {want}")
    d = SoccerNetDownloader(LocalDirectory=str(DATA))
    d.downloadGame(GAME, files=want)
    for f in want:
        p = DATA / GAME / f
        print(f"  {f}: {'ok, %d bytes' % p.stat().st_size if p.exists() else 'MISSING'}")


def fetch_video(res):
    from huggingface_hub import snapshot_download
    tags = ["224p", "720p"] if res == "both" else [res]
    want = []
    for half in (1, 2):
        for tag in tags:
            name = f"{half}_{tag}.mkv"
            if not (DATA / GAME / name).exists():
                want.append(f"{GAME}/{name}")
    if not want:
        print(f"video: all present for {tags}")
        return
    print(f"video: fetching {want}")
    snapshot_download(repo_id=MIRROR, repo_type="dataset",
                      allow_patterns=want, local_dir=str(DATA))
    for w in want:
        p = DATA / w
        print(f"  {p.name}: "
              f"{'ok, %.0f MB' % (p.stat().st_size / 1e6) if p.exists() else 'MISSING'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="224p", choices=["224p", "720p", "both"])
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    fetch_labels()
    if not args.skip_video:
        fetch_video(args.res)
    print("fetch: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
