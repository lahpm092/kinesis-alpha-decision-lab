#!/usr/bin/env python3
"""Shared constants and helpers for the Decision Lab pipeline (mini side).

The one true game path lives here; every numbered stage on the Mac mini
imports REPO / DATA / GAME from this module. Studio-side stages (05, 06, 07)
deliberately do NOT import it — they run detached on luis@mac-studio with
cwd=~/kinesis, relative paths and a --root arg only, so they carry their own
tiny copies of what they need.

Nothing here imports numpy / cv2 / torch: stages that need those import them
themselves and fail with a clear message when absent.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "soccernet"
GAME = "spain_laliga/2015-2016/2016-04-02 - 21-30 Barcelona 1 - 2 Real Madrid"
WORK = REPO / "work"
STORE = REPO / "store"

GAME_DIR = DATA / GAME

LABEL_FILES = [
    "Labels-v2.json",
    "1_player_boundingbox_maskrcnn.json",
    "2_player_boundingbox_maskrcnn.json",
    "1_field_calib_ccbv.json",
    "2_field_calib_ccbv.json",
]

FPS = 12.5              # working frame rate of every extracted window
VIDEO_FPS = 25.0        # native broadcast frame rate
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

# Studio (heavy) machine — used by 09_pull.py and documented in README.md.
STUDIO_HOST = "luis@mac-studio"
STUDIO_KEY = Path.home() / ".ssh" / "id_ed25519_mac_studio_simulations"
STUDIO_ROOT = "kinesis"          # relative to the studio $HOME


def half_video(half, res="720p"):
    """Path to one half's broadcast file, e.g. data/.../2_720p.mkv."""
    return GAME_DIR / f"{half}_{res}.mkv"


def boxes_file(half):
    return GAME_DIR / f"{half}_player_boundingbox_maskrcnn.json"


def calib_file(half):
    return GAME_DIR / f"{half}_field_calib_ccbv.json"


def load_json(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"MISSING: {path}\n"
                 f"  (is the SoccerNet download finished? run "
                 f"pipeline/00_fetch_match.py, or the upstream stage first)")
    with open(path) as fh:
        return json.load(fh)


def save_json(path, obj, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        if compact:
            json.dump(obj, fh, separators=(",", ":"))
        else:
            json.dump(obj, fh, indent=1)
    print(f"  wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")


def load_windows():
    """The window list produced by 01_windows.py (fails clearly if absent)."""
    return load_json(WORK / "windows.json")["windows"]


def select_windows(windows, moment_ids):
    """Filter windows by --moment ids; error on unknown ids."""
    if not moment_ids:
        return windows
    known = {w["id"]: w for w in windows}
    missing = [m for m in moment_ids if m not in known]
    if missing:
        sys.exit(f"unknown moment id(s): {missing}\n  known: {sorted(known)}")
    return [known[m] for m in moment_ids]


def should_skip(path, force, what):
    """Idempotency: True if `path` already exists and --force was not given."""
    if Path(path).exists() and not force:
        print(f"  {what}: exists, skip (--force to redo)")
        return True
    return False


def ffprobe_wh(path):
    """(width, height) of the first video stream, via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def ffprobe_duration(path):
    """Duration in seconds of a media file, or None if it cannot be probed."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
        return float(out)
    except Exception:
        return None


def summarize(obj, depth=0, max_depth=4, max_items=4):
    """A short, printable sketch of a JSON structure — the probe helper.

    Used by the tolerant parsers in 03 and 04 to show what the first entry of
    an unknown file actually looks like before (or instead of) parsing it.
    """
    pad = "  " * depth
    if depth >= max_depth:
        return pad + "..."
    if isinstance(obj, dict):
        lines = [pad + f"dict({len(obj)} keys)"]
        for k in list(obj)[:max_items]:
            lines.append(pad + f"  {k!r}:")
            lines.append(summarize(obj[k], depth + 2, max_depth, max_items))
        if len(obj) > max_items:
            lines.append(pad + f"  ... +{len(obj) - max_items} more keys")
        return "\n".join(lines)
    if isinstance(obj, list):
        head = pad + f"list(len={len(obj)})"
        if not obj:
            return head
        return head + "\n" + summarize(obj[0], depth + 1, max_depth, max_items)
    return pad + f"{type(obj).__name__}: {str(obj)[:80]}"
