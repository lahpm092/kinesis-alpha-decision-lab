#!/usr/bin/env python3
"""Cut the match into decisive windows: Labels-v2.json -> work/windows.json.

Every action-spotting annotation whose label is one of

    Goal · Shots on target · Shots off target · Penalty

becomes an 18-second window centred on the event: t0 = t - 9 s, t1 = t + 9 s,
where t is the annotation's `position` (milliseconds into that half's video).
Overlapping windows in the same half are merged — the merged window keeps the
id of its highest-priority event (Goal > Penalty > Shots on target > Shots
off target, earliest first on ties) and lists every event it swallowed.

Window ids read like `h2-8512-goal-away`: half, game-clock mmss, label slug,
team. Also recorded per window:

    tS        — event time, seconds into the half video (position / 1000)
    kickoffS  — game-clock seconds at video t = 0 for that half
                (clock_s − tS; ≈ 0 / 2700 when the video starts at kickoff)

Usage:
    pipeline/.venv/bin/python pipeline/01_windows.py [--half 1|2] [--force]
Idempotent: work/windows.json is kept unless --force.
"""
import argparse
import sys

from common import GAME, GAME_DIR, WORK, FPS, load_json, save_json, should_skip

LABELS = ["Goal", "Shots on target", "Shots off target", "Penalty"]
PRIORITY = {"Goal": 0, "Penalty": 1, "Shots on target": 2, "Shots off target": 3}
PAD_S = 9.0


def parse_game_time(s):
    """'2 - 85:12' -> (half=2, clock_s=5112, mmss='8512')."""
    half_s, clock = s.split(" - ")
    mm, ss = clock.strip().split(":")
    return int(half_s), int(mm) * 60 + int(ss), f"{int(mm):02d}{int(ss):02d}"


def event_id(half, mmss, label, team):
    slug = label.lower().replace(" ", "-")
    return f"h{half}-{mmss}-{slug}-{team}"


def collect_events(labels_json, half_filter):
    anns = labels_json.get("annotations")
    if not isinstance(anns, list):
        sys.exit(f"Labels-v2.json: expected top-level 'annotations' list, "
                 f"got keys {list(labels_json)[:8]}")
    events = []
    for a in anns:
        label = a.get("label")
        if label not in LABELS:
            continue
        try:
            half, clock_s, mmss = parse_game_time(a["gameTime"])
            t_s = int(a["position"]) / 1000.0
        except (KeyError, ValueError) as e:
            print(f"  skipping malformed annotation {a!r}: {e}")
            continue
        if half_filter and half != half_filter:
            continue
        team = a.get("team", "na")
        if team not in ("home", "away"):
            team = "na"
        events.append({
            "id": event_id(half, mmss, label, team),
            "half": half, "label": label, "team": team,
            "gameTime": a["gameTime"], "positionMs": int(a["position"]),
            "tS": t_s, "clockS": clock_s,
            "visibility": a.get("visibility"),
        })
    # duplicate ids (two shots inside the same game-clock second): suffix
    seen = {}
    for e in events:
        n = seen.get(e["id"], 0)
        seen[e["id"]] = n + 1
        if n:
            e["id"] += f"-{n + 1}"
    return sorted(events, key=lambda e: (e["half"], e["tS"]))


def merge_windows(events):
    """Overlapping [t0, t1] windows in a half collapse into one."""
    windows = []
    for e in events:
        t0, t1 = e["tS"] - PAD_S, e["tS"] + PAD_S
        if windows and windows[-1]["half"] == e["half"] and t0 <= windows[-1]["t1"]:
            w = windows[-1]
            w["t1"] = max(w["t1"], t1)
            w["events"].append(e)
        else:
            windows.append({"half": e["half"], "t0": t0, "t1": t1, "events": [e]})
    out = []
    for w in windows:
        primary = min(w["events"], key=lambda e: (PRIORITY[e["label"]], e["tS"]))
        out.append({
            "id": primary["id"],
            "half": w["half"],
            "label": primary["label"],
            "team": primary["team"],
            "gameTime": primary["gameTime"],
            "positionMs": primary["positionMs"],
            "tS": primary["tS"],
            "kickoffS": round(primary["clockS"] - primary["tS"], 3),
            "t0": round(w["t0"], 3),
            "t1": round(w["t1"], 3),
            "events": [{k: e[k] for k in
                        ("id", "label", "team", "gameTime", "positionMs", "tS",
                         "visibility")} for e in w["events"]],
        })
    return out


def print_table(windows):
    cols = f"{'id':<34} {'half':>4} {'gameTime':>10} {'label':<17} " \
           f"{'team':<4} {'t0':>8} {'t1':>8} {'ev':>3}"
    print(cols)
    print("-" * len(cols))
    for w in windows:
        print(f"{w['id']:<34} {w['half']:>4} {w['gameTime']:>10} "
              f"{w['label']:<17} {w['team']:<4} {w['t0']:>8.1f} "
              f"{w['t1']:>8.1f} {len(w['events']):>3}")
    print(f"{len(windows)} windows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", type=int, choices=[1, 2],
                    help="restrict to one half")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_path = WORK / "windows.json"
    if should_skip(out_path, args.force, "windows.json"):
        print_table(load_json(out_path)["windows"])
        return 0

    labels_json = load_json(GAME_DIR / "Labels-v2.json")
    events = collect_events(labels_json, args.half)
    if not events:
        sys.exit(f"no {LABELS} annotations found "
                 f"{'in half %d ' % args.half if args.half else ''}— "
                 f"is Labels-v2.json complete?")
    windows = merge_windows(events)
    save_json(out_path, {"game": GAME, "generated": "pipeline/01_windows.py",
                         "fps": FPS, "padS": PAD_S, "windows": windows})
    print_table(windows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
