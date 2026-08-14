#!/usr/bin/env python3
"""Detect and track players per window -> work/tracks/<id>.json.

Two detector paths, used honestly:

  * torchvision RetinaNet (retinanet_resnet50_fpn_v2, DEFAULT weights) when
    torch is importable — person class only (label == 1), score > 0.35.
    Slow on the mini's CPU, quick on MPS; either works.
  * otherwise the official SoccerNet Mask R-CNN boxes
    ({half}_player_boundingbox_maskrcnn.json), IF their format supports a
    per-frame lookup: the tolerant parser below probes the file, prints the
    first entry's structure, infers the boxes' native frame rate from the
    video duration, and maps our 12.5 fps window frames onto it. If the file
    cannot be read that way the stage fails loudly with the observed
    structure — it never invents boxes.

Tracking is the family greedy-IoU tracker: candidate (track, detection)
pairs sorted by IoU descending, greedy assignment with IOU_MIN = 0.30,
unmatched tracks coast up to COAST = 12 processed frames, tracks shorter
than 2 s are dropped, holes <= 12 frames are bridged linearly.

Output: work/tracks/<id>.json
    {"id", "fps": 12.5, "frames": [{"f", "boxes": [[x1,y1,x2,y2]...],
                                    "ids": [tid...]}]}
with f zero-based into work/frames/<id>/ and boxes in that JPEG's pixels.

This stage can also run detached on the studio (torch available there):
copy it anywhere and point --root at a directory holding work/ and
data/soccernet/<GAME>/.

Usage:
    pipeline/.venv/bin/python pipeline/03_track.py [--moment ID ...]
        [--root DIR] [--score 0.35] [--force]
"""
import argparse
import json
import sys
from pathlib import Path

try:
    from common import REPO, GAME, summarize
except ImportError:                      # detached (copied to the studio)
    REPO = Path(__file__).resolve().parent.parent
    GAME = ("spain_laliga/2015-2016/"
            "2016-04-02 - 21-30 Barcelona 1 - 2 Real Madrid")

    def summarize(obj, depth=0, max_depth=4, max_items=4):
        pad = "  " * depth
        if depth >= max_depth:
            return pad + "..."
        if isinstance(obj, dict):
            lines = [pad + f"dict({len(obj)} keys)"]
            for k in list(obj)[:max_items]:
                lines.append(pad + f"  {k!r}:")
                lines.append(summarize(obj[k], depth + 2, max_depth, max_items))
            return "\n".join(lines)
        if isinstance(obj, list):
            head = pad + f"list(len={len(obj)})"
            return head if not obj else \
                head + "\n" + summarize(obj[0], depth + 1, max_depth, max_items)
        return pad + f"{type(obj).__name__}: {str(obj)[:80]}"

SCORE_MIN = 0.35
IOU_MIN = 0.30
COAST = 12          # processed frames a track may go unmatched
MIN_TRACK_S = 2.0
BRIDGE_MAX = 12     # linear interpolation across holes up to this many frames


# ---------------------------------------------------------------- tracker

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def track_boxes(per_frame_boxes, fps):
    """Greedy-IoU tracker (perf-lab recipe). per_frame_boxes: list over
    frames of [x1,y1,x2,y2] lists. Returns {tid: {f: box}}."""
    next_id = 1
    live = []      # {"tid", "last_f", "last_box", "boxes": {f: box}}
    done = []
    for f, dets in enumerate(per_frame_boxes):
        pairs = []
        for ti, tr in enumerate(live):
            for di, d in enumerate(dets):
                v = iou(tr["last_box"], d)
                if v >= IOU_MIN:
                    pairs.append((v, ti, di))
        pairs.sort(key=lambda p: -p[0])
        used_t, used_d = set(), set()
        for v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr = live[ti]
            tr["last_f"], tr["last_box"] = f, dets[di]
            tr["boxes"][f] = list(map(float, dets[di]))
        for di, d in enumerate(dets):
            if di not in used_d:
                live.append({"tid": next_id, "last_f": f, "last_box": d,
                             "boxes": {f: list(map(float, d))}})
                next_id += 1
        still = []
        for tr in live:
            (done if f - tr["last_f"] > COAST else still).append(tr)
        live = still
    done += live

    min_len = int(round(MIN_TRACK_S * fps))
    out = {}
    for tr in done:
        fs = sorted(tr["boxes"])
        if fs[-1] - fs[0] + 1 < min_len:
            continue
        boxes = dict(tr["boxes"])
        for a, b in zip(fs, fs[1:]):           # bridge holes linearly
            gap = b - a
            if 1 < gap <= BRIDGE_MAX:
                ba, bb = boxes[a], boxes[b]
                for f in range(a + 1, b):
                    w = (f - a) / gap
                    boxes[f] = [ba[k] * (1 - w) + bb[k] * w for k in range(4)]
        out[tr["tid"]] = boxes
    return out


# ------------------------------------------------------- detector: retinanet

def detect_retinanet(frame_paths, score_min):
    import torch
    import torchvision
    from torchvision.io import read_image

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"  RetinaNet on {dev} ({len(frame_paths)} frames)")
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(
        weights="DEFAULT").eval().to(dev)
    per_frame = []
    with torch.inference_mode():
        for i, p in enumerate(frame_paths):
            img = read_image(str(p)).to(dev).float() / 255.0
            if img.shape[-1] > 1920:      # recipe: frames <= 1920 w
                scale = 1920 / img.shape[-1]
                img = torch.nn.functional.interpolate(
                    img[None], scale_factor=scale, mode="bilinear")[0]
            else:
                scale = 1.0
            out = model([img])[0]
            keep = (out["labels"] == 1) & (out["scores"] > score_min)
            boxes = (out["boxes"][keep] / scale).cpu().numpy().tolist()
            per_frame.append(boxes)
            if (i + 1) % 25 == 0:
                print(f"    frame {i + 1}/{len(frame_paths)}")
    return per_frame


# ------------------------------------- detector fallback: SoccerNet maskrcnn

def find_collection(obj):
    """Locate the per-frame collection inside an unknown JSON wrapper."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        keys = list(obj)
        if keys and all(k.split(".")[0].isdigit() for k in keys[:50]):
            return obj                      # dict keyed by frame index / name
        best = None
        for v in obj.values():
            if isinstance(v, (list, dict)) and len(v) > 100:
                if best is None or len(v) > len(best):
                    best = v
        if best is not None:
            return find_collection(best)
    return None


def entry_boxes(entry, meta):
    """Pull [x1,y1,x2,y2] boxes (frame pixels) out of one per-frame entry."""
    if entry is None:
        return []
    if isinstance(entry, dict):
        for k in ("bboxes", "boxes", "predictions", "bounding_boxes",
                  "detections", "bbox"):
            if k in entry:
                entry = entry[k]
                break
        else:
            return []
    if not isinstance(entry, list):
        return []
    raw = []
    for b in entry:
        if isinstance(b, dict):
            sc = b.get("score", b.get("confidence", 1.0))
            bb = b.get("bbox", b.get("box", b.get("bounding_box")))
            if bb is not None and len(bb) >= 4 and sc > SCORE_MIN:
                raw.append(list(map(float, bb[:4])))
        elif isinstance(b, (list, tuple)) and len(b) >= 4:
            if len(b) >= 5 and isinstance(b[4], (int, float)) and b[4] <= 1.0 \
                    and b[4] < SCORE_MIN:
                continue
            raw.append(list(map(float, b[:4])))
    # xywh vs xyxy: xyxy has x2>x1, y2>y1 everywhere; xywh often violates it
    if raw and sum(1 for b in raw if b[2] <= b[0] or b[3] <= b[1]) > len(raw) / 2:
        raw = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in raw]
    # scale guess: normalized (<=1.5) or a different source resolution
    mx = max((max(b[2], b[0]) for b in raw), default=0)
    my = max((max(b[3], b[1]) for b in raw), default=0)
    w, h = meta["w"], meta["h"]
    if 0 < mx <= 1.5 and my <= 1.5:
        raw = [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in raw]
    elif mx > w * 1.25 or my > h * 1.25:
        for sw, sh in ((1920, 1080), (1280, 720), (960, 540), (398, 224)):
            if mx <= sw * 1.05 and my <= sh * 1.05:
                raw = [[b[0] * w / sw, b[1] * h / sh,
                        b[2] * w / sw, b[3] * h / sh] for b in raw]
                break
    return raw


def detect_from_json(win_meta, boxes_path, video_path):
    """Map the provided Mask R-CNN boxes onto this window's 12.5 fps frames."""
    if not boxes_path.exists():
        sys.exit(f"MISSING {boxes_path}\n  torchvision is unavailable AND the "
                 f"SoccerNet boxes are not downloaded — no honest detector. "
                 f"Run 00_fetch_match.py or install torch/torchvision.")
    with open(boxes_path) as fh:
        data = json.load(fh)
    coll = find_collection(data)
    print("  maskrcnn probe — first entry structure:")
    first = coll[0] if isinstance(coll, list) and coll else \
        (coll[next(iter(coll))] if isinstance(coll, dict) and coll else data)
    print(summarize(first))
    if coll is None or len(coll) == 0:
        sys.exit(f"FORMAT MISMATCH in {boxes_path.name}: could not find a "
                 f"per-frame collection. Observed structure:\n{summarize(data)}")

    dur = None
    try:
        import subprocess
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True, check=True).stdout.strip()
        dur = float(out)
    except Exception:
        pass

    if isinstance(coll, dict):
        # keyed by 25 fps video frame index (or image name), possibly strided
        lookup = {int(k.split(".")[0]): v for k, v in coll.items()}
        idx = sorted(lookup)
        base, step = idx[0], (min((b - a for a, b in zip(idx, idx[1:])),
                                  default=1) or 1)
        native_fps = 25.0 / step
        n_entries = len(idx)

        def get_entry(t):
            vf = base + round((t * 25.0 - base) / step) * step
            return lookup.get(int(vf))
    else:
        n_entries = len(coll)
        native_fps = n_entries / dur if dur else 25.0

        def get_entry(t):
            i = round(t * native_fps)
            return coll[i] if 0 <= i < n_entries else None
    print(f"  {n_entries} entries, inferred native rate {native_fps:.2f} fps "
          f"(video duration {dur and round(dur, 1)} s)")
    if native_fps < 10.0:
        sys.exit(f"FORMAT MISMATCH: boxes run at ~{native_fps:.2f} fps — too "
                 f"sparse to track at 12.5 fps. Install torch/torchvision "
                 f"for the RetinaNet path instead.")

    per_frame = []
    for f in range(win_meta["n"]):
        t = win_meta["t0"] + f / win_meta["fps"]
        per_frame.append(entry_boxes(get_entry(t), win_meta))
    if sum(len(b) for b in per_frame) == 0:
        sys.exit(f"FORMAT MISMATCH: parsed 0 boxes for window "
                 f"{win_meta['id']} from {boxes_path.name}. First entry:\n"
                 f"{summarize(first)}")
    return per_frame


# ------------------------------------------------------------------- driver

def run_window(wid, root, use_torch, score_min, force):
    frames_dir = root / "work" / "frames" / wid
    meta_path = frames_dir / "meta.json"
    out_path = root / "work" / "tracks" / f"{wid}.json"
    print(f"{wid}:")
    if out_path.exists() and not force:
        print("  tracks: exist, skip (--force to redo)")
        return True
    if not meta_path.exists():
        print(f"  MISSING {meta_path} — run 02_frames.py first")
        return False
    with open(meta_path) as fh:
        meta = json.load(fh)
    frame_paths = sorted(frames_dir.glob("f*.jpg"))
    if len(frame_paths) != meta["n"]:
        print(f"  frame count mismatch ({len(frame_paths)} files vs meta "
              f"n={meta['n']}) — rerun 02_frames.py --force")
        return False

    if use_torch:
        per_frame = detect_retinanet(frame_paths, score_min)
    else:
        boxes_path = root / "data" / "soccernet" / GAME / \
            f"{meta['half']}_player_boundingbox_maskrcnn.json"
        video_path = root / "data" / "soccernet" / GAME / \
            f"{meta['half']}_{meta.get('res', '720p')}.mkv"
        per_frame = detect_from_json(meta, boxes_path, video_path)

    tracks = track_boxes(per_frame, meta["fps"])
    frames_out = []
    for f in range(meta["n"]):
        ids = sorted(t for t, bs in tracks.items() if f in bs)
        if not ids:
            continue
        frames_out.append({
            "f": f,
            "boxes": [[round(v, 1) for v in tracks[t][f]] for t in ids],
            "ids": ids,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"id": wid, "fps": meta["fps"],
                   "detector": "retinanet" if use_torch else "maskrcnn-json",
                   "frames": frames_out}, fh, separators=(",", ":"))
    print(f"  {len(tracks)} tracks over {len(frames_out)} frames -> {out_path}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO,
                    help="directory holding work/ and data/ (default: repo)")
    ap.add_argument("--moment", action="append", default=[])
    ap.add_argument("--score", type=float, default=SCORE_MIN)
    ap.add_argument("--no-torch", action="store_true",
                    help="force the maskrcnn-json fallback")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    use_torch = False
    if not args.no_torch:
        try:
            import torchvision  # noqa: F401
            import torch        # noqa: F401
            use_torch = True
        except ImportError:
            print("torchvision unavailable — falling back to the SoccerNet "
                  "Mask R-CNN boxes JSON")

    frames_root = args.root / "work" / "frames"
    wids = args.moment or sorted(p.parent.name
                                 for p in frames_root.glob("*/meta.json"))
    if not wids:
        sys.exit(f"no windows under {frames_root} — run 01 and 02 first")
    ok = sum(run_window(w, args.root, use_torch, args.score, args.force)
             for w in wids)
    print(f"tracks: {ok}/{len(wids)} windows ready")
    return 0 if ok == len(wids) else 1


if __name__ == "__main__":
    sys.exit(main())
