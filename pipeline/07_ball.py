#!/usr/bin/env python3
"""STUDIO stage — SAM 3 video text-prompt 'ball' -> image-space ball track.

Runs on luis@mac-studio with cwd=~/kinesis (models in ./models/sam3-hf).
No repo dependency: relative paths under --root only.

Per window: frames are resized to 480 px wide and fed to Sam3VideoModel in
chunks of <= 48 frames with a 4-frame overlap (96 GB would allow more; 48 is
the family's safe setting). Each chunk gets one text prompt 'ball'; chunks
are stitched by IoU on the overlap frames so the same physical ball keeps
its lineage across session boundaries. Where SAM sees nothing (or the score
is below --min-score) the frame's xy is null — pitch projection and the
flight fit happen later, in 08_export.py on the mini, where the calibration
lives.

Output: work/ball/<id>.json
    {"id", "w", "h", "frames": [{"f", "xy": [x, y] | null, "score"}]}
xy in FULL-resolution frame pixels (the 480 px working scale is undone).

Usage (on the studio):
    cd ~/kinesis && ./venv/bin/python 07_ball.py [--root .]
        [--moment ID ...] [--min-score 0.3] [--force]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np      # noqa: E402

MODEL_SUBDIR = "models/sam3-hf"
WORK_W = 480
CHUNK = 48
OVERLAP = 4
STITCH_IOU = 0.2


def list_moments(root, wanted):
    metas = sorted((root / "work" / "frames").glob("*/meta.json"))
    ids = [p.parent.name for p in metas]
    if wanted:
        missing = [m for m in wanted if m not in ids]
        if missing:
            sys.exit(f"unknown moment id(s): {missing}\n  known: {ids}")
        ids = wanted
    if not ids:
        sys.exit(f"no windows under {root}/work/frames — rsync from the mini")
    return ids


def load_models(root):
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    mdir = str(root / MODEL_SUBDIR)
    if not (root / MODEL_SUBDIR).exists():
        sys.exit(f"MISSING model dir {mdir}")
    model = Sam3VideoModel.from_pretrained(
        mdir, dtype=torch.bfloat16).to("mps").eval()
    proc = Sam3VideoProcessor.from_pretrained(mdir)
    return model, proc


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter)


def run_chunk(model, proc, frames_rgb):
    """One SAM 3 video session over <= 48 frames, text prompt 'ball'.
    Returns {local_f: [(oid, box[x1y1x2y2], score), ...]}."""
    import torch
    session = proc.init_video_session(
        video=frames_rgb, inference_device="mps",
        inference_state_device="cpu", processing_device="cpu",
        video_storage_device="cpu", dtype=torch.bfloat16)
    proc.add_text_prompt(session, "ball")
    res = {}
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(session):
            d = proc.postprocess_outputs(session, out)
            cands = []
            oids = list(np.asarray(d.get("object_ids", [])).reshape(-1))
            boxes = np.asarray(d.get("boxes", [])).reshape(-1, 4) \
                if len(oids) else np.zeros((0, 4))
            scores = list(np.asarray(d.get("scores", [])).reshape(-1))
            for oid, box, sc in zip(oids, boxes, scores):
                cands.append((int(oid), [float(v) for v in box], float(sc)))
            res[int(out.frame_idx)] = cands
    del session
    if hasattr(torch, "mps"):
        torch.mps.empty_cache()
    return res


def stitch(chunks, n_frames):
    """chunks: list of (start, {local_f: cands}). One lineage of 'the ball',
    stitched across chunk seams by IoU on the overlap frames."""
    per_frame = [None] * n_frames        # (box, score) of the lineage
    prev_choice = {}                     # global f -> box, for the seam
    for ci, (start, res) in enumerate(chunks):
        # mean score per object in this chunk
        stats = {}
        for lf, cands in res.items():
            for oid, box, sc in cands:
                stats.setdefault(oid, []).append(sc)
        if not stats:
            continue
        by_score = max(stats, key=lambda o: float(np.mean(stats[o])))
        chosen = by_score
        if ci > 0:
            # match objects to the previous chunk's ball on shared frames
            best_oid, best_iou = None, 0.0
            for oid in stats:
                vals = []
                for lf, cands in res.items():
                    gf = start + lf
                    if gf in prev_choice:
                        for o2, box, sc in cands:
                            if o2 == oid:
                                vals.append(iou(box, prev_choice[gf]))
                if vals and float(np.mean(vals)) > best_iou:
                    best_oid, best_iou = oid, float(np.mean(vals))
            if best_oid is not None and best_iou >= STITCH_IOU:
                chosen = best_oid
        prev_choice = {}
        for lf, cands in res.items():
            gf = start + lf
            for oid, box, sc in cands:
                if oid == chosen:
                    prev_choice[gf] = box
                    if gf < n_frames:
                        cur = per_frame[gf]
                        if cur is None or sc >= cur[1]:
                            per_frame[gf] = (box, sc)
    return per_frame


def run_window(wid, root, model, proc, min_score, force):
    import cv2
    frames_dir = root / "work" / "frames" / wid
    out_path = root / "work" / "ball" / f"{wid}.json"
    print(f"{wid}:")
    if out_path.exists() and not force:
        print("  ball: exists, skip (--force to redo)")
        return True
    meta = json.loads((frames_dir / "meta.json").read_text())
    n = meta["n"]
    scale = WORK_W / meta["w"]

    chunks = []
    start = 0
    while start < n:
        end = min(n, start + CHUNK)
        frames_rgb = []
        for f in range(start, end):
            img = cv2.imread(str(frames_dir / f"f{f + 1:04d}.jpg"))
            if img is None:
                sys.exit(f"unreadable frame f{f + 1:04d}.jpg in {frames_dir}")
            small = cv2.resize(img, (WORK_W,
                                     int(round(img.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
            frames_rgb.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        print(f"  chunk {start}..{end - 1}")
        chunks.append((start, run_chunk(model, proc, frames_rgb)))
        if end >= n:
            break
        start = end - OVERLAP

    per_frame = stitch(chunks, n)
    frames_out = []
    seen = 0
    for f in range(n):
        got = per_frame[f]
        if got is None or got[1] < min_score:
            frames_out.append({"f": f, "xy": None,
                               "score": 0.0 if got is None
                               else round(got[1], 3)})
            continue
        box, sc = got
        cx = (box[0] + box[2]) / 2.0 / scale
        cy = (box[1] + box[3]) / 2.0 / scale
        frames_out.append({"f": f, "xy": [round(cx, 1), round(cy, 1)],
                           "score": round(sc, 3)})
        seen += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"id": wid, "w": meta["w"], "h": meta["h"], "frames": frames_out},
        separators=(",", ":")))
    print(f"  ball seen in {seen}/{n} frames -> {out_path}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."),
                    help="directory holding work/ and models/ (default: cwd)")
    ap.add_argument("--moment", action="append", default=[])
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ids = list_moments(args.root, args.moment)
    model, proc = load_models(args.root)
    ok = sum(run_window(w, args.root, model, proc, args.min_score, args.force)
             for w in ids)
    print(f"ball: {ok}/{len(ids)} windows ready")
    return 0 if ok == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
